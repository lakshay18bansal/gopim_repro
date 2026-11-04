"""ML-based execution-time predictor (paper Sec. V-A): MLP with 10 workload features (Table I)
-> time of one pipeline stage without replicas.  Ground truth comes from pim_model.

Deviation from the paper: one output neuron per sample, so we append a 4-way one-hot stage type
(CO / AG / LC / GC) to the 10 Table-I features (14 inputs instead of 10).
"""
import math
import numpy as np
import torch
import torch.nn as nn
from pim_model import HW, expected_blocks, stage_list, make_tables

FEATS = ["R_IFM", "C_IFM", "R_Ew", "C_Ew", "R_A", "C_A", "R_Ef", "C_Ef", "sparsity", "layer"]


def stage_features(n, dims, avg_deg, hw: HW):
    """Return array [S, 14] (10 Table-I features, log-scaled, + stage-type one-hot)."""
    st = stage_list(len(dims) - 1)
    rows = []
    for nm, kind, l in st:
        d_in, d_out = dims[l - 1], dims[l]
        if nm.startswith("LC"):
            rw, cw = d_out, d_in
        else:
            rw, cw = d_in, d_out
        f = [n, d_in if not nm.startswith("LC") else d_out, rw, cw, n, n, n, d_out, avg_deg / n, l]
        f = [math.log10(max(v, 1e-12)) if i < 9 else v for i, v in enumerate(f)]
        oh = [float(nm.startswith(p)) for p in ("CO", "AG", "LC", "GC")]
        rows.append(f + oh)
    return np.array(rows, dtype=np.float32)


def analytic_T0(n, dims, deg_sample, hw: HW):
    """Closed-form un-replicated, unsparsified stage time (mean over micro-batches) for a
    lognormal degree sample; mirrors pim_model.make_tables(index mapping, theta=1)."""
    m = hw.mb
    k = math.ceil(n / m)
    a = expected_blocks(deg_sample, k).mean()
    out = []
    for nm, kind, l in stage_list(len(dims) - 1):
        if kind == "C":
            r_ = dims[l - 1] if nm.startswith("CO") else dims[l]
            out.append(n / k * hw.in_cycles * hw.t_read + min(hw.xbar, r_) * hw.t_write / hw.batch_mb)
        else:
            out.append(n / k * (hw.in_cycles * hw.t_read + a * hw.t_acc + hw.t_write))
    return np.array(out)


def gen_training_set(n_workloads, hw: HW, seed=0):
    rng = np.random.default_rng(seed)
    X, y, wid = [], [], []
    for w in range(n_workloads):
        n = int(10 ** rng.uniform(3, 6.5))
        avg = 10 ** rng.uniform(0.3, 2.85)
        L = int(rng.choice([2, 3]))
        hid = int(rng.choice([64, 128, 256, 512]))
        d0 = int(10 ** rng.uniform(0.9, 3.2))
        out = int(10 ** rng.uniform(0.3, 2.4))
        dims = [d0] + [hid] * (L - 1) + [out]
        sigma = rng.uniform(0.8, 1.6)
        d = rng.lognormal(0, sigma, 4000)
        d = np.maximum(1.0, np.round(d / d.mean() * avg))
        X.append(stage_features(n, dims, d.mean(), hw))
        y.append(np.log(analytic_T0(n, dims, d, hw)))
        wid += [w] * (4 * L)
    return np.concatenate(X), np.concatenate(y).astype(np.float32), np.array(wid)


class Predictor:
    def __init__(self, hidden=256, layers=3, steps=3000, lr=3e-3, seed=0):
        self.hidden, self.layers, self.steps, self.lr, self.seed = hidden, layers, steps, lr, seed

    def _net(self, d_in):
        # paper convention: `layers` counts input + hidden + output layers (3 => one hidden layer)
        mods, d = [], d_in
        for _ in range(self.layers - 2):
            mods += [nn.Linear(d, self.hidden), nn.ReLU()]
            d = self.hidden
        mods.append(nn.Linear(d, 1))
        return nn.Sequential(*mods)

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.ymu, self.ysd = float(y.mean()), float(y.std())
        Xt = torch.tensor((X - self.mu) / self.sd)
        yt = torch.tensor((y - self.ymu) / self.ysd)[:, None]
        self.net = self._net(X.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.steps)
        for _ in range(self.steps):
            opt.zero_grad()
            loss = ((self.net(Xt) - yt) ** 2).mean()
            loss.backward()
            opt.step()
            sched.step()
        return self

    def predict_log(self, X):
        with torch.no_grad():
            return self.net(torch.tensor((X - self.mu) / self.sd)).squeeze(1).numpy() * self.ysd + self.ymu

    def predict(self, X):
        return np.exp(self.predict_log(X))
