"""GCN training with GoPIM-style selective vertex updating (software model of
"only some vertex rows of the aggregation crossbars are rewritten each epoch").

Aggregation stage of layer l computes  A_hat @ C_l  where C_l = H_{l-1} W_l is the
*content of the aggregation crossbars*.  A vertex row that is NOT rewritten in an
epoch keeps its stale value (from its last write) and receives no gradient.

Modes (which rows are rewritten every epoch; all rows are rewritten every
`period` epochs, as in the paper):
  full      : every row, every epoch (GoPIM-Vanilla / baseline accuracy)
  degree    : top-theta vertices by degree (GoPIM ISU / OSU selection)
  random    : random theta-subset (control: is "degree" actually a good criterion?)
  drift     : [OUR EXTENSION] per-crossbar quota of ceil(theta*M) rows with the
              largest drift ||C_new - C_stale|| (write-balanced by construction)
  driftdeg  : [OUR EXTENSION] same quota, score = drift * (1+deg)
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid, Amazon

XBAR_ROWS = 64  # crossbar is 64x64 (paper Table II)


def load_graph(name, seed=0, root="data"):
    if name == "Cora":
        d = Planetoid(root, "Cora")[0]
        masks = (d.train_mask, d.val_mask, d.test_mask)
    elif name == "Photo":
        d = Amazon(root, "Photo")[0]
        g = torch.Generator().manual_seed(seed)
        n, c = d.num_nodes, int(d.y.max()) + 1
        tr, va = torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
        for k in range(c):  # 20 train / 30 val per class, rest test
            idx = (d.y == k).nonzero().view(-1)
            idx = idx[torch.randperm(len(idx), generator=g)]
            tr[idx[:20]] = True
            va[idx[20:50]] = True
        masks = (tr, va, ~(tr | va))
    else:
        raise ValueError(name)
    n = d.num_nodes
    ei = d.edge_index
    ei = torch.cat([ei, ei.flip(0)], 1)  # symmetrise
    ei = torch.unique(ei, dim=1)
    ei = ei[:, ei[0] != ei[1]]
    deg = torch.bincount(ei[0], minlength=n).float()
    loops = torch.arange(n).repeat(2, 1)
    ei2 = torch.cat([ei, loops], 1)
    dh = deg + 1
    w = (dh[ei2[0]] * dh[ei2[1]]).pow(-0.5)
    A = torch.sparse_coo_tensor(ei2, w, (n, n)).coalesce().to_sparse_csr()
    return dict(x=d.x, y=d.y, A=A, deg=deg, masks=masks, n=n, edge_index=ei,
                avg_deg=deg.mean().item(), n_classes=int(d.y.max()) + 1)


def interleaved_groups(deg, m=XBAR_ROWS):
    """ISU interleaved mapping: sort by degree (desc), cut into scopes of K=ceil(N/M)
    vertices; crossbar c receives the c-th vertex of every scope.  Returns crossbar id."""
    n = len(deg)
    k = math.ceil(n / m)  # number of crossbars
    order = torch.argsort(deg, descending=True)
    xb = torch.empty(n, dtype=torch.long)
    xb[order] = torch.arange(n) % k
    return xb


def adaptive_theta_rule(avg_deg):
    """Paper's rule: sparse (avg degree <= 8) -> 80 %, dense -> 50 %."""
    return 0.8 if avg_deg <= 8 else 0.5


class SelGCN(nn.Module):
    def __init__(self, in_dim, hid, out_dim, layers, dropout):
        super().__init__()
        dims = [in_dim] + [hid] * (layers - 1) + [out_dim]
        self.lins = nn.ModuleList([nn.Linear(dims[i], dims[i + 1], bias=False) for i in range(layers)])
        self.bias = nn.ParameterList([nn.Parameter(torch.zeros(dims[i + 1])) for i in range(layers)])
        self.dropout = dropout

    def forward(self, x, A, fresh=None, cache=None, score_fn=None, record=None):
        """fresh: callable(l, C)->bool mask of rows to rewrite (None => all rows)."""
        h = x
        for l, lin in enumerate(self.lins):
            h = F.dropout(h, self.dropout, self.training)
            C = lin(h)
            if fresh is not None:
                m = fresh(l, C.detach(), cache[l])
                Cu = torch.where(m[:, None], C, cache[l])  # stale rows: constant, no grad
                if record is not None:
                    record.append((l, m, C.detach()))
            else:
                Cu = C
            h = torch.sparse.mm(A, Cu) + self.bias[l]
            if l < len(self.lins) - 1:
                h = F.relu(h)
        return h


def train_run(g, mode="full", theta=1.0, seed=0, epochs=200, layers=3, hid=256, lr=0.005,
              dropout=0.5, wd=5e-4, period=20, return_writes=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = g["n"]
    x, y, A, deg = g["x"], g["y"], g["A"], g["deg"]
    tr, va, te = g["masks"]
    model = SelGCN(x.shape[1], hid, g["n_classes"], layers, dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    # static selections
    k_sel = int(round(theta * n))
    static_mask = torch.ones(n, dtype=torch.bool)
    if mode == "degree":
        static_mask = torch.zeros(n, dtype=torch.bool)
        static_mask[torch.argsort(deg, descending=True)[:k_sel]] = True
    elif mode == "random":
        gen = torch.Generator().manual_seed(1000 + seed)
        static_mask = torch.zeros(n, dtype=torch.bool)
        static_mask[torch.randperm(n, generator=gen)[:k_sel]] = True
    xb = interleaved_groups(deg)
    n_xb = int(xb.max()) + 1
    quota = max(1, math.ceil(theta * XBAR_ROWS))
    # position of each vertex inside its crossbar, ordered by id, for vectorised per-crossbar top-q
    cache = [torch.zeros(n, lin.out_features) for lin in model.lins]
    state = {"epoch": 0}
    rows_written = [0, 0]  # [rows written, rows if everything rewritten]

    def per_xbar_topq(score):
        # rank of each vertex's score inside its crossbar (descending)
        order = torch.argsort(score, descending=True)
        xs = xb[order]
        o2 = torch.argsort(xs, stable=True)
        sorted_x = xs[o2]
        idx_sorted = order[o2]
        start = torch.searchsorted(sorted_x, torch.arange(n_xb))
        rank_in = torch.arange(n) - start[sorted_x]
        m = torch.zeros(n, dtype=torch.bool)
        m[idx_sorted[rank_in < quota]] = True
        return m

    def fresh(l, C, stale):
        full_refresh = (state["epoch"] % period == 0) or mode == "full"
        if full_refresh:
            m = torch.ones(n, dtype=torch.bool)
        elif mode in ("degree", "random"):
            m = static_mask
        else:
            drift = (C - stale).norm(dim=1) / (stale.norm(dim=1) + 1e-6)
            score = drift if mode == "drift" else drift * (1 + deg)
            m = per_xbar_topq(score)
        cache[l] = torch.where(m[:, None], C, stale)  # commit writes to the "crossbar"
        rows_written[0] += int(m.sum())
        rows_written[1] += n
        return m

    best_val, best_test = -1, 0
    for ep in range(epochs):
        state["epoch"] = ep
        model.train()
        opt.zero_grad()
        out = model(x, A, fresh=fresh, cache=cache)
        F.cross_entropy(out[tr], y[tr]).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(x, A).argmax(1)  # inference: all rows freshly written
            vacc = (pred[va] == y[va]).float().mean().item()
            tacc = (pred[te] == y[te]).float().mean().item()
        if vacc > best_val:
            best_val, best_test = vacc, tacc
    res = dict(val=best_val, test=best_test)
    if return_writes:
        res["write_frac"] = rows_written[0] / rows_written[1]
    return res
