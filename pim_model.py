"""Analytical PIM pipeline model for GCN training (replacement for the modified NeuroSim).

Everything is built from per-crossbar primitives (paper Table II / Sec. VII-A):
  64x64 crossbar, 2 bit/cell, read 29.31 ns, write 50.88 ns, one row written at a time
  per crossbar (writes serial inside a crossbar, parallel across crossbars).

GCN training = 4L stages:  CO_1, AG_1, ..., CO_L, AG_L, LC_L, GC_L, ..., LC_1, GC_1.
  CO-like stages (CO, LC): weight matrix mapped on crossbars, vertex vectors are inputs.
  AG-like stages (AG, GC): vertex-feature matrix (N x d) mapped on crossbars (one vertex
  per crossbar row), adjacency rows are the inputs.  This is the mapping of Fig. 3.

Per micro-batch j (64 vertices) and stage i (R_i replicas, see effective_times()):
  t[j,i] ~ comp[j,i] / R_i  +  wr[j,i]      (replica makespan, not a pure fluid split)
  comp : MVM time (read cycles; AG additionally one S+A accumulation per active row-block)
  wr   : crossbar row-writes needed to refresh the data of that micro-batch (AG-like) or
         the amortised weight rewrite (CO-like).  Replicas must ALL be refreshed, so the
         write term is NOT divided by the replica count R_i.
Pipeline (inter+intra batch): f[j,i] = max(f[j-1,i], f[j,i-1]) + t[j,i]   (paper Eq. 3-6
generalised to unequal micro-batches).  Serial = sum of all t (no overlap).
"""
import heapq
import math
from dataclasses import dataclass
import numpy as np


@dataclass
class HW:
    xbar: int = 64
    cpv: int = 2             # cells per value (reproduces Table VI: 32 / 534 crossbars for ddi)
    in_cycles: int = 4       # 8-bit input / 2-bit DAC
    t_read: float = 29.31e-9
    t_write: float = 50.88e-9
    t_acc: float = 29.31e-9  # one S+A accumulation of a row-block partial sum
    P_xbar: float = 6.2e-3   # W, Table II
    P_adc: float = 64e-3 / 32
    P_dac: float = 8e-3 / 32
    P_sa: float = 0.8e-3 * 16 / 32
    P_central: float = 580.41e-3 + 99.6e-3 + 0.0266e-3   # controller + weight computer + act. module
    P_static_xbar: float = (7.95 + 59.42 + 1.28) * 1e-3 / 256  # tile buffers, per allocated crossbar
    write_scale: float = 1.0  # sensitivity knob on write energy
    mb: int = 64              # micro-batch size = vertices per crossbar
    period: int = 20          # full refresh period of unimportant vertices (paper)
    batch_mb: int = 8         # micro-batches per weight update (amortises weight rewrite)
    budget: int = 1 << 20     # crossbars available in total (~1 GB of 1 KB crossbars)

    @property
    def E_read(self):  # J per crossbar per read cycle
        return (self.P_xbar + self.P_adc + self.P_dac + self.P_sa) * self.t_read

    @property
    def E_write(self):  # J per crossbar row write
        return self.P_xbar * self.t_write * self.write_scale


# --------------------------------------------------------------------------- workloads
@dataclass
class Workload:
    name: str
    n: int
    dims: list                 # [d0, d1, ..., dL]
    deg: np.ndarray            # degree of every vertex, in index order
    a_index: np.ndarray        # active row-blocks per adjacency row, index-based mapping
    a_inter: np.ndarray        # same, interleaved mapping
    interleaved: np.ndarray = None  # crossbar id of every vertex under interleaved mapping

    @property
    def layers(self):
        return len(self.dims) - 1

    @property
    def avg_deg(self):
        return float(self.deg.mean())


def interleave_ids(deg, m):
    n = len(deg)
    k = math.ceil(n / m)
    order = np.argsort(-deg, kind="stable")
    xb = np.empty(n, dtype=np.int64)
    xb[order] = np.arange(n) % k
    return xb


def expected_blocks(deg, k):
    """E[# distinct row-blocks hit by deg+1 uniformly placed neighbours (incl. self loop)]."""
    return k * (1.0 - (1.0 - 1.0 / k) ** (deg + 1.0))


def workload_from_graph(name, g, dims, hw: HW):
    n = g["n"]
    deg = g["deg"].numpy().astype(np.float64)
    ei = g["edge_index"].numpy()
    xb_i = interleave_ids(deg, hw.mb)
    src = np.concatenate([ei[0], np.arange(n)])
    dst = np.concatenate([ei[1], np.arange(n)])
    out = []
    for blk in (dst // hw.mb, xb_i[dst]):
        key = np.unique(src.astype(np.int64) * (n + 1) + blk)
        out.append(np.bincount(key // (n + 1), minlength=n).astype(np.float64))
    return Workload(name, n, list(dims), deg, out[0], out[1], xb_i)


def workload_from_stats(name, n, avg_deg, dims, hw: HW, sigma=1.2, order_noise=1.0, seed=0):
    """Stat-matched synthetic graph (no edges stored): lognormal degrees, index order
    partly correlated with degree (Fig. 6 of the paper shows such a bias on OGB graphs)."""
    rng = np.random.default_rng(seed)
    d = rng.lognormal(0.0, sigma, n)
    d = np.maximum(1.0, np.round(d / d.mean() * avg_deg))
    key = -np.log(d) + order_noise * rng.standard_normal(n)
    deg = d[np.argsort(key, kind="stable")]
    k = math.ceil(n / hw.mb)
    a = expected_blocks(deg, k)
    return Workload(name, n, list(dims), deg, a, a.copy(), interleave_ids(deg, hw.mb))


# --------------------------------------------------------------------------- stage model
def stage_list(layers):
    """[(name, kind, layer)] in pipeline order; kind CO-like='C', AG-like='A'."""
    s = []
    for l in range(1, layers + 1):
        s += [(f"CO{l}", "C", l), (f"AG{l}", "A", l)]
    for l in range(layers, 0, -1):
        s += [(f"LC{l}", "C", l), (f"GC{l}", "A", l)]
    return s


def ceil_div(a, b):
    return -(-a // b)


def make_tables(wl: Workload, hw: HW, mapping="index", theta=1.0):
    """comp[M,S], wr[M,S], X[S] (crossbars per replica), E_read[S], E_write[S] (per replica copy).
    mapping in {'index','interleaved'}; theta<1 enables selective updating (top-theta vertices
    by degree are rewritten every epoch, the rest only every hw.period epochs)."""
    n, m = wl.n, hw.mb
    M = ceil_div(n, m)
    stages = stage_list(wl.layers)
    if mapping == "index":
        grp = np.arange(n) // m
        a = wl.a_index
    else:
        grp = wl.interleaved
        a = wl.a_inter
    size = np.bincount(grp, minlength=M).astype(np.float64)
    if theta < 1.0:
        k = int(round(theta * n))
        sel = np.zeros(n, dtype=bool)
        sel[np.argsort(-wl.deg, kind="stable")[:k]] = True
        ksel = np.bincount(grp, weights=sel.astype(np.float64), minlength=M)
        rows = ((hw.period - 1) * ksel + size) / hw.period   # average rows rewritten per epoch
    else:
        rows = size.copy()
    S = len(stages)
    comp = np.zeros((M, S)); wr = np.zeros((M, S))
    X = np.zeros(S); Er = np.zeros(S); Ew = np.zeros(S)
    for i, (nm, kind, l) in enumerate(stages):
        d_in, d_out = wl.dims[l - 1], wl.dims[l]
        if kind == "C":
            r_, c_ = (d_in, d_out) if nm.startswith("CO") else (d_out, d_in)  # LC uses W^T
            tiles = ceil_div(r_, hw.xbar) * ceil_div(c_ * hw.cpv, hw.xbar)
            X[i] = tiles
            comp[:, i] = size * hw.in_cycles * hw.t_read
            wrows = min(hw.xbar, r_)
            wr[:, i] = wrows * hw.t_write / hw.batch_mb
            Er[i] = size.sum() * tiles * hw.in_cycles * hw.E_read
            Ew[i] = (M / hw.batch_mb) * tiles * wrows * hw.E_write
        else:
            width = ceil_div(d_out * hw.cpv, hw.xbar)
            X[i] = M * width
            per_v = hw.in_cycles * hw.t_read + a * hw.t_acc
            comp[:, i] = np.bincount(grp, weights=per_v, minlength=M)
            wr[:, i] = rows * hw.t_write
            Er[i] = a.sum() * width * hw.in_cycles * hw.E_read
            Ew[i] = rows.sum() * width * hw.E_write
    return dict(comp=comp, wr=wr, X=X, E_read=Er, E_write=Ew, names=[s[0] for s in stages],
                kinds=[s[1] for s in stages], M=M)


# --------------------------------------------------------------------------- pipeline
def effective_times(comp, wr, R):
    """Per-micro-batch stage times when stage i has R_i replicas.
    Micro-batches are dealt round-robin to the replicas; the stage is busy for the *makespan*
    of the most loaded replica (the 'slowest crossbar/micro-batch' argument of the paper:
    unbalanced micro-batches, i.e. index-based mapping, leave replicas waiting).  With more
    replicas than micro-batches (R > M) every micro-batch gets R/M replicas that split its
    vectors, but the row writes of a micro-batch are not shrunk by replication.
    The makespan is spread over micro-batches in proportion to their own time."""
    M, S = comp.shape
    T = np.empty_like(comp)
    for i in range(S):
        r = float(R[i])
        t1 = comp[:, i] + wr[:, i]
        if r > M:
            t1 = comp[:, i] / (r / M) + wr[:, i]
            mk = t1.max()
        elif r > 1:
            ri = int(r)
            mk = np.bincount(np.arange(M) % ri, weights=t1, minlength=ri).max()
        else:
            T[:, i] = t1
            continue
        T[:, i] = t1 * (mk / t1.sum())
    return T


def epoch_time(comp, wr, R, pipeline=True):
    T = effective_times(comp, wr, R)
    if not pipeline:
        return float(T.sum())
    M, S = T.shape
    g = np.zeros(M)  # finish times of the previous stage, per micro-batch
    for i in range(S):
        c = np.cumsum(T[:, i])
        cprev = np.concatenate([[0.0], c[:-1]])
        g = c + np.maximum.accumulate(g - cprev)  # f[j]=max(f[j-1],g[j])+T[j]
    return float(g[-1])


def epoch_energy(tab, R, T, hw: HW):
    dyn_r = float(tab["E_read"].sum())
    dyn_w = float((R * tab["E_write"]).sum())  # every replica must be rewritten
    stat = (hw.P_central + float((R * tab["X"]).sum()) * hw.P_static_xbar) * T
    return dict(read=dyn_r, write=dyn_w, static=stat, total=dyn_r + dyn_w + stat)


# --------------------------------------------------------------------------- allocators
def alloc_serial(X):
    return np.ones(len(X))


def alloc_space_proportional(X, budget):
    """SlimGNN-like: replicas follow the *space requirement* of each stage (static, time-blind)."""
    c = budget / float((X * X).sum())
    return np.maximum(1.0, np.floor(c * X))


def alloc_space_equal(X, budget):
    """SlimGNN-like (alt. reading): every stage gets an equal share of crossbar space."""
    return np.maximum(1.0, np.floor(budget / len(X) / X))


def alloc_regraphx(X, kinds, budget):
    """ReGraphX: fixed 1:2 CO:AG crossbar split, equal replica count inside a group."""
    kinds = np.array(kinds)
    R = np.ones(len(X))
    for kd, share in (("C", 1 / 3), ("A", 2 / 3)):
        idx = kinds == kd
        R[idx] = max(1.0, math.floor(share * budget / X[idx].sum()))
    return R


def alloc_greedy(T0, X, budget, cap):
    """GoPIM Algorithm 1 (max-heap greedy): repeatedly give one more replica to the stage with
    the currently longest replica-adjusted time T0_i/R_i while crossbars remain; stages that
    no longer fit are dropped from the heap."""
    S = len(X)
    R = np.ones(S)
    left = budget - float(X.sum())
    heap = [(-T0[i], i) for i in range(S)]
    heapq.heapify(heap)
    while heap and left > 0:
        _, i = heap[0]
        if X[i] > left or R[i] >= cap:
            heapq.heappop(heap)
            continue
        R[i] += 1
        left -= X[i]
        heapq.heapreplace(heap, (-T0[i] / R[i], i))
    return R


def stage_makespan(c, w, r):
    """Busy time of one stage over the whole epoch with r replicas (see effective_times)."""
    M = len(c)
    if r > M:
        return float((c / (r / M) + w).max())
    if r > 1:
        ri = int(r)
        return float(np.bincount(np.arange(M) % ri, weights=c + w, minlength=ri).max())
    return float((c + w).sum())


def alloc_greedy_aware(tab, hw: HW, cap, objective="edp"):
    """[OUR EXTENSION] write-aware / energy-aware allocation.
    Same bottleneck-first greedy sequence as Algorithm 1, but (i) the stage time is taken from the
    real stage model (row writes are not shrunk by replication, replicas are load-balanced by
    makespan) instead of T0/R, and (ii) we return the prefix of the sequence that minimises the
    objective (EDP by default, 'time' = latency only).  Energy accounts for the row writes every
    replica needs and for the static power of allocated crossbars, so replicas past the point of
    diminishing returns are not bought."""
    comp, wr, X, Ew, Er = tab["comp"], tab["wr"], tab["X"], tab["E_write"], float(tab["E_read"].sum())
    M, S = comp.shape
    R = np.ones(S)
    left = hw.budget - float(X.sum())
    Tb = np.array([stage_makespan(comp[:, i], wr[:, i], 1.0) for i in range(S)]) / M
    sumT, sumRE, sumRX = Tb.sum(), float(Ew.sum()), float(X.sum())

    def value(sumT, sumRE, sumRX, maxT):
        T = sumT + (M - 1) * maxT
        E = Er + sumRE + (hw.P_central + sumRX * hw.P_static_xbar) * T
        return T * E if objective == "edp" else T

    best, best_step, seq = value(sumT, sumRE, sumRX, Tb.max()), 0, []
    heap = [(-Tb[i], i) for i in range(S)]
    heapq.heapify(heap)
    while heap and left > 0:
        _, i = heap[0]
        if X[i] > left or R[i] >= cap:
            heapq.heappop(heap)
            continue
        old = Tb[i]
        R[i] += 1
        Tb[i] = stage_makespan(comp[:, i], wr[:, i], R[i]) / M
        sumT += Tb[i] - old
        sumRE += Ew[i]
        sumRX += X[i]
        left -= X[i]
        seq.append(i)
        v = value(sumT, sumRE, sumRX, Tb.max())
        if v < best:
            best, best_step = v, len(seq)
        heapq.heapreplace(heap, (-Tb[i], i))
    R = np.ones(S)
    for i in seq[:best_step]:
        R[i] += 1
    return R


# --------------------------------------------------------------------------- schemes
def evaluate(wl, hw, scheme, theta=1.0, T0_pred=None, aware=False):
    """scheme: serial | pp | slim | regraphx | gopim_vanilla | gopim.
      serial         : no pipeline, 1 replica, no sparsification
      pp             : pipeline, 1 replica
      slim           : pipeline + replicas by space requirement (best of proportional / equal-share
                       readings) + selective updating with index-based mapping (OSU)
      regraphx       : pipeline + fixed 1:2 CO:AG split, no sparsification
      gopim_vanilla  : pipeline + greedy time-driven allocation, no ISU
      gopim          : gopim_vanilla + ISU (interleaved mapping + selective updating)
    T0_pred: stage times for the allocator (e.g. ML-predicted); default = true unsparsified times.
    aware: use our write/energy-aware allocator instead of Algorithm 1."""
    mapping = "interleaved" if scheme == "gopim" else "index"
    th = theta if scheme in ("slim", "slim_prop", "slim_eq", "gopim") else 1.0
    tab = make_tables(wl, hw, mapping, th)
    full = make_tables(wl, hw, "index", 1.0)
    T0_true = (full["comp"] + full["wr"]).mean(0)
    X, M = tab["X"], tab["M"]
    cap = M * hw.mb
    if scheme in ("serial", "pp"):
        R = alloc_serial(X)
    elif scheme in ("slim", "slim_prop", "slim_eq"):
        Rp, Re = alloc_space_proportional(X, hw.budget), alloc_space_equal(X, hw.budget)
        if scheme == "slim_prop":
            R = Rp
        elif scheme == "slim_eq":
            R = Re
        else:  # strongest of the two readings of "allocation by space requirement"
            tp = epoch_time(tab["comp"], tab["wr"], Rp, True)
            te = epoch_time(tab["comp"], tab["wr"], Re, True)
            R = Rp if tp <= te else Re
    elif scheme == "regraphx":
        R = alloc_regraphx(X, tab["kinds"], hw.budget)
    elif scheme in ("gopim_vanilla", "gopim"):
        if aware:
            R = alloc_greedy_aware(tab, hw, cap)
        else:
            R = alloc_greedy(T0_true if T0_pred is None else T0_pred, X, hw.budget, cap)
    else:
        raise ValueError(scheme)
    T = epoch_time(tab["comp"], tab["wr"], R, pipeline=(scheme != "serial"))
    E = epoch_energy(tab, R, T, hw)
    return dict(time=T, energy=E["total"], E=E, R=R, X=X, xbars=float((R * X).sum()),
                idle=idle_fraction(tab, R, T), names=tab["names"], tab=tab)


def idle_fraction(tab, R, total):
    """Per-stage idle percentage of the crossbars during one epoch (cf. Fig. 4 / 15)."""
    busy = effective_times(tab["comp"], tab["wr"], R).sum(0)
    return 100.0 * np.clip(1.0 - busy / total, 0, 1)
