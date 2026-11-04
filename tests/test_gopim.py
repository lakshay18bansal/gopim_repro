"""Unit tests (no dataset download needed).  Run:  PYTHONPATH=. python -m pytest -q tests"""
import numpy as np
import pytest
import torch

from pim_model import (HW, workload_from_stats, make_tables, epoch_time, effective_times, evaluate,
                       interleave_ids, alloc_greedy, alloc_greedy_aware,
                       alloc_space_proportional, alloc_space_equal, alloc_regraphx, stage_list)
from predictor import stage_features, analytic_T0, Predictor, gen_training_set
from ogb_loader import edge_index_to_graph
import gcn_sel

hw = HW()


def small_wl(n=64 * 40, deg=20.0, dims=(32, 64, 8), noise=1.0, seed=0):
    return workload_from_stats("t", n, deg, list(dims), hw, order_noise=noise, seed=seed)


# ----------------------------------------------------------------------------- mapping
def test_interleaved_mapping_is_a_balanced_partition():
    rng = np.random.default_rng(0)
    deg = rng.lognormal(0, 1.2, 1000)
    xb = interleave_ids(deg, 64)
    k = -(-1000 // 64)
    counts = np.bincount(xb, minlength=k)
    assert counts.sum() == 1000 and counts.max() <= 64 and counts.min() >= 1000 // k
    mean_deg = np.bincount(xb, weights=deg) / counts
    sorted_deg = np.sort(deg)[::-1]
    idx_mean = np.bincount(np.arange(1000) // 64, weights=sorted_deg) / np.bincount(np.arange(1000) // 64)
    spread_isu, spread_idx = mean_deg.max() / mean_deg.min(), idx_mean.max() / idx_mean.min()
    assert spread_isu < 1.6          # interleaved: crossbars hold similar average degree
    assert spread_idx > 3 * spread_isu  # index mapping of degree-sorted ids is far more skewed


def test_interleaved_mapping_matches_between_torch_and_numpy():
    deg = np.random.default_rng(1).lognormal(0, 1, 500)
    a = interleave_ids(deg, 64)
    b = gcn_sel.interleaved_groups(torch.tensor(deg), 64).numpy()
    assert (a == b).all()


# ----------------------------------------------------------------------------- crossbar counts
def test_crossbar_counts_match_paper_table6_for_ddi():
    wl = workload_from_stats("ddi", 4267, 500.5, [256, 256, 256], hw)
    tab = make_tables(wl, hw)
    X = tab["X"].astype(int).tolist()
    assert X[0] == 32                 # paper: 32 crossbars for a 256x256 weight
    assert abs(X[1] - 534) <= 4       # paper: 534 for the aggregation stage (we tile to 536)
    assert tab["names"] == ["CO1", "AG1", "CO2", "AG2", "LC2", "GC2", "LC1", "GC1"]


def test_stage_list_has_4L_stages():
    for L in (1, 2, 3):
        assert len(stage_list(L)) == 4 * L


# ----------------------------------------------------------------------------- pipeline recurrence
def brute_force_pipeline(T):
    M, S = T.shape
    f = np.zeros((M, S))
    for j in range(M):
        for i in range(S):
            prev_stage = f[j, i - 1] if i else 0.0
            prev_mb = f[j - 1, i] if j else 0.0
            f[j, i] = max(prev_stage, prev_mb) + T[j, i]
    return f[-1, -1]


def test_vectorised_pipeline_equals_recurrence():
    rng = np.random.default_rng(0)
    comp = rng.uniform(1, 5, (13, 6)); wr = rng.uniform(0, 1, (13, 6))
    assert epoch_time(comp, wr, np.ones(6), True) == pytest.approx(brute_force_pipeline(comp + wr))


def test_uniform_pipeline_closed_form():
    # paper Eq. 6: T = sum_i T_i + (B-1) * T_max
    T = np.tile(np.array([1.0, 3.0, 2.0]), (10, 1))
    assert epoch_time(T, np.zeros_like(T), np.ones(3), True) == pytest.approx(6.0 + 9 * 3.0)


def test_pipeline_faster_than_serial_and_replicas_help():
    tab = make_tables(small_wl(), hw)
    S = len(tab["X"])
    ser = epoch_time(tab["comp"], tab["wr"], np.ones(S), False)
    pp = epoch_time(tab["comp"], tab["wr"], np.ones(S), True)
    assert pp < ser
    last = pp
    for r in (2, 4, 16, 64, 1000):
        t = epoch_time(tab["comp"], tab["wr"], np.full(S, float(r)), True)
        assert t <= last + 1e-15
        last = t


def test_row_writes_are_not_divided_by_replicas():
    tab = make_tables(small_wl(), hw)
    S = len(tab["X"])
    huge = epoch_time(tab["comp"], tab["wr"], np.full(S, 1e6), True)
    assert huge >= tab["wr"].max()  # latency floor set by the row writes


def test_effective_time_conserves_work_without_replicas():
    comp = np.random.default_rng(0).uniform(1, 2, (7, 3)); wr = np.ones((7, 3))
    assert np.allclose(effective_times(comp, wr, np.ones(3)), comp + wr)


# ----------------------------------------------------------------------------- selective updating in the model
def test_selective_updating_reduces_write_time_and_isu_beats_osu():
    wl = small_wl(noise=0.0)  # fully degree-sorted vertex order (worst case for index mapping)
    full = make_tables(wl, hw, "index", 1.0)["wr"][:, 1]
    osu = make_tables(wl, hw, "index", 0.5)["wr"][:, 1]
    isu = make_tables(wl, hw, "interleaved", 0.5)["wr"][:, 1]
    assert full.max() == pytest.approx(64 * hw.t_write)
    assert osu.max() == pytest.approx(full.max())           # slowest crossbar still writes all its rows
    assert isu.max() < 0.6 * full.max()                      # interleaving spreads the savings evenly
    assert isu.sum() == pytest.approx(osu.sum(), rel=0.02)   # same total number of writes


def test_write_fraction_follows_refresh_period():
    wl = small_wl()
    full = make_tables(wl, hw, "interleaved", 1.0)["wr"][:, 1].sum()
    half = make_tables(wl, hw, "interleaved", 0.5)["wr"][:, 1].sum()
    assert half / full == pytest.approx((19 * 0.5 + 1) / 20, abs=0.02)


# ----------------------------------------------------------------------------- allocation
@pytest.mark.parametrize("budget", [1 << 12, 1 << 16, 1 << 20])
def test_allocators_respect_budget(budget):
    h = HW(budget=budget)
    tab = make_tables(small_wl(), h)
    X = tab["X"]
    if X.sum() > budget:
        pytest.skip("one replica does not fit")
    T0 = (tab["comp"] + tab["wr"]).mean(0)
    for R in (alloc_greedy(T0, X, budget, tab["M"] * 64),
              alloc_greedy_aware(tab, h, tab["M"] * 64),
              alloc_space_proportional(X, budget),
              alloc_space_equal(X, budget),
              alloc_regraphx(X, tab["kinds"], budget)):
        assert (R >= 1).all()
        assert (R * X).sum() <= budget + 1e-6


def test_greedy_gives_replicas_to_the_bottleneck_stage():
    X = np.array([10.0, 10.0, 10.0])
    T0 = np.array([1.0, 100.0, 5.0])
    R = alloc_greedy(T0, X, 400, cap=1000)
    assert R.argmax() == 1
    adj = T0 / R
    assert adj.max() / np.median(adj) < 3  # replica-adjusted times are roughly levelled


def test_aware_allocator_not_worse_on_edp_when_budget_is_oversized():
    h = HW(budget=1 << 22)
    wl = small_wl(n=64 * 20, deg=5.0)
    p = evaluate(wl, h, "gopim", theta=0.8)
    a = evaluate(wl, h, "gopim", theta=0.8, aware=True)
    assert a["time"] * a["energy"] <= p["time"] * p["energy"] * 1.001
    assert a["xbars"] <= p["xbars"]


def test_scheme_ordering_on_a_small_graph():
    h = HW(budget=1 << 20)
    wl = small_wl(n=64 * 60, deg=40.0, dims=(64, 128, 128, 8))
    t = {s: evaluate(wl, h, s, theta=0.5)["time"] for s in ["serial", "pp", "slim", "gopim_vanilla", "gopim"]}
    assert t["serial"] > t["pp"] > t["slim"]
    assert t["gopim"] <= t["gopim_vanilla"] * 1.001
    assert t["gopim"] < t["slim"]


def test_energy_components_add_up():
    e = evaluate(small_wl(), hw, "pp")["E"]
    assert e["read"] > 0 and e["write"] > 0 and e["static"] > 0
    assert e["total"] == pytest.approx(e["read"] + e["write"] + e["static"])


# ----------------------------------------------------------------------------- predictor
def test_stage_features_shape_and_onehot():
    f = stage_features(10000, [64, 128, 128, 7], 12.0, hw)
    assert f.shape == (12, 14)
    assert (f[:, 10:].sum(1) == 1).all()


def test_analytic_ground_truth_matches_table_builder():
    n = 64 * 50
    wl = workload_from_stats("t", n, 30.0, [100, 64, 8], hw, seed=3)
    truth = (make_tables(wl, hw, "index", 1.0)["comp"] + make_tables(wl, hw, "index", 1.0)["wr"]).mean(0)
    assert np.allclose(analytic_T0(n, wl.dims, wl.deg, hw), truth, rtol=1e-6)


def test_predictor_learns_the_time_model():
    X, y, w = gen_training_set(120, hw, seed=0)
    idx = np.arange(len(y)); tr = idx % 5 != 0; te = ~tr
    p = Predictor(64, 3, steps=600).fit(X[tr], y[tr])
    rmse = np.sqrt(((p.predict_log(X[te]) - y[te]) ** 2).mean())
    assert rmse < 0.3 * y.std()


# ----------------------------------------------------------------------------- OGB helper
def test_edge_index_to_graph_symmetrises_and_dedups():
    ei = torch.tensor([[0, 1, 1, 2, 2], [1, 0, 2, 1, 2]])  # duplicates and one self loop
    g = edge_index_to_graph(ei, 3)
    pairs = set(map(tuple, g["edge_index"].t().tolist()))
    assert pairs == {(0, 1), (1, 0), (1, 2), (2, 1)}
    assert g["deg"].tolist() == [1.0, 2.0, 1.0]


# ----------------------------------------------------------------------------- selective-update trainer
def toy_graph(n=256, d=15, c=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, c, (n,), generator=g)
    x = torch.randn(n, d, generator=g) + 2.0 * torch.nn.functional.one_hot(y, c).float().repeat(1, d // c)
    ei = torch.randint(0, n, (2, 4 * n), generator=g)
    graph = edge_index_to_graph(ei, n)
    loops = torch.arange(n).repeat(2, 1)
    ei2 = torch.cat([graph["edge_index"], loops], 1)
    dh = graph["deg"] + 1
    A = torch.sparse_coo_tensor(ei2, (dh[ei2[0]] * dh[ei2[1]]).pow(-0.5), (n, n)).coalesce().to_sparse_csr()
    perm = torch.randperm(n, generator=g)
    tr = torch.zeros(n, dtype=torch.bool); va = tr.clone(); te = tr.clone()
    tr[perm[:60]] = True; va[perm[60:100]] = True; te[perm[100:]] = True
    return dict(x=x, y=y, A=A, deg=graph["deg"], masks=(tr, va, te), n=n, n_classes=c,
                edge_index=graph["edge_index"], avg_deg=graph["avg_deg"])


@pytest.mark.parametrize("mode", ["full", "degree", "random", "drift", "driftdeg"])
def test_training_modes_run_and_learn(mode):
    g = toy_graph()
    r = gcn_sel.train_run(g, mode, 0.5, seed=0, epochs=40, layers=2, hid=16, return_writes=True)
    assert r["test"] > 0.45  # chance level is 0.33
    if mode == "full":
        assert r["write_frac"] == pytest.approx(1.0)
    else:  # 19 of 20 epochs write theta of the rows, one epoch writes all of them
        assert 0.45 < r["write_frac"] < 0.65


def test_adaptive_threshold_rule():
    assert gcn_sel.adaptive_theta_rule(3.9) == 0.8
    assert gcn_sel.adaptive_theta_rule(8.0) == 0.8
    assert gcn_sel.adaptive_theta_rule(31.0) == 0.5
