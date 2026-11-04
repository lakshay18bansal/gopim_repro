"""All pipeline-model experiments -> results/pipeline.json, results/*.png"""
import json, math, os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(2)
from pim_model import *
from predictor import Predictor, gen_training_set, stage_features
from gcn_sel import load_graph, adaptive_theta_rule

os.makedirs("results", exist_ok=True)
hw = HW()
OUT = {}

# ------------------------------------------------------------------ datasets
REAL = [("Cora", [1433, 256, 256, 7]), ("Photo", [745, 256, 256, 8])]
# Table III / IV of the paper (statistics only; these graphs are NOT loaded or trained on)
STATS = [("ddi", 4267, 500.5, [256, 256, 256]),
         ("collab", 235868, 8.2, [128, 256, 256, 256]),
         ("ppa", 576289, 73.7, [58, 256, 256, 256]),
         ("proteins", 132534, 597.0, [8, 256, 256, 112]),
         ("arxiv", 169343, 13.7, [128, 256, 256, 40]),
         ("products", 2449029, 50.5, [100, 256, 256, 47])]
# range of per-crossbar mean degree under index mapping quoted in Sec. III-B (Fig. 6)
FIG6 = {"ddi": (151.8, 827.4), "proteins": (1.6, 2266.8), "ppa": (1.0, 1716.9)}


def calibrate_noise(n, avg, target, hw):
    best = (1e9, 1.0)
    for noise in [0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]:
        w = workload_from_stats("c", n, avg, [8, 8, 8], hw, order_noise=noise)
        cnt = np.bincount(np.arange(n) // hw.mb)
        pm = np.bincount(np.arange(n) // hw.mb, weights=w.deg) / cnt
        err = abs(math.log(pm.min() / target[0])) + abs(math.log(pm.max() / target[1]))
        best = min(best, (err, noise))
    return best[1]


def build_all(hw):
    W = {}
    for nm, dims in REAL:
        W[nm] = workload_from_graph(nm, load_graph(nm), dims, hw)
    for nm, n, avg, dims in STATS:
        noise = calibrate_noise(n, avg, FIG6[nm], hw) if nm in FIG6 else 1.0
        W[nm] = workload_from_stats(nm, n, avg, dims, hw, order_noise=noise)
        W[nm].noise = noise
    return W


theta_of = lambda wl: adaptive_theta_rule(wl.avg_deg)


def hw_for(wl, base):
    h = HW(**{**base.__dict__})
    if wl.name == "products":
        h.budget = 1 << 24  # 16 GB as in the paper so that one replica of every stage fits
    return h


t0 = time.time()
W = build_all(hw)
OUT["order_noise"] = {k: getattr(v, "noise", None) for k, v in W.items()}
print("workloads built", round(time.time() - t0, 1), OUT["order_noise"], flush=True)

# ------------------------------------------------------------------ predictor (Fig. 9, Table VII, generalisation)
import pickle
CACHE = "results/predictor_cache.pkl"
print("training predictor ...", flush=True)
X, y, wid = gen_training_set(600, hw, seed=1)
rng = np.random.default_rng(0)
ids = np.unique(wid); rng.shuffle(ids)
te = np.isin(wid, ids[: int(0.2 * len(ids))])  # 8:2 split as in the paper
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
mu, sd = X[~te].mean(0), X[~te].std(0) + 1e-6
Xs = (X - mu) / sd
rmse = lambda p: float(np.sqrt(((p - y[te]) ** 2).mean()))
STEPS = 2500
if os.path.exists(CACHE):
    fig9a, fig9b, fig9c, pred = pickle.load(open(CACHE, "rb"))
else:
    fig9a = {}
    for nm, mdl in [("LR", LinearRegression()), ("DT", DecisionTreeRegressor(random_state=0)),
                    ("SVR", SVR(C=10)), ("GBR", GradientBoostingRegressor(random_state=0))]:
        mdl.fit(Xs[~te], y[~te]); fig9a[nm] = rmse(mdl.predict(Xs[te]))
    fig9a["MLP"] = rmse(Predictor(256, 3, STEPS).fit(X[~te], y[~te]).predict_log(X[te]))
    fig9b = {L: rmse(Predictor(256, L, STEPS).fit(X[~te], y[~te]).predict_log(X[te])) for L in [2, 3, 4, 5]}
    fig9c = {h: rmse(Predictor(h, 3, STEPS).fit(X[~te], y[~te]).predict_log(X[te])) for h in [16, 64, 256, 1024]}
    pred = Predictor(256, 3, STEPS).fit(X, y)  # final predictor trained on all samples
    pickle.dump((fig9a, fig9b, fig9c, pred), open(CACHE, "wb"))
OUT["predictor_model_selection_rmse_log"] = fig9a
OUT["predictor_layers_rmse_log"] = fig9b
OUT["predictor_neurons_rmse_log"] = fig9c
OUT["predictor_n_train_samples"] = int((~te).sum())
print("predictor", fig9a, fig9b, fig9c, flush=True)

fig, ax = plt.subplots(1, 3, figsize=(12, 3))
for a_, d, t in zip(ax, [fig9a, fig9b, fig9c], ["(a) model selection", "(b) # layers", "(c) # hidden neurons"]):
    a_.bar([str(k) for k in d], list(d.values())); a_.set_title(t); a_.set_ylabel("RMSE (log-time)")
plt.tight_layout(); plt.savefig("results/fig9_predictor.png", dpi=130); plt.close()

gen = {}
for nm, wl in W.items():
    h = hw_for(wl, hw)
    full = make_tables(wl, h, "index", 1.0)
    T_true = (full["comp"] + full["wr"]).mean(0)
    T_pred = pred.predict(stage_features(wl.n, wl.dims, wl.avg_deg, h))
    gen[nm] = dict(accuracy=float(100 * (1 - np.mean(np.abs(T_pred - T_true) / T_true))),
                   T_pred=T_pred, T_true=T_true)
OUT["predictor_unseen"] = {k: v["accuracy"] for k, v in gen.items()}
OUT["predictor_unseen_mean"] = float(np.mean([v["accuracy"] for v in gen.values()]))
print("unseen accuracy", OUT["predictor_unseen"], flush=True)

# ------------------------------------------------------------------ main comparison (Fig. 13) + Table VII
SCHEMES = ["serial", "pp", "regraphx", "slim", "gopim_vanilla", "gopim"]
EXTRA = ["slim_prop", "slim_eq"]
main, tab7 = {}, {}
for nm, wl in W.items():
    h = hw_for(wl, hw); th = theta_of(wl); Tp = gen[nm]["T_pred"]
    res = {s: evaluate(wl, h, s, theta=th, T0_pred=Tp if s.startswith("gopim") else None) for s in SCHEMES + EXTRA}
    orc = evaluate(wl, h, "gopim", theta=th)  # profiling / oracle stage times
    base = res["serial"]
    main[nm] = {s: dict(time_us=r["time"] * 1e6, speedup=base["time"] / r["time"],
                        energy_mJ=r["energy"] * 1e3, energy_saving=base["energy"] / r["energy"],
                        xbars=r["xbars"], read_mJ=r["E"]["read"] * 1e3, write_mJ=r["E"]["write"] * 1e3,
                        static_mJ=r["E"]["static"] * 1e3) for s, r in res.items()}
    main[nm].update(theta=th, avg_deg=wl.avg_deg, replicas_gopim=res["gopim"]["R"].tolist(),
                    crossbars_per_replica=res["gopim"]["X"].tolist(),
                    gopim_vs_slim=res["slim"]["time"] / res["gopim"]["time"],
                    gopim_vs_regraphx=res["regraphx"]["time"] / res["gopim"]["time"],
                    gopim_vs_vanilla=res["gopim_vanilla"]["time"] / res["gopim"]["time"],
                    gopim_energy_vs_slim=res["slim"]["energy"] / res["gopim"]["energy"])
    tab7[nm] = dict(ml=base["time"] / res["gopim"]["time"], profiling=base["time"] / orc["time"])
    T0 = gen[nm]["T_true"]
    main[nm]["AG_over_CO_time_ratio"] = float(T0[1] / T0[0])
    print(nm, {s: round(main[nm][s]["speedup"], 1) for s in SCHEMES}, "gopim/slim", round(main[nm]["gopim_vs_slim"], 2), flush=True)
OUT["main"] = main
OUT["table7_ml_vs_profiling"] = tab7

names = list(W.keys())
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
wd = 0.13
for k, s in enumerate(SCHEMES):
    ax[0].bar(np.arange(len(names)) + k * wd, [main[n][s]["speedup"] for n in names], wd, label=s)
    ax[1].bar(np.arange(len(names)) + k * wd, [main[n][s]["energy_saving"] for n in names], wd, label=s)
for a_, t in zip(ax, ["Speedup vs Serial (log)", "Energy saving vs Serial (log)"]):
    a_.set_xticks(np.arange(len(names)) + 2.5 * wd); a_.set_xticklabels(names); a_.set_yscale("log"); a_.set_title(t)
ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig("results/fig13_overall.png", dpi=130); plt.close()

# ------------------------------------------------------------------ ablation (Fig. 14): Serial, +PP, +ISU, GoPIM
abl = {}
for nm, wl in W.items():
    h = hw_for(wl, hw); th = theta_of(wl)
    ser = evaluate(wl, h, "serial"); pp = evaluate(wl, h, "pp")
    tb = make_tables(wl, h, "interleaved", th)
    R1 = np.ones(len(tb["X"])); T_isu = epoch_time(tb["comp"], tb["wr"], R1, True)
    E_isu = epoch_energy(tb, R1, T_isu, h)["total"]
    gp = evaluate(wl, h, "gopim", theta=th, T0_pred=gen[nm]["T_pred"])
    abl[nm] = dict(pp_speedup=ser["time"] / pp["time"], isu_speedup=ser["time"] / T_isu,
                   gopim_speedup=ser["time"] / gp["time"], pp_energy=pp["energy"] / ser["energy"],
                   isu_energy=E_isu / ser["energy"], gopim_energy=gp["energy"] / ser["energy"])
OUT["ablation"] = abl

# ------------------------------------------------------------------ idle time (Fig. 4 / 15)
idle = {}
for nm in ["Cora", "Photo", "ddi"]:
    wl = W[nm]; h = hw_for(wl, hw)
    pp = evaluate(wl, h, "pp")
    idle[nm] = dict(naive=pp["idle"].tolist(), names=pp["names"],
                    gopim=evaluate(wl, h, "gopim", theta=theta_of(wl), T0_pred=gen[nm]["T_pred"])["idle"].tolist())
OUT["idle"] = idle
fig, ax = plt.subplots(1, 3, figsize=(13, 3))
for a_, nm in zip(ax, idle):
    x = np.arange(len(idle[nm]["names"]))
    a_.bar(x - 0.2, idle[nm]["naive"], 0.4, label="Naive (+PP, index mapping)")
    a_.bar(x + 0.2, idle[nm]["gopim"], 0.4, label="GoPIM")
    a_.set_xticks(x); a_.set_xticklabels(idle[nm]["names"], rotation=60, fontsize=7); a_.set_title(nm + ": crossbar idle %")
ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig("results/fig15_idle.png", dpi=130); plt.close()


# ------------------------------------------------------------------ sensitivity
def gopim_custom(wl, h, mapping, th, aware=False, objective="edp"):
    tab = make_tables(wl, h, mapping, th)
    full = make_tables(wl, h, "index", 1.0)
    T0 = (full["comp"] + full["wr"]).mean(0)
    cap = tab["M"] * h.mb
    if aware:
        R = alloc_greedy_aware(tab, h, cap, objective)
    else:
        R = alloc_greedy(T0, tab["X"], h.budget, cap)
    T = epoch_time(tab["comp"], tab["wr"], R, True)
    return T, epoch_energy(tab, R, T, h)["total"], R


sens = {}
sens["theta"] = {}
for nm in ["Cora", "Photo", "ddi", "arxiv"]:
    wl = W[nm]; h = hw_for(wl, hw)
    base_T = gopim_custom(wl, h, "index", 1.0)[0]
    sens["theta"][nm] = {str(t): dict(osu=base_T / gopim_custom(wl, h, "index", t)[0],
                                      isu=base_T / gopim_custom(wl, h, "interleaved", t)[0])
                         for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]}
sens["budget"] = {}
for nm in ["Cora", "Photo", "ddi", "arxiv"]:
    wl = W[nm]; out = {}
    ser = evaluate(wl, hw_for(wl, hw), "serial")
    for b in [2 ** 14, 2 ** 15, 2 ** 16, 2 ** 18, 2 ** 20, 2 ** 22, 2 ** 24]:
        if ser["X"].sum() > b:
            continue
        h = HW(**{**hw.__dict__, "budget": b}); th = theta_of(wl)
        r = {s: ser["time"] / evaluate(wl, h, s, theta=th)["time"] for s in ["slim", "gopim_vanilla", "gopim"]}
        r["gopim_aware_edp"] = ser["time"] / gopim_custom(wl, h, "interleaved", th, True)[0]
        out[str(b)] = r
    sens["budget"][nm] = out
sens["featdim"] = {}
for d in [256, 512, 1024, 2048]:
    wl = workload_from_stats("ddi", 4267, 500.5, [d, d, d], hw, order_noise=W["ddi"].noise)
    ser = evaluate(wl, hw, "serial")
    sens["featdim"][str(d)] = dict(gopim=ser["time"] / evaluate(wl, hw, "gopim", theta=0.5)["time"],
                                   slim=ser["time"] / evaluate(wl, hw, "slim", theta=0.5)["time"])
sens["microbatch"] = {}
gP = load_graph("Photo")
for mb in [16, 32, 64, 128, 256, 512]:
    h = HW(**{**hw.__dict__, "mb": mb})
    wl = workload_from_graph("Photo", gP, [745, 256, 256, 8], h)
    ser = evaluate(wl, h, "serial")
    sens["microbatch"][str(mb)] = dict(gopim=ser["time"] / evaluate(wl, h, "gopim", theta=0.5)["time"],
                                       pp=ser["time"] / evaluate(wl, h, "pp")["time"])
sens["order_noise"] = {}
for noise in [0.0, 0.5, 1.0, 2.0, 4.0, 100.0]:
    wl = workload_from_stats("ddi", 4267, 500.5, [256, 256, 256], hw, order_noise=noise)
    base_T = gopim_custom(wl, hw, "index", 1.0)[0]
    sens["order_noise"][str(noise)] = dict(osu=base_T / gopim_custom(wl, hw, "index", 0.5)[0],
                                           isu=base_T / gopim_custom(wl, hw, "interleaved", 0.5)[0])
sens["write_energy"] = {}
for nm in ["Cora", "Photo", "ddi", "arxiv"]:
    wl = W[nm]; out = {}
    for sc in [0.01, 0.1, 1.0, 3.0]:
        h = HW(**{**hw.__dict__, "write_scale": sc}); th = theta_of(wl)
        ser = evaluate(wl, h, "serial")
        out[str(sc)] = dict(gopim=ser["energy"] / evaluate(wl, h, "gopim", theta=th)["energy"],
                            pp=ser["energy"] / evaluate(wl, h, "pp")["energy"],
                            gopim_aware=ser["energy"] / gopim_custom(wl, h, "interleaved", th, True)[1])
    sens["write_energy"][nm] = out
OUT["sensitivity"] = sens
print("sensitivity done", round(time.time() - t0), flush=True)

# ------------------------------------------------------------------ EXTENSION: write/energy-aware allocation
ext = {}
for nm, wl in W.items():
    h = hw_for(wl, hw); th = theta_of(wl)
    ser = evaluate(wl, h, "serial")
    paper = evaluate(wl, h, "gopim", theta=th, T0_pred=gen[nm]["T_pred"])
    row = dict(serial=dict(time=ser["time"], energy=ser["energy"]),
               paper=dict(time=paper["time"], energy=paper["energy"], xbars=paper["xbars"]))
    for tag, obj in [("aware_time", "time"), ("aware_edp", "edp")]:
        T, E, R = gopim_custom(wl, h, "interleaved", th, True, obj)
        row[tag] = dict(time=T, energy=E, xbars=float((R * paper["X"]).sum()))
    ext[nm] = row
    print(nm, "EDP gain aware_edp vs paper alloc:",
          round(paper["time"] * paper["energy"] / (row["aware_edp"]["time"] * row["aware_edp"]["energy"]), 2),
          "time x", round(row["aware_edp"]["time"] / paper["time"], 2),
          "energy x", round(row["aware_edp"]["energy"] / paper["energy"], 2), flush=True)
OUT["extension_alloc"] = ext
fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
w3 = 0.27
for k, (tag, lab) in enumerate([("paper", "GoPIM Alg.1 (exhaust budget)"), ("aware_time", "write-aware, min latency"),
                                ("aware_edp", "write-aware, min EDP")]):
    ax[0].bar(np.arange(len(names)) + k * w3, [ext[n]["serial"]["time"] / ext[n][tag]["time"] for n in names], w3, label=lab)
    ax[1].bar(np.arange(len(names)) + k * w3, [ext[n]["serial"]["energy"] / ext[n][tag]["energy"] for n in names], w3)
    ax[2].bar(np.arange(len(names)) + k * w3, [ext[n]["serial"]["time"] * ext[n]["serial"]["energy"] / (ext[n][tag]["time"] * ext[n][tag]["energy"]) for n in names], w3)
for a_, t in zip(ax, ["speedup vs Serial", "energy saving vs Serial", "EDP gain vs Serial"]):
    a_.set_xticks(np.arange(len(names)) + w3); a_.set_xticklabels(names, rotation=30); a_.set_yscale("log"); a_.set_title(t)
ax[0].legend(fontsize=6); plt.tight_layout(); plt.savefig("results/fig_ext_alloc.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
for nm in ["Cora", "Photo", "ddi", "arxiv"]:
    ts = sorted(sens["theta"][nm], key=float)
    ax[0].plot([float(t) for t in ts], [sens["theta"][nm][t]["isu"] / sens["theta"][nm][t]["osu"] for t in ts], marker="o", label=nm)
ax[0].set_title("ISU / OSU speedup vs theta"); ax[0].set_xlabel("theta"); ax[0].legend(fontsize=7)
for nm in ["Cora", "Photo", "ddi", "arxiv"]:
    bs = list(sens["budget"][nm])
    ax[1].plot(np.log2([int(b) for b in bs]), [sens["budget"][nm][b]["gopim"] / sens["budget"][nm][b]["slim"] for b in bs], marker="o", label=nm)
ax[1].axhline(1, color="k", lw=0.5); ax[1].set_title("GoPIM / SlimGNN-like vs log2(#crossbars)"); ax[1].legend(fontsize=7)
ns = list(sens["order_noise"])
ax[2].plot(range(len(ns)), [sens["order_noise"][n]["isu"] / sens["order_noise"][n]["osu"] for n in ns], marker="o")
ax[2].set_xticks(range(len(ns))); ax[2].set_xticklabels(ns); ax[2].set_title("ISU/OSU vs vertex-order noise (0 = sorted)")
plt.tight_layout(); plt.savefig("results/fig_sensitivity.png", dpi=130); plt.close()

json.dump(OUT, open("results/pipeline.json", "w"), indent=1, default=float)
print("done", round(time.time() - t0), "s")
