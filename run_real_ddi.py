"""Pipeline model on the REAL ogbl-ddi edge list vs the stat-matched synthetic ddi used in run_pipeline.py.
Also checks the paper's Fig. 6 statement (per-crossbar mean degree 151.8 .. 827.4 under index mapping)."""
import json, warnings
warnings.filterwarnings("ignore")
import numpy as np
from pim_model import *
from ogb_loader import load_ogb

hw = HW()
dims = [256, 256, 256]  # Table IV, ddi
g = load_ogb("ddi")
real = workload_from_graph("ddi-real", g, dims, hw)
syn = workload_from_stats("ddi-stat", 4267, 500.5, dims, hw, order_noise=4.0)
out = {}
for name, wl in [("real", real), ("stat_matched", syn)]:
    cnt = np.bincount(np.arange(wl.n) // hw.mb)
    pm = np.bincount(np.arange(wl.n) // hw.mb, weights=wl.deg) / cnt
    ser = evaluate(wl, hw, "serial")
    r = dict(avg_deg=wl.avg_deg, xbar_mean_deg_min=float(pm.min()), xbar_mean_deg_max=float(pm.max()),
             a_index=float(wl.a_index.mean()), serial_us=ser["time"] * 1e6, X=ser["X"].astype(int).tolist())
    for s in ["pp", "regraphx", "slim", "gopim_vanilla", "gopim"]:
        e = evaluate(wl, hw, s, theta=0.5)
        r[s] = dict(speedup=ser["time"] / e["time"], energy_saving=ser["energy"] / e["energy"], replicas=e["R"].astype(int).tolist())
    r["gopim_vs_slim"] = r["gopim"]["speedup"] / r["slim"]["speedup"]
    r["gopim_vs_vanilla"] = r["gopim"]["speedup"] / r["gopim_vanilla"]["speedup"]
    out[name] = r
    print(name, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k in ("avg_deg", "xbar_mean_deg_min", "xbar_mean_deg_max", "a_index", "gopim_vs_slim", "gopim_vs_vanilla")})
    print("   speedups", {s: round(r[s]["speedup"], 1) for s in ["pp", "regraphx", "slim", "gopim_vanilla", "gopim"]}, "GoPIM replicas", r["gopim"]["replicas"])
json.dump(out, open("results/ddi_real_vs_stat.json", "w"), indent=1)
