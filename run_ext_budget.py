"""Extension 1 (write/energy-aware allocation): EDP / energy / latency vs crossbar budget."""
import json, warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pim_model import *
from gcn_sel import load_graph, adaptive_theta_rule

hw0 = HW()
W = {"Cora": workload_from_graph("Cora", load_graph("Cora"), [1433, 256, 256, 7], hw0),
     "Photo": workload_from_graph("Photo", load_graph("Photo"), [745, 256, 256, 8], hw0),
     "ddi": workload_from_stats("ddi", 4267, 500.5, [256, 256, 256], hw0, order_noise=4.0),
     "arxiv": workload_from_stats("arxiv", 169343, 13.7, [128, 256, 256, 40], hw0)}
BUDGETS = [2 ** 16, 2 ** 18, 2 ** 20, 2 ** 22, 2 ** 24]
out = {}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
for nm, wl in W.items():
    th = adaptive_theta_rule(wl.avg_deg)
    rows = []
    for b in BUDGETS:
        h = HW(budget=b)
        if evaluate(wl, h, "serial")["X"].sum() > b:
            continue
        p = evaluate(wl, h, "gopim", theta=th)                      # paper Algorithm 1
        a = evaluate(wl, h, "gopim", theta=th, aware=True)           # our write/energy-aware (EDP)
        rows.append(dict(budget=b, paper_time=p["time"], paper_energy=p["energy"], paper_xbars=p["xbars"],
                         aware_time=a["time"], aware_energy=a["energy"], aware_xbars=a["xbars"],
                         edp_gain=p["time"] * p["energy"] / (a["time"] * a["energy"]),
                         energy_ratio=a["energy"] / p["energy"], time_ratio=a["time"] / p["time"]))
    out[nm] = rows
    x = [np.log2(r["budget"]) for r in rows]
    ax[0].plot(x, [r["edp_gain"] for r in rows], marker="o", label=nm)
    ax[1].plot(x, [r["energy_ratio"] for r in rows], marker="o", label=nm)
    ax[2].plot(x, [r["time_ratio"] for r in rows], marker="o", label=nm)
for a_, t in zip(ax, ["EDP gain (paper alloc / ours)", "energy: ours / paper alloc", "latency: ours / paper alloc"]):
    a_.set_title(t); a_.set_xlabel("log2(#crossbars)"); a_.axhline(1, color="k", lw=0.5)
ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig("results/fig_ext_budget.png", dpi=130)
json.dump(out, open("results/ext_budget.json", "w"), indent=1, default=float)
for nm, rows in out.items():
    print(nm)
    for r in rows:
        print(f"  2^{int(np.log2(r['budget']))}: EDP gain {r['edp_gain']:.2f}x  energy x{r['energy_ratio']:.2f}  latency x{r['time_ratio']:.2f}  xbars {r['paper_xbars']:.3g}->{r['aware_xbars']:.3g}")
