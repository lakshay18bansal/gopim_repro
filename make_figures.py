"""Builds every figure and table used in the report/slides from the raw results.

  baseline_results/{figures,tables}      -> reproduction of the paper (Cora, Photo, pipeline model)
  contribution_results/{figures,tables}  -> our two additions
Tables are written as CSV (for reading) and .tex (\\input into the report).
"""
import csv, json, os, collections, warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 220,
                     "font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5})
C = dict(serial="#8c8c8c", pp="#c9a227", regraphx="#7a9e9f", slim="#c0504d", vanilla="#5b8fd1", gopim="#1f4e9e",
         paper="#111111", degree="#c0504d", random="#9a9a9a", drift="#3c9d6b", driftdeg="#1f4e9e", full="#222222")
B, K = "baseline_results", "contribution_results"
for d in (B, K):
    for s in ("figures", "tables"):
        os.makedirs(f"{d}/{s}", exist_ok=True)

P = json.load(open("results/pipeline.json"))
A = json.load(open("results/accuracy_summary.json"))
E = json.load(open("results/ext_budget.json"))
D = json.load(open("results/ddi_real_vs_stat.json"))
rows = [json.loads(l) for l in open("results/accuracy.jsonl")]
acc = {(r["graph"], r["mode"], r["theta"], r["seed"]): r for r in rows}

# values read off the paper (Fig. 13 / 14 / Table V / Table VI / text)
PAPER_SPEEDUP = {"Cora": 3460.5, "ddi": 3454.3, "collab": 36.82, "ppa": 10.18, "proteins": 71.64, "arxiv": 64.78, "products": 5.9}
PAPER_PP = {"ddi": 2.598, "collab": 3.473, "ppa": 3.090, "proteins": 2.516, "arxiv": 2.663}
PAPER_ISU = {"ddi": 5.656, "collab": 3.694, "ppa": 3.324, "proteins": 2.817, "arxiv": 3.172}
PAPER_ENERGY_NORM = {"ddi": 0.207, "collab": 0.251, "ppa": 0.247, "proteins": 0.287, "arxiv": 0.268}
PAPER_REPL_DDI = [59, 364, 60, 616, 61, 487, 61, 484]
GRAPHS = ["Cora", "Photo", "ddi", "collab", "ppa", "proteins", "arxiv", "products"]
SCH = ["pp", "regraphx", "slim", "gopim_vanilla", "gopim"]
LAB = dict(pp="+PP (no replicas)", regraphx="ReGraphX", slim="SlimGNN-like", gopim_vanilla="GoPIM-Vanilla", gopim="GoPIM")


def write_table(path, header, body, tex_align=None, caption_note=None):
    with open(path + ".csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(body)
    al = tex_align or "l" + "r" * (len(header) - 1)
    import re
    fix = lambda c: re.sub(r"(?<![\w$\-])-(?=\d)", "$-$", str(c).replace("%", "\\%").replace("_", "\\_")) if not str(c).count("\\%") else str(c)
    with open(path + ".tex", "w") as f:
        f.write("\\begin{tabular}{" + al + "}\n\\hline\n")
        f.write(" & ".join(h.replace("%", "\\%").replace("_", "\\_") for h in header) + " \\\\\n\\hline\n")
        for r in body:
            f.write(" & ".join(fix(c) for c in r) + " \\\\\n")
        f.write("\\hline\n\\end{tabular}\n")


def save(fig, folder, name):
    fig.savefig(f"{folder}/figures/{name}.png", bbox_inches="tight")
    plt.close(fig)


# ============================================================ BASELINE
# ---- B1 accuracy vs theta (degree / random vs full)
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.5))
for a_, g in zip(ax, ["Cora", "Photo"]):
    full, fs = A[g]["full_test"], A[g]["full_test_std"]
    a_.axhspan(full - fs, full + fs, color=C["full"], alpha=0.08)
    a_.axhline(full, color=C["full"], ls="--", lw=1, label=f"full update ({full:.1f}%)")
    for m, lab in (("degree", "degree-based (GoPIM)"), ("random", "random (control)")):
        pts = A[g]["modes"][m]
        a_.errorbar([p["theta"] for p in pts], [p["test"] for p in pts], [p["test_std"] for p in pts], marker="o", ms=3,
                    lw=1.2, capsize=2, color=C[m], label=lab)
    rule = 0.8 if g == "Cora" else 0.5
    a_.axvline(rule, color=C["paper"], lw=0.8, ls=":")
    a_.text(rule + 0.01, 0.5, "paper's rule", fontsize=6.5, transform=a_.get_xaxis_transform(), rotation=90, va="center")
    a_.set_title(f"{g} (avg. degree {3.9 if g == 'Cora' else 31.1})")
    a_.set_xlabel("update threshold $\\theta$ (fraction of vertices updated every epoch)")
    a_.set_ylabel("test accuracy (%)")
    a_.legend(loc="lower right")
fig.tight_layout(); save(fig, B, "fig_accuracy_vs_theta")

# ---- B2 speedup (Fig. 13 analogue)
fig, ax = plt.subplots(figsize=(7.1, 2.8))
w = 0.15
x = np.arange(len(GRAPHS))
cols = [C["pp"], C["regraphx"], C["slim"], C["vanilla"], C["gopim"]]
for k, s in enumerate(SCH):
    ax.bar(x + (k - 2) * w, [P["main"][g][s]["speedup"] for g in GRAPHS], w, color=cols[k], label=LAB[s])
pg = [g for g in GRAPHS if g in PAPER_SPEEDUP]
ax.scatter([GRAPHS.index(g) + 2 * w for g in pg], [PAPER_SPEEDUP[g] for g in pg], marker="D", s=22, color=C["paper"],
           zorder=5, label="GoPIM, paper (Fig. 13/17)")
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(GRAPHS)
ax.set_ylabel("speedup over Serial (log scale)")
ax.legend(ncol=6, fontsize=6.3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, columnspacing=0.8, handlelength=1.2)
ax.set_ylim(1, 1e4)
fig.tight_layout(); save(fig, B, "fig_speedup_vs_paper")

# ---- B3 energy saving
fig, ax = plt.subplots(figsize=(7.1, 2.6))
for k, s in enumerate(SCH):
    ax.bar(x + (k - 2) * w, [P["main"][g][s]["energy_saving"] for g in GRAPHS], w, color=cols[k], label=LAB[s])
pe = [g for g in GRAPHS if g in PAPER_ENERGY_NORM]
ax.scatter([GRAPHS.index(g) + 2 * w for g in pe], [1 / PAPER_ENERGY_NORM[g] for g in pe], marker="D", s=22, color=C["paper"], zorder=5,
           label="GoPIM, paper (Fig. 14b)")
ax.axhline(1, color="k", lw=0.7)
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(GRAPHS)
ax.set_ylabel("energy saving over Serial (log; <1 = worse)")
ax.legend(ncol=6, fontsize=6.3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, columnspacing=0.8, handlelength=1.2)
fig.tight_layout(); save(fig, B, "fig_energy_vs_paper")

# ---- B4 ablation (Fig. 14 analogue)
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.5), sharey=True)
G5 = ["ddi", "collab", "ppa", "proteins", "arxiv"]
x5 = np.arange(5)
for a_, who in zip(ax, ["ours", "paper"]):
    if who == "ours":
        v = [[P["ablation"][g][k] for g in G5] for k in ("pp_speedup", "isu_speedup", "gopim_speedup")]
    else:
        v = [[PAPER_PP[g] for g in G5], [PAPER_ISU[g] for g in G5], [PAPER_SPEEDUP[g] for g in G5]]
    for k, (lab, c) in enumerate([("+PP", C["pp"]), ("+PP+ISU", C["vanilla"]), ("GoPIM (all)", C["gopim"])]):
        a_.bar(x5 + (k - 1) * 0.26, v[k], 0.26, color=c, label=lab)
    a_.set_yscale("log"); a_.set_xticks(x5); a_.set_xticklabels(G5)
    a_.set_title("this reproduction" if who == "ours" else "paper, Fig. 14a")
ax[0].set_ylabel("speedup over Serial (log)"); ax[0].legend(fontsize=6.5)
fig.tight_layout(); save(fig, B, "fig_ablation_vs_paper")

# ---- B5 idle time
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.3), sharey=True)
for a_, g in zip(ax, ["Cora", "Photo", "ddi"]):
    I = P["idle"][g]; xi = np.arange(len(I["names"]))
    a_.bar(xi - 0.2, I["naive"], 0.4, color=C["pp"], label="pipelined, no replicas")
    a_.bar(xi + 0.2, I["gopim"], 0.4, color=C["gopim"], label="GoPIM")
    a_.set_xticks(xi); a_.set_xticklabels(I["names"], rotation=70, fontsize=6)
    a_.set_title(f"{g}: mean idle {np.mean(I['naive']):.0f}% $\\to$ {np.mean(I['gopim']):.0f}%")
ax[0].set_ylabel("crossbar idle time (%)"); ax[0].legend(fontsize=6)
fig.tight_layout(); save(fig, B, "fig_idle_time")

# ---- B6 predictor
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.2))
for a_, d, t, xl in zip(ax, [P["predictor_model_selection_rmse_log"], P["predictor_layers_rmse_log"], P["predictor_neurons_rmse_log"]],
                        ["(a) model choice", "(b) layers (incl. input/output)", "(c) hidden neurons"], ["", "", ""]):
    a_.bar([str(k) for k in d], list(d.values()), color=C["gopim"], width=0.6)
    a_.set_title(t); a_.set_ylabel("RMSE of log(time)")
    a_.set_yscale("log")
fig.tight_layout(); save(fig, B, "fig_predictor")

# ---- B7 sensitivity
S_ = P["sensitivity"]
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.3))
d = S_["featdim"]; ax[0].plot([int(k) for k in d], [v["gopim"] for v in d.values()], "o-", color=C["gopim"], label="GoPIM")
ax[0].plot([int(k) for k in d], [v["slim"] for v in d.values()], "s--", color=C["slim"], label="SlimGNN-like")
ax[0].set_xscale("log", base=2); ax[0].set_yscale("log"); ax[0].set_xticks([256, 512, 1024, 2048]); ax[0].set_xticklabels(["256", "512", "1024", "2048"]); ax[0].set_yticks([100, 200, 500, 1000, 2000]); ax[0].set_yticklabels(["100", "200", "500", "1000", "2000"]); ax[0].minorticks_off(); ax[0].set_xlabel("vertex feature dimension"); ax[0].set_ylabel("speedup over Serial"); ax[0].set_title("(a) feature size (ddi)"); ax[0].legend()
d = S_["microbatch"]; ax[1].plot([int(k) for k in d], [v["gopim"] for v in d.values()], "o-", color=C["gopim"])
ax[1].set_xscale("log", base=2); ax[1].set_xticks([16, 32, 64, 128, 256, 512]); ax[1].set_xticklabels(["16", "32", "64", "128", "256", "512"]); ax[1].minorticks_off()
ax[1].set_xlabel("micro-batch size (vertices)"); ax[1].set_ylabel("speedup over Serial"); ax[1].set_title("(b) micro-batch size (Photo)")
for g, c in zip(["Cora", "Photo", "ddi", "arxiv"], ["#c0504d", "#3c9d6b", "#1f4e9e", "#c9a227"]):
    d = S_["budget"][g]; ks = list(d)
    ax[2].plot(np.log2([int(k) for k in ks]), [d[k]["gopim"] / d[k]["slim"] for k in ks], "o-", ms=3, color=c, label=g)
ax[2].axhline(1, color="k", lw=0.6); ax[2].set_xlabel("log$_2$ (number of crossbars available)"); ax[2].set_title("(c) GoPIM / SlimGNN-like", pad=16); ax[2].set_ylabel("speedup ratio"); ax[2].legend(fontsize=6, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.98), frameon=False, columnspacing=0.7, handlelength=1.0)
fig.tight_layout(); save(fig, B, "fig_sensitivity")

# ---- B8 ISU vs OSU
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.3))
for g, c in zip(["Cora", "Photo", "ddi", "arxiv"], ["#c0504d", "#3c9d6b", "#1f4e9e", "#c9a227"]):
    d = S_["theta"][g]; ks = sorted(d, key=float)
    ax[0].plot([float(k) for k in ks], [d[k]["isu"] / d[k]["osu"] for k in ks], "o-", ms=3, color=c, label=g)
ax[0].set_xlabel("$\\theta$"); ax[0].set_ylabel("speedup of ISU over OSU"); ax[0].legend(fontsize=6); ax[0].set_title("(a) interleaved vs index mapping")
d = S_["order_noise"]; ks = list(d)
ax[1].plot(range(len(ks)), [d[k]["isu"] / d[k]["osu"] for k in ks], "o-", color=C["gopim"])
ax[1].set_xticks(range(len(ks))); ax[1].set_xticklabels(["sorted" if k == "0.0" else ("random" if k == "100.0" else k) for k in ks], fontsize=6.5)
ax[1].set_xlabel("how well vertex ids follow degree order"); ax[1].set_title("(b) ddi-like graph, $\\theta=0.5$")
fig.tight_layout(); save(fig, B, "fig_isu_vs_osu")

# ---- B9 Fig. 6 analogue on real ogbl-ddi + replica table
try:
    from ogb_loader import load_ogb
    from pim_model import interleave_ids
    deg = load_ogb("ddi")["deg"].numpy(); n = len(deg)
    idx = np.bincount(np.arange(n) // 64, weights=deg) / np.bincount(np.arange(n) // 64)
    xb = interleave_ids(deg, 64); isu = np.bincount(xb, weights=deg) / np.bincount(xb)
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.plot(idx, color=C["slim"], lw=1.2, label=f"index mapping ({idx.min():.1f} to {idx.max():.1f})")
    ax.plot(isu, color=C["gopim"], lw=1.2, label=f"interleaved ({isu.min():.1f} to {isu.max():.1f})")
    ax.set_xlabel("crossbar id"); ax.set_ylabel("mean degree of mapped vertices"); ax.legend(fontsize=6.5)
    ax.set_title("real ogbl-ddi (paper Fig. 6: 151.8 to 827.4)", fontsize=7.5)
    fig.tight_layout(); save(fig, B, "fig_ddi_degree_per_crossbar")
    np.save("results/ddi_idx_isu.npy", np.stack([idx, isu]))
except Exception as e:
    print("ddi figure skipped", e)

names8 = ["CO1", "AG1", "CO2", "AG2", "LC2", "GC2", "LC1", "GC1"]
ddi_r = D["real"]
fig, ax = plt.subplots(figsize=(3.5, 2.3))
xr = np.arange(8)
ax.bar(xr - 0.2, ddi_r["gopim"]["replicas"], 0.4, color=C["gopim"], label="this reproduction (real ddi)")
ax.bar(xr + 0.2, PAPER_REPL_DDI, 0.4, color=C["paper"], alpha=0.75, label="paper, Table VI")
ax.set_xticks(xr); ax.set_xticklabels(names8, fontsize=6.5); ax.set_ylabel("replicas"); ax.set_ylim(0, 800); ax.legend(fontsize=6.5, loc="upper center", ncol=1)
fig.tight_layout(); save(fig, B, "fig_replicas_ddi")

# ---- tables (baseline)
def f1(v): return f"{v:.1f}"
def f2(v): return f"{v:.2f}"
body = []
for g in ["Cora", "Photo"]:
    s = A[g]; m = s["modes"]
    rule = "degree_rule"; 
    body.append([g, f"{s['full_test']:.2f} $\\pm$ {s['full_test_std']:.2f}",
                 f"{m['degree_rule']['test']:.2f} ({m['degree_rule']['test'] - s['full_test']:+.2f})", f"{m['degree_rule']['theta']:.1f}",
                 f"{m['degree_adaptive']['test']:.2f} ({m['degree_adaptive']['test'] - s['full_test']:+.2f})", f"{m['degree_adaptive']['theta']:.1f}",
                 f"{m['random_rule']['test']:.2f} ({m['random_rule']['test'] - s['full_test']:+.2f})"])
write_table(f"{B}/tables/T1_accuracy", ["Graph", "Full update", "Degree, rule", "$\\theta$", "Degree, adaptive", "$\\theta$", "Random, rule"], body, "lrrcrcr")

body = []
for g in GRAPHS:
    r = P["main"][g]
    body.append([g, f"{r['avg_deg']:.1f}", f"{r['theta']:.1f}"] + [f1(r[s]["speedup"]) if r[s]["speedup"] < 100 else f"{r[s]['speedup']:.0f}" for s in SCH])
write_table(f"{B}/tables/T2_speedup", ["Graph", "Avg. deg.", "$\\theta$", "+PP", "ReGraphX", "SlimGNN-like", "Vanilla", "GoPIM"], body, "lrrrrrrr")
body = []
for g in GRAPHS:
    r = P["main"][g]
    body.append([g] + [f2(r[s]["energy_saving"]) for s in SCH])
write_table(f"{B}/tables/T3_energy", ["Graph", "+PP", "ReGraphX", "SlimGNN-like", "Vanilla", "GoPIM"], body, "lrrrrr")

body = []
for g in ["Cora", "ddi", "collab", "ppa", "proteins", "arxiv"]:
    ours = P["main"][g]["gopim"]["speedup"]
    body.append([g, f"{PAPER_SPEEDUP[g]:.1f}", f"{ours:.1f}", f"{ours / PAPER_SPEEDUP[g]:.2f}"])
write_table(f"{B}/tables/T4_paper_vs_ours_speedup", ["Graph", "Paper", "Ours", "Ours / paper"], body, "lrrr")

m = P["main"]
rel = lambda k: [m[g][k] for g in GRAPHS]
body = [["GoPIM vs SlimGNN-like", "2.1 (1.4--2.9)", f"{np.mean(rel('gopim_vs_slim')):.2f} ({min(rel('gopim_vs_slim')):.2f}--{max(rel('gopim_vs_slim')):.2f})"],
        ["GoPIM vs ReGraphX", "2.4 (1.7--2.9)", f"{np.mean(rel('gopim_vs_regraphx')):.2f} ({min(rel('gopim_vs_regraphx')):.2f}--{max(rel('gopim_vs_regraphx')):.2f})"],
        ["GoPIM vs GoPIM-Vanilla", "1.5 (1.1--2.0)", f"{np.mean(rel('gopim_vs_vanilla')):.2f} ({min(rel('gopim_vs_vanilla')):.2f}--{max(rel('gopim_vs_vanilla')):.2f})"],
        ["Energy saving vs Serial (5 OGB graphs)", "4.0", f"{np.mean([m[g]['gopim']['energy_saving'] for g in G5]):.2f}"]]
write_table(f"{B}/tables/T5_mean_gains", ["Comparison", "Paper: mean (range)", "Ours: mean (range)"], body, "lrr")

body = [[nm, f"{P['predictor_unseen'][nm]:.1f}", f"{P['table7_ml_vs_profiling'][nm]['ml']:.1f}", f"{P['table7_ml_vs_profiling'][nm]['profiling']:.1f}",
         f"{100 * abs(P['table7_ml_vs_profiling'][nm]['ml'] / P['table7_ml_vs_profiling'][nm]['profiling'] - 1):.1f}"] for nm in GRAPHS]
write_table(f"{B}/tables/T6_predictor", ["Graph", "Pred. accuracy (%)", "Speedup, ML", "Speedup, oracle", "Gap (%)"], body, "lrrrr")

body = []
for key, lab in (("real", "real ogbl-ddi edges"), ("stat_matched", "stat-matched synthetic")):
    r = D[key]
    body.append([lab, f"{r['xbar_mean_deg_min']:.0f}--{r['xbar_mean_deg_max']:.0f}", f"{r['gopim']['speedup']:.0f}", f"{r['gopim_vs_slim']:.2f}", f"{r['gopim_vs_vanilla']:.2f}"])
body.append(["paper (Fig. 6 / 13)", "152--827", "3454", "--", "--"])
write_table(f"{B}/tables/T7_ddi_real_vs_stat", ["ddi model input", "Mean degree per crossbar", "GoPIM speedup", "vs SlimGNN-like", "vs Vanilla"], body, "lrrrr")

body = [[nm, X, R, p] for nm, X, R, p in zip(names8, ddi_r["X"], ddi_r["gopim"]["replicas"], PAPER_REPL_DDI)]
write_table(f"{B}/tables/T8_replicas_ddi", ["Stage", "Crossbars per replica", "Replicas (ours)", "Replicas (paper)"], body, "lrrr")

body = [[g, f"{P['main'][g]['AG_over_CO_time_ratio']:.1f}"] for g in GRAPHS]
write_table(f"{B}/tables/T9_stage_ratio", ["Graph", "AG / CO time"], body, "lr")

# ============================================================ CONTRIBUTION A: drift-aware updating
THETAS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.6))
for a_, g in zip(ax, ["Cora", "Photo"]):
    full, fs = A[g]["full_test"], A[g]["full_test_std"]
    a_.axhspan(full - fs, full + fs, color=C["full"], alpha=0.08)
    a_.axhline(full, color=C["full"], ls="--", lw=1, label="full update")
    for m, lab in (("degree", "degree (paper)"), ("drift", "drift only (ours)"), ("driftdeg", "drift $\\times$ degree (ours)")):
        pts = A[g]["modes"][m]
        a_.errorbar([p["theta"] for p in pts], [p["test"] for p in pts], [p["test_std"] for p in pts], marker="o", ms=3, lw=1.2,
                    capsize=2, color=C[m], label=lab)
    a_.set_xlabel("update threshold $\\theta$"); a_.set_ylabel("test accuracy (%)"); a_.set_title(g)
    if g == "Photo":
        a_.set_ylim(30, 92)
    a_.legend(loc="lower right", fontsize=6.5)
fig.tight_layout(); save(fig, K, "fig_drift_accuracy")

# paired differences
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.2), sharey=False)
pair_rows = []
for a_, g in zip(ax, ["Cora", "Photo"]):
    mu, se = [], []
    for t in THETAS[:-1]:
        diff = np.array([100 * (acc[(g, "driftdeg", t, s)]["test"] - acc[(g, "degree", t, s)]["test"]) for s in range(6)])
        mu.append(diff.mean()); se.append(diff.std(ddof=1) / np.sqrt(6))
        pair_rows.append([g, f"{t:.1f}", f"{diff.mean():+.2f} $\\pm$ {diff.std(ddof=1) / np.sqrt(6):.2f}", f"{int((diff > 0).sum())}/6"])
    a_.bar(range(len(mu)), mu, yerr=se, capsize=2, color=[C["driftdeg"] if v > 0 else C["slim"] for v in mu], width=0.6)
    a_.axhline(0, color="k", lw=0.7)
    a_.set_xticks(range(len(mu))); a_.set_xticklabels([f"{t:.1f}" for t in THETAS[:-1]])
    a_.set_xlabel("$\\theta$"); a_.set_title(f"{g}: drift$\\times$degree minus degree"); a_.set_ylabel("test accuracy gain (points)")
fig.tight_layout(); save(fig, K, "fig_drift_paired_gain")
write_table(f"{K}/tables/C1_paired_gain", ["Graph", "$\\theta$", "Gain (points, mean $\\pm$ SE)", "Seeds improved"], pair_rows, "lcrc")

# accuracy vs write budget
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.4))
for a_, g in zip(ax, ["Cora", "Photo"]):
    full = A[g]["full_test"]
    a_.axhline(full, color=C["full"], ls="--", lw=1, label="full update (100% of rows)")
    for m, lab in (("degree", "degree (paper)"), ("driftdeg", "drift $\\times$ degree (ours)")):
        pts = A[g]["modes"][m]
        a_.plot([100 * p["write_frac"] for p in pts], [p["test"] for p in pts], "o-", ms=3, lw=1.2, color=C[m], label=lab)
    a_.set_xlabel("rows written, % of full update"); a_.set_ylabel("test accuracy (%)"); a_.set_title(g)
    if g == "Photo":
        a_.set_ylim(40, 92)
    a_.legend(fontsize=6.5, loc="lower right")
fig.tight_layout(); save(fig, K, "fig_drift_accuracy_vs_writes")

body = []
for g in ["Cora", "Photo"]:
    s = A[g]; full = s["full_test"]
    for m, lab in (("degree", "degree (paper)"), ("driftdeg", "drift $\\times$ degree (ours)")):
        for kind, kl in (("rule", "paper's rule"), ("adaptive", "val.-benchmarked")):
            p = s["modes"][f"{m}_{kind}"]
            body.append([g, lab, kl, f"{p['theta']:.1f}", f"{p['test']:.2f} $\\pm$ {p['test_std']:.2f}", f"{p['test'] - full:+.2f}", f"{100 * p['write_frac']:.0f}\\%"])
write_table(f"{K}/tables/C2_drift_thresholds", ["Graph", "Policy", "$\\theta$ chosen by", "$\\theta$", "Test acc.", "vs full", "Rows written"], body, "llcrrrr")

body = []
for g in ["Cora", "Photo"]:
    for t in THETAS[:-1]:
        row = [g, f"{t:.1f}"]
        for m in ("degree", "drift", "driftdeg"):
            p = [q for q in A[g]["modes"][m] if q["theta"] == t][0]
            row.append(f"{p['test']:.1f} $\\pm$ {p['test_std']:.1f}")
        body.append(row)
write_table(f"{K}/tables/C3_drift_full_sweep", ["Graph", "$\\theta$", "Degree", "Drift only", "Drift$\\times$degree"], body, "lcrrr")

# ============================================================ CONTRIBUTION B: write/energy-aware allocation
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.3))
cols4 = dict(Cora="#c0504d", Photo="#3c9d6b", ddi="#1f4e9e", arxiv="#c9a227")
for g, rws in E.items():
    xx = [np.log2(r["budget"]) for r in rws]
    ax[0].plot(xx, [r["edp_gain"] for r in rws], "o-", ms=3, color=cols4[g], label=g)
    ax[1].plot(xx, [r["energy_ratio"] for r in rws], "o-", ms=3, color=cols4[g])
    ax[2].plot(xx, [r["time_ratio"] for r in rws], "o-", ms=3, color=cols4[g])
for a_, t in zip(ax, ["EDP gain (paper allocator / ours)", "energy: ours / paper allocator", "latency: ours / paper allocator"]):
    a_.set_title(t, fontsize=7.5); a_.set_xlabel("log$_2$ (crossbar budget)"); a_.axhline(1, color="k", lw=0.6)
ax[0].legend(fontsize=6.5); ax[1].set_yscale("log"); ax[0].set_yscale("log")
fig.tight_layout(); save(fig, K, "fig_aware_allocation_vs_budget")

body = []
for g, rws in E.items():
    for r in rws:
        body.append([g, f"$2^{{{int(np.log2(r['budget']))}}}$", f"{r['paper_xbars']:.2g}", f"{r['aware_xbars']:.2g}", f"{r['time_ratio']:.2f}", f"{r['energy_ratio']:.2f}", f"{r['edp_gain']:.2f}"])
write_table(f"{K}/tables/C4_aware_allocation", ["Graph", "Budget", "Xbars, paper alloc.", "Xbars, ours", "Latency ratio", "Energy ratio", "EDP gain"], body, "lrrrrrr")

fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.2), sharey=False)
for a_, g in zip(ax, ["Cora", "Photo", "ddi"]):
    we = S_["write_energy"][g]; ks = sorted(we, key=float)
    xs = [float(k) for k in ks]
    a_.plot(xs, [we[k]["gopim"] for k in ks], "o-", color=C["slim"], label="paper allocator")
    a_.plot(xs, [we[k]["gopim_aware"] for k in ks], "s-", color=C["gopim"], label="write/energy-aware (ours)")
    a_.axhline(1, color="k", lw=0.6); a_.set_xscale("log"); a_.set_xlabel("write energy per row, relative to default"); a_.set_title(g)
ax[0].set_ylabel("energy saving over Serial"); ax[0].legend(fontsize=6)
fig.tight_layout(); save(fig, K, "fig_write_energy_sensitivity")

print("figures:", len(os.listdir(f"{B}/figures")), len(os.listdir(f"{K}/figures")))
