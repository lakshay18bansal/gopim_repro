"""Summarise results/accuracy.jsonl -> tables (stdout + results/accuracy_summary.json) and Fig-16-style plot."""
import json, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [json.loads(l) for l in open("results/accuracy.jsonl")]
agg = collections.defaultdict(list)
for r in rows:
    agg[(r["graph"], r["mode"], r["theta"])].append(r)
stat = lambda rs, k: (100 * np.mean([r[k] for r in rs]), 100 * np.std([r[k] for r in rs]))
S = {}
THETAS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
RULE = {"Cora": 0.8, "Photo": 0.5}  # paper: avg degree <= 8 -> 0.8, else 0.5
MODES = ["degree", "random", "drift", "driftdeg"]
LAB = {"degree": "degree (GoPIM ISU)", "random": "random (control)", "drift": "drift (ours)", "driftdeg": "drift x degree (ours)"}

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for a_, g in zip(ax, ["Cora", "Photo"]):
    full = agg[(g, "full", 1.0)]
    fm, fs = stat(full, "test")
    fv, _ = stat(full, "val")
    S[g] = dict(full_test=fm, full_test_std=fs, full_val=fv, n_seeds=len(full), modes={})
    a_.axhline(fm, color="k", ls="--", label=f"full update {fm:.1f}")
    for m in MODES:
        pts = []
        for t in THETAS:
            rs = agg.get((g, m, t), [])
            if not rs:
                continue
            tm, ts = stat(rs, "test"); vm, _ = stat(rs, "val"); wf, _ = stat(rs, "write_frac")
            pts.append(dict(theta=t, test=tm, test_std=ts, val=vm, write_frac=wf / 100, n=len(rs)))
        S[g]["modes"][m] = pts
        if pts:
            a_.errorbar([p["theta"] for p in pts], [p["test"] for p in pts], [p["test_std"] for p in pts],
                        marker="o", ms=3, capsize=2, label=LAB[m])
        # adaptive threshold by validation benchmarking: smallest theta with val drop < 1 point
        ok = [p for p in pts if p["val"] >= fv - 1.0]
        if ok:
            S[g]["modes"][m + "_adaptive"] = min(ok, key=lambda p: p["theta"])
        rule = [p for p in pts if abs(p["theta"] - RULE[g]) < 1e-9]
        if rule:
            S[g]["modes"][m + "_rule"] = rule[0]
    a_.set_title(f"{g}: test accuracy vs update threshold"); a_.set_xlabel("theta"); a_.set_ylabel("test acc (%)")
    a_.legend(fontsize=6)
plt.tight_layout(); plt.savefig("results/fig16_accuracy.png", dpi=130); plt.close()
json.dump(S, open("results/accuracy_summary.json", "w"), indent=1)

for g in S:
    print(f"\n=== {g}: full update test {S[g]['full_test']:.2f} +- {S[g]['full_test_std']:.2f} (val {S[g]['full_val']:.2f}, {S[g]['n_seeds']} seeds)")
    print("theta | " + " | ".join(f"{m:>16s}" for m in MODES))
    for t in THETAS:
        cells = []
        for m in MODES:
            p = [p for p in S[g]["modes"][m] if p["theta"] == t]
            cells.append(f"{p[0]['test']:6.2f}+-{p[0]['test_std']:.2f}" if p else "-")
        print(f"{t:5.1f} | " + " | ".join(f"{c:>16s}" for c in cells))
    for m in MODES:
        for kind in ("adaptive", "rule"):
            p = S[g]["modes"].get(f"{m}_{kind}")
            if p:
                print(f"  {m:9s} {kind:8s}: theta={p['theta']:.1f} test={p['test']:.2f}+-{p['test_std']:.2f} "
                      f"delta={p['test'] - S[g]['full_test']:+.2f} write_frac={p['write_frac']:.2f}")
