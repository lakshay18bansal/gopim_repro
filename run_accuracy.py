"""Parallel accuracy sweep: modes x theta x seeds on Cora / Photo -> results/accuracy.jsonl"""
import json, os, sys, itertools, warnings
warnings.filterwarnings("ignore")
import multiprocessing as mp

THETAS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MODES = ["degree", "random", "drift", "driftdeg"]
SEEDS = list(range(6))
GRAPHS = {}


def work(job):
    import torch
    torch.set_num_threads(1)
    from gcn_sel import load_graph, train_run
    name, mode, theta, seed = job
    if name not in GRAPHS:
        GRAPHS[name] = load_graph(name, seed=0)
    r = train_run(GRAPHS[name], mode, theta, seed, return_writes=True)
    return dict(graph=name, mode=mode, theta=theta, seed=seed, **r)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    out = "results/accuracy.jsonl"
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l)
            done.add((r["graph"], r["mode"], r["theta"], r["seed"]))
    jobs = []
    for name in ["Cora", "Photo"]:
        for s in SEEDS:
            jobs.append((name, "full", 1.0, s))
        for m, t, s in itertools.product(MODES, THETAS, SEEDS):
            jobs.append((name, m, t, s))
    jobs = [j for j in jobs if j not in done]
    print(len(jobs), "jobs", flush=True)
    with mp.Pool(15) as p, open(out, "a") as f:
        for i, r in enumerate(p.imap_unordered(work, jobs)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 20 == 0:
                print(i, r, flush=True)
