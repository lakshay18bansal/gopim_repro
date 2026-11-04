"""Small command line front end.

  python cli.py accuracy --graph Cora --mode degree --theta 0.8 --seeds 3
  python cli.py pipeline --graph Photo [--budget 1048576] [--aware]
  python cli.py isu --graph ddi            # per-crossbar degree balance, index vs interleaved mapping
"""
import argparse
import warnings
warnings.filterwarnings("ignore")
import numpy as np

DIMS = {"Cora": [1433, 256, 256, 7], "Photo": [745, 256, 256, 8], "ddi": [256, 256, 256]}


def get_graph(name):
    if name == "ddi":
        from ogb_loader import load_ogb
        return load_ogb("ddi")
    from gcn_sel import load_graph
    return load_graph(name)


def cmd_accuracy(a):
    from gcn_sel import train_run, adaptive_theta_rule
    g = get_graph(a.graph)
    theta = a.theta if a.theta else adaptive_theta_rule(g["avg_deg"])
    res = [train_run(g, a.mode, theta, s, epochs=a.epochs, return_writes=True) for s in range(a.seeds)]
    t = 100 * np.array([r["test"] for r in res])
    print(f"{a.graph} mode={a.mode} theta={theta} seeds={a.seeds}: test {t.mean():.2f} +- {t.std():.2f}, "
          f"rows written {np.mean([r['write_frac'] for r in res]):.2f} of full")


def cmd_pipeline(a):
    from pim_model import HW, workload_from_graph, evaluate
    from gcn_sel import adaptive_theta_rule
    hw = HW(budget=a.budget)
    g = get_graph(a.graph)
    wl = workload_from_graph(a.graph, g, DIMS[a.graph], hw)
    th = adaptive_theta_rule(wl.avg_deg)
    ser = evaluate(wl, hw, "serial")
    print(f"{a.graph}: N={wl.n} avg_deg={wl.avg_deg:.1f} theta={th} budget={a.budget} crossbars")
    print(f"{'scheme':15s}{'speedup':>10s}{'energy saving':>15s}{'crossbars':>12s}")
    for s in ["serial", "pp", "regraphx", "slim", "gopim_vanilla", "gopim"] + (["gopim+aware"] if a.aware else []):
        r = evaluate(wl, hw, s.split("+")[0], theta=th, aware=s.endswith("aware"))
        print(f"{s:15s}{ser['time'] / r['time']:10.1f}{ser['energy'] / r['energy']:15.2f}{r['xbars']:12.0f}")


def cmd_isu(a):
    from pim_model import HW, interleave_ids
    g = get_graph(a.graph)
    deg = g["deg"].numpy()
    n, m = len(deg), 64
    idx = np.bincount(np.arange(n) // m, weights=deg) / np.bincount(np.arange(n) // m)
    xb = interleave_ids(deg, m)
    isu = np.bincount(xb, weights=deg) / np.bincount(xb)
    print(f"{a.graph}: mean degree per crossbar  index mapping [{idx.min():.1f}, {idx.max():.1f}]   "
          f"interleaved [{isu.min():.1f}, {isu.max():.1f}]")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("accuracy"); s.add_argument("--graph", default="Cora"); s.add_argument("--mode", default="degree")
    s.add_argument("--theta", type=float, default=0.0); s.add_argument("--seeds", type=int, default=3); s.add_argument("--epochs", type=int, default=200)
    s.set_defaults(f=cmd_accuracy)
    s = sub.add_parser("pipeline"); s.add_argument("--graph", default="Cora"); s.add_argument("--budget", type=int, default=1 << 20)
    s.add_argument("--aware", action="store_true"); s.set_defaults(f=cmd_pipeline)
    s = sub.add_parser("isu"); s.add_argument("--graph", default="ddi"); s.set_defaults(f=cmd_isu)
    a = p.parse_args()
    a.f(a)
