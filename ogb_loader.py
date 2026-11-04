"""Loader for OGB graphs (ogbl-ddi, ogbl-collab, ogbl-ppa, ogbn-arxiv, ...).

Returns the same dict layout as gcn_sel.load_graph so that pim_model.workload_from_graph can use
the *real* edge list.  OGB link-prediction graphs have no (or no useful) node features, so this
loader is meant for the hardware/pipeline model and for degree statistics, not for the
node-classification accuracy experiments.

    g = load_ogb("ddi")               # downloads to data/ on first use
    wl = workload_from_graph("ddi", g, [256, 256, 256], hw)
"""
import numpy as np
import torch

OGB_NAMES = {"ddi": "ogbl-ddi", "collab": "ogbl-collab", "ppa": "ogbl-ppa",
             "arxiv": "ogbn-arxiv", "proteins": "ogbn-proteins", "products": "ogbn-products"}


def edge_index_to_graph(edge_index, n):
    """Symmetrise, drop self loops and duplicates, compute degrees (no feature matrix)."""
    ei = torch.as_tensor(edge_index, dtype=torch.long)
    ei = torch.cat([ei, ei.flip(0)], 1)
    ei = ei[:, ei[0] != ei[1]]
    key = torch.unique(ei[0] * n + ei[1])
    ei = torch.stack([key // n, key % n])
    deg = torch.bincount(ei[0], minlength=n).float()
    return dict(n=n, edge_index=ei, deg=deg, avg_deg=deg.mean().item())


def load_ogb(name, root="data"):
    from ogb.linkproppred import PygLinkPropPredDataset
    from ogb.nodeproppred import PygNodePropPredDataset
    full = OGB_NAMES[name]
    cls = PygLinkPropPredDataset if full.startswith("ogbl") else PygNodePropPredDataset
    # torch>=2.6 defaults to weights_only=True which breaks OGB's cached PyG objects
    orig = torch.load
    torch.load = lambda *a, **k: orig(*a, **{**k, "weights_only": False})
    try:
        d = cls(full, root=root)[0]
    finally:
        torch.load = orig
    return edge_index_to_graph(d.edge_index, d.num_nodes)
