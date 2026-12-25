"""GraphSAGE and a common-neighbor baseline for in-memory graphs."""
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
import networkx as nx
import numpy as np
from sklearn.metrics import roc_auc_score

class GNNLinkPredictor(nn.Module):
    """
    GraphSAGE encoder (learnable node embedding ⊕ sex) + dot-product decoder.
    """

    def __init__(self, num_nodes: int, sex_dim: int = 3,
                 emb_dim: int = 32, hidden: int = 64, out: int = 32):
        super().__init__()
        self.node_emb = nn.Embedding(num_nodes, emb_dim)
        self.sex_proj = nn.Linear(sex_dim, emb_dim)
        self.conv1 = SAGEConv(emb_dim, hidden)
        self.conv2 = SAGEConv(hidden, out)
        nn.init.xavier_uniform_(self.node_emb.weight)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor,
               node_idx: torch.Tensor) -> torch.Tensor:
        h = self.node_emb(node_idx) + self.sex_proj(x)
        h = F.relu(self.conv1(h, edge_index))
        h = self.conv2(h, edge_index)
        return h

    @staticmethod
    def decode(z: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_label_index
        return (z[src] * z[dst]).sum(dim=-1)


# ── Baseline ─────────────────────────────────────────────────────────────────────

def adamic_adar_auc(train_edge_index: torch.Tensor, num_nodes: int,
                    test_edge_label_index: torch.Tensor,
                    test_labels: torch.Tensor) -> float:
    """
    Adamic-Adar heuristic on the training graph, scored on the same held-out
    positive/negative dyads the GNN is tested on. Sets the 'no learning' bar.
    """
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    ei = train_edge_index.cpu().numpy()
    G.add_edges_from(zip(ei[0].tolist(), ei[1].tolist()))

    pairs = list(zip(*test_edge_label_index.cpu().numpy().tolist()))
    scores = np.zeros(len(pairs))
    for k, (u, v) in enumerate(pairs):
        if u == v:
            continue
        s = 0.0
        for w in nx.common_neighbors(G, u, v):
            deg = G.degree(w)
            if deg > 1:
                s += 1.0 / np.log(deg)
        scores[k] = s

    y = test_labels.cpu().numpy()
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores))
