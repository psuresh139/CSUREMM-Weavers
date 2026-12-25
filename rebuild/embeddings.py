"""Weighted random-walk embeddings from an in-memory edge table."""
import numpy as np
import pandas as pd
import networkx as nx
from node2vec import Node2Vec

N2V_DIMENSIONS, N2V_WALK_LENGTH, N2V_NUM_WALKS = 64, 20, 30
N2V_WINDOW, N2V_P, N2V_Q, N2V_WORKERS = 10, 1., 1., 1

def load_graph(edges: pd.DataFrame, weight_col: str = "association") -> nx.Graph:
    """Build a weighted NetworkX graph from an edge-list DataFrame.
    Zero-weight edges are dropped — they crash node2vec's walk normalisation
    and represent dyads with no detected association (SRI numerator = 0).
    """
    edges = edges[edges[weight_col] > 0].copy()
    G = nx.Graph()
    for _, row in edges.iterrows():
        G.add_edge(str(row["id1"]), str(row["id2"]), weight=float(row[weight_col]))
    return G


# ── Embedding ─────────────────────────────────────────────────────────────────

def embed_graph(
    edges: pd.DataFrame,
    weight_col: str = "association",
    dimensions: int = N2V_DIMENSIONS,
    walk_length: int = N2V_WALK_LENGTH,
    num_walks: int = N2V_NUM_WALKS,
    window: int = N2V_WINDOW,
    p: float = N2V_P,
    q: float = N2V_Q,
    workers: int = N2V_WORKERS,
    seed: int = 42,
):
    """
    Train node2vec on a bird association graph.

    Args:
        edges:      DataFrame with id1, id2, weight_col
        dimensions: embedding dimension (default 128)
        walk_length: length of each random walk
        num_walks:  number of walks per node
        window:     Word2Vec context window
        p:          return parameter (1 = no bias)
        q:          in-out parameter (1 = random walk)
        workers:    parallel workers (set to 1 if gensim complains)
        seed:       reproducibility

    Returns:
        Trained Node2Vec model (access embeddings via model.wv)
    """
    G = load_graph(edges, weight_col)

    n2v = Node2Vec(
        G,
        dimensions=dimensions,
        walk_length=walk_length,
        num_walks=num_walks,
        p=p,
        q=q,
        workers=workers,
        seed=seed,
        quiet=True,
    )
    model = n2v.fit(window=window, min_count=1, batch_words=4)
    return model


def get_embeddings(model, nodes: list) -> pd.DataFrame:
    """
    Extract embedding vectors for a list of nodes.

    Returns a DataFrame with columns [bird_id, dim_0, dim_1, ..., dim_{d-1}].
    Nodes not present in the model vocabulary are filled with zeros.
    """
    dim = model.wv.vector_size
    rows = []
    for node in nodes:
        key = str(node)
        vec = model.wv[key] if key in model.wv else np.zeros(dim)
        rows.append([node] + vec.tolist())

    cols = ["bird_id"] + [f"dim_{i}" for i in range(dim)]
    return pd.DataFrame(rows, columns=cols)
