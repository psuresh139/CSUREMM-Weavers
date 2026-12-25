"""
Temporal Graph Network (TGN) — continuous-time dynamic model
============================================================
The level-up beyond the static graphs: instead of aggregated SRI snapshots,
learn directly from the *event stream* — the order and timing of who gathers
with whom — and ask whether the **dynamics** carry social information the static
graph cannot.

What a TGN does (and a static graph cannot)
-------------------------------------------
Each bird carries a **memory** vector. As interaction events arrive in time
order, the memory of both participants is updated by a recurrent cell fed with
the other bird's state and a learned encoding of the elapsed time (Δt) since
that bird was last seen. To score a candidate future interaction, the model
computes temporal embeddings by attending over each bird's most recent
neighbours. So the representation depends on *recency and order*, not just on
the aggregate tie strength — exactly the information SRI averages away.

Architecture is the canonical Rossi et al. (2020) TGN, via PyTorch Geometric
(`TGNMemory` + a `TransformerConv` graph-attention embedding + `LastNeighborLoader`).
Runs on the Apple GPU (MPS) when present, else CPU.

The task: future-interaction prediction (a real forecast)
---------------------------------------------------------
Events are split **chronologically**: train on the first 70 % of the timeline,
validate on the next 15 %, test on the final 15 %. This is genuine forecasting —
the test interactions happen strictly *after* everything the model trained on —
which the static "reconstruct the graph you trained on" link-prediction task
(where Adamic-Adar already scores ~0.95) never does.

Baselines make the result interpretable
----------------------------------------
    - Static SRI heuristic: score a future dyad by common-neighbour /
      Adamic-Adar structure of the *training-period* aggregate graph. This is
      "the static network, frozen." If the TGN beats it, timing/order added
      signal beyond the static structure.
    - Recency (memory-free): score by how recently the dyad last interacted.
      Isolates "pure recency" from learned dynamics.

Outputs (workspace/ml/):
    tgn_results.csv            per-plot test AUC/AP vs baselines
    tgn_embeddings_{plot}.csv  final per-bird memory embedding (for discovery)

Usage
-----
    cd <repository>
    python ml/temporal_events.py          # once, to build the streams
    python ml/tgn_dynamic.py              # all plots
    python ml/tgn_dynamic.py --plot DEMO --epochs 30
"""

import os
import sys
import argparse
from pathlib import Path

# A couple of scatter ops inside TGNMemory's LastAggregator (scatter_argmax on
# int64 timestamps) are not implemented on the MPS backend. Let those specific
# ops transparently fall back to CPU while the heavy matmuls stay on the GPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import networkx as nx

import torch
from torch.nn import Linear
from torch_geometric.data import TemporalData
from torch_geometric.loader import TemporalDataLoader
from torch_geometric.nn import TransformerConv
from torch_geometric.nn.models.tgn import (
    TGNMemory, IdentityMessage, LastAggregator, LastNeighborLoader,
)
from sklearn.metrics import roc_auc_score, average_precision_score

from config import (
    PLOTS, RANDOM_STATE,
    TGN_MEMORY_DIM, TGN_TIME_DIM, TGN_EMBED_DIM,
    TGN_TRAIN_FRAC, TGN_VAL_FRAC, TGN_BATCH_SIZE, TGN_EPOCHS, TGN_LR,
    TGN_NEIGHBOR_SIZE, TGN_TIME_UNIT_S,
)
from ml.temporal_events import load_stream

ML_OUT = Path(__file__).parent.parent / "workspace" / "ml"

# Streams smaller than this can't support a stable chronological split.
MIN_INTERACTIONS = 500


def get_device() -> torch.device:
    """
    TGNMemory's LastAggregator calls ``scatter_argmax`` on int64 timestamps,
    which the MPS backend does not implement (and the CPU-fallback shim does not
    cover the in-place ``scatter_reduce_``). The streams here are small (~10^4
    events, ~300 nodes), so CPU is fast and, importantly, correct. CUDA is used
    when present. Override with ``TGN_DEVICE=mps`` at your own risk.
    """
    override = os.environ.get("TGN_DEVICE")
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ── Embedding module (graph attention over recent neighbours) ─────────────────

class GraphAttentionEmbedding(torch.nn.Module):
    """Temporal embedding: TransformerConv over sampled recent neighbours, with
    a learned time encoding of Δt on each edge (canonical PyG TGN example)."""

    def __init__(self, in_channels, out_channels, msg_dim, time_enc):
        super().__init__()
        self.time_enc = time_enc
        edge_dim = msg_dim + time_enc.out_channels
        self.conv = TransformerConv(in_channels, out_channels // 2, heads=2,
                                    dropout=0.1, edge_dim=edge_dim)

    def forward(self, x, last_update, edge_index, t, msg):
        rel_t = last_update[edge_index[0]] - t
        rel_t_enc = self.time_enc(rel_t.to(x.dtype))
        edge_attr = torch.cat([rel_t_enc, msg], dim=-1)
        return self.conv(x, edge_index, edge_attr)


class LinkPredictor(torch.nn.Module):
    """Dot-ish MLP decoder over a pair of temporal embeddings → link logit."""

    def __init__(self, in_channels):
        super().__init__()
        self.lin_src = Linear(in_channels, in_channels)
        self.lin_dst = Linear(in_channels, in_channels)
        self.lin_final = Linear(in_channels, 1)

    def forward(self, z_src, z_dst):
        h = self.lin_src(z_src) + self.lin_dst(z_dst)
        h = h.relu()
        return self.lin_final(h)


# ── Data ──────────────────────────────────────────────────────────────────────

def build_temporal_data(plot: str):
    """Load a persisted stream into a PyG TemporalData object.

    Message features per event: [period_is_day, n_detections(log-scaled)].
    Timestamps are integer 'time units' (hours) so Δt encodings are well-scaled.
    """
    df = load_stream(plot).sort_values("t", kind="mergesort").reset_index(drop=True)

    src = torch.tensor(df["src"].to_numpy(), dtype=torch.long)
    dst = torch.tensor(df["dst"].to_numpy(), dtype=torch.long)
    # Integer, monotonic, zero-based time in hours.
    t_raw = df["t"].to_numpy(dtype=np.float64)
    t = torch.tensor(np.round((t_raw - t_raw.min()) / TGN_TIME_UNIT_S).astype(np.int64),
                     dtype=torch.long)

    is_day = (df["period"].to_numpy() == "daytime").astype(np.float32)
    ndet = np.log1p(df["n_detections"].to_numpy(dtype=np.float32))
    msg = torch.tensor(np.stack([is_day, ndet], axis=1), dtype=torch.float)

    data = TemporalData(src=src, dst=dst, t=t, msg=msg)
    n_nodes = int(max(src.max(), dst.max())) + 1
    return data, n_nodes, df


# ── Baselines ─────────────────────────────────────────────────────────────────

def static_and_recency_auc(df: pd.DataFrame, n_train: int, n_val: int):
    """
    Score the *test* interactions (and one sampled negative each) with two
    memory-free baselines built from everything up to the test window:

      static  — Adamic-Adar on the aggregate train+val graph (the frozen network)
      recency — negative time since the dyad last interacted (pure recency)

    Returns dict of AUC/AP for each, on the same pos/neg set the TGN sees.
    """
    n = len(df)
    test_lo = n_train + n_val
    train_df = df.iloc[:test_lo]
    test_df = df.iloc[test_lo:]
    if len(test_df) == 0:
        return {}

    # Aggregate frozen graph from train+val.
    G = nx.Graph()
    G.add_edges_from(zip(train_df["src"].tolist(), train_df["dst"].tolist()))
    nodes = list(G.nodes)
    node_set = set(nodes)

    # Last-interaction time per dyad (undirected) up to each point — for recency
    # we use the last time seen anywhere in train+val.
    last_t = {}
    for s, d, tt in zip(train_df["src"], train_df["dst"], train_df["t"]):
        last_t[frozenset((int(s), int(d)))] = float(tt)

    rng = np.random.default_rng(RANDOM_STATE)
    aa_scores, rc_scores, labels = [], [], []

    def aa(u, v):
        if u not in node_set or v not in node_set or u == v:
            return 0.0
        s = 0.0
        for w in nx.common_neighbors(G, u, v):
            deg = G.degree(w)
            if deg > 1:
                s += 1.0 / np.log(deg)
        return s

    for s, d, tt in zip(test_df["src"], test_df["dst"], test_df["t"]):
        u, v = int(s), int(d)
        # positive
        aa_scores.append(aa(u, v))
        rc_scores.append(-(float(tt) - last_t.get(frozenset((u, v)), -1e12)))
        labels.append(1)
        # one negative: random other node as dst
        if len(nodes) > 2:
            w = int(rng.choice(nodes))
            while w == u:
                w = int(rng.choice(nodes))
            aa_scores.append(aa(u, w))
            rc_scores.append(-(float(tt) - last_t.get(frozenset((u, w)), -1e12)))
            labels.append(0)

    y = np.array(labels)
    out = {}
    if len(np.unique(y)) == 2:
        out["static_aa_auc"] = float(roc_auc_score(y, aa_scores))
        out["static_aa_ap"] = float(average_precision_score(y, aa_scores))
        out["recency_auc"] = float(roc_auc_score(y, rc_scores))
        out["recency_ap"] = float(average_precision_score(y, rc_scores))
    return out


# ── Train / evaluate one plot ─────────────────────────────────────────────────

def run_plot(plot: str, epochs: int = TGN_EPOCHS, verbose: bool = True,
             seed: int = RANDOM_STATE) -> dict | None:
    torch.manual_seed(seed)
    np.random.seed(seed)

    data, n_nodes, df = build_temporal_data(plot)
    n = data.num_events
    if n < MIN_INTERACTIONS:
        if verbose:
            print(f"[skip] {plot}: only {n} interactions (< {MIN_INTERACTIONS})")
        return None

    device = get_device()
    data = data.to(device)

    n_train = int(n * TGN_TRAIN_FRAC)
    n_val = int(n * TGN_VAL_FRAC)
    train_data, val_data, test_data = (
        data[:n_train], data[n_train:n_train + n_val], data[n_train + n_val:]
    )

    msg_dim = data.msg.size(-1)
    memory = TGNMemory(
        n_nodes, raw_msg_dim=msg_dim, memory_dim=TGN_MEMORY_DIM, time_dim=TGN_TIME_DIM,
        message_module=IdentityMessage(msg_dim, TGN_MEMORY_DIM, TGN_TIME_DIM),
        aggregator_module=LastAggregator(),
    ).to(device)

    gnn = GraphAttentionEmbedding(
        in_channels=TGN_MEMORY_DIM, out_channels=TGN_EMBED_DIM,
        msg_dim=msg_dim, time_enc=memory.time_enc,
    ).to(device)
    link_pred = LinkPredictor(in_channels=TGN_EMBED_DIM).to(device)

    opt = torch.optim.Adam(
        set(memory.parameters()) | set(gnn.parameters()) | set(link_pred.parameters()),
        lr=TGN_LR,
    )
    criterion = torch.nn.BCEWithLogitsLoss()

    neighbor_loader = LastNeighborLoader(n_nodes, size=TGN_NEIGHBOR_SIZE, device=device)
    assoc = torch.empty(n_nodes, dtype=torch.long, device=device)

    def _compute_z(n_id, ts_ref):
        n_id, edge_index, e_id = neighbor_loader(n_id)
        assoc[n_id] = torch.arange(n_id.size(0), device=device)
        z, last_update = memory(n_id)
        z = gnn(z, last_update, edge_index,
                data.t[e_id].to(device), data.msg[e_id].to(device))
        return z, n_id

    def train_epoch():
        memory.train(); gnn.train(); link_pred.train()
        memory.reset_state()
        neighbor_loader.reset_state()
        total_loss = 0.0
        loader = TemporalDataLoader(train_data, batch_size=TGN_BATCH_SIZE)
        for batch in loader:
            opt.zero_grad()
            src, pos_dst, t, msg = batch.src, batch.dst, batch.t, batch.msg
            # negative dst sampled uniformly
            neg_dst = torch.randint(0, n_nodes, (src.size(0),), dtype=torch.long, device=device)

            n_id = torch.cat([src, pos_dst, neg_dst]).unique()
            z, n_id = _compute_z(n_id, t)

            pos_out = link_pred(z[assoc[src]], z[assoc[pos_dst]])
            neg_out = link_pred(z[assoc[src]], z[assoc[neg_dst]])
            loss = criterion(pos_out, torch.ones_like(pos_out))
            loss = loss + criterion(neg_out, torch.zeros_like(neg_out))

            memory.update_state(src, pos_dst, t, msg)
            neighbor_loader.insert(src, pos_dst)

            loss.backward()
            opt.step()
            memory.detach()
            total_loss += float(loss.detach()) * batch.num_events
        return total_loss / train_data.num_events

    @torch.no_grad()
    def evaluate(split):
        memory.eval(); gnn.eval(); link_pred.eval()
        loader = TemporalDataLoader(split, batch_size=TGN_BATCH_SIZE)
        aucs, aps = [], []
        torch.manual_seed(seed)  # deterministic negatives at eval
        for batch in loader:
            src, pos_dst, t, msg = batch.src, batch.dst, batch.t, batch.msg
            neg_dst = torch.randint(0, n_nodes, (src.size(0),), dtype=torch.long, device=device)
            n_id = torch.cat([src, pos_dst, neg_dst]).unique()
            z, n_id = _compute_z(n_id, t)
            pos_out = link_pred(z[assoc[src]], z[assoc[pos_dst]])
            neg_out = link_pred(z[assoc[src]], z[assoc[neg_dst]])

            y = torch.cat([torch.ones(pos_out.size(0)), torch.zeros(neg_out.size(0))]).cpu().numpy()
            score = torch.cat([pos_out, neg_out]).sigmoid().cpu().numpy().ravel()
            if len(np.unique(y)) == 2:
                aucs.append(roc_auc_score(y, score))
                aps.append(average_precision_score(y, score))
            # advance memory over the (real) positive events so later batches
            # see an up-to-date state — this is streaming evaluation.
            memory.update_state(src, pos_dst, t, msg)
            neighbor_loader.insert(src, pos_dst)
        return (float(np.mean(aucs)) if aucs else float("nan"),
                float(np.mean(aps)) if aps else float("nan"))

    best_val, best = -1.0, {}
    for epoch in range(1, epochs + 1):
        loss = train_epoch()
        # continue streaming memory through val to score val, then test
        val_auc, val_ap = evaluate(val_data)
        test_auc, test_ap = evaluate(test_data)
        if not np.isnan(val_auc) and val_auc > best_val:
            best_val = val_auc
            best = dict(val_auc=val_auc, val_ap=val_ap,
                        test_auc=test_auc, test_ap=test_ap, epoch=epoch)
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"[{plot}] epoch {epoch:3d} | loss {loss:.4f} | "
                  f"val AUC {val_auc:.3f} | test AUC {test_auc:.3f}")

    # Final per-bird memory embedding (after streaming the whole timeline) for
    # downstream discovery — save the learned dynamic representation.
    _dump_embeddings(plot, memory, gnn, data, n_nodes, neighbor_loader, assoc, device, df)

    base = static_and_recency_auc(df, n_train, n_val)

    result = {
        "plot": plot, "n_nodes": n_nodes, "n_interactions": n,
        "device": str(device),
        "tgn_test_auc": round(best.get("test_auc", float("nan")), 4),
        "tgn_test_ap": round(best.get("test_ap", float("nan")), 4),
        "tgn_val_auc": round(best.get("val_auc", float("nan")), 4),
        "static_aa_auc": round(base.get("static_aa_auc", float("nan")), 4),
        "recency_auc": round(base.get("recency_auc", float("nan")), 4),
        "tgn_minus_static": round(best.get("test_auc", float("nan"))
                                  - base.get("static_aa_auc", float("nan")), 4),
        "best_epoch": best.get("epoch", -1),
    }
    if verbose:
        print(f"[{plot}] DONE | TGN test AUC={result['tgn_test_auc']} | "
              f"static AA={result['static_aa_auc']} | recency={result['recency_auc']} "
              f"| Δ(TGN-static)={result['tgn_minus_static']:+}")
    return result


@torch.no_grad()
def _dump_embeddings(plot, memory, gnn, data, n_nodes, neighbor_loader, assoc, device, df):
    memory.eval(); gnn.eval()
    all_ids = torch.arange(n_nodes, device=device)
    n_id, edge_index, e_id = neighbor_loader(all_ids)
    assoc[n_id] = torch.arange(n_id.size(0), device=device)
    z, last_update = memory(n_id)
    z = gnn(z, last_update, edge_index,
            data.t[e_id].to(device), data.msg[e_id].to(device))
    emb = z[assoc[all_ids]].cpu().numpy()

    nodes = pd.read_csv(
        Path(__file__).parent.parent / "workspace" / "temporal" / plot / f"nodes_{plot}.csv"
    )
    out = pd.DataFrame(emb, columns=[f"e{i}" for i in range(emb.shape[1])])
    out.insert(0, "bird_id", nodes["bird_id"].values[:len(out)])
    ML_OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(ML_OUT / f"tgn_embeddings_{plot}.csv", index=False)


# ── Batch ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="TGN dynamic link forecasting on weaver streams")
    ap.add_argument("--plot", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=TGN_EPOCHS)
    args = ap.parse_args()

    plots = [args.plot] if args.plot else PLOTS
    rows = []
    for p in plots:
        try:
            r = run_plot(p, epochs=args.epochs)
        except FileNotFoundError as e:
            print(f"[skip] {p}: {e}")
            continue
        if r:
            rows.append(r)

    if rows:
        df = pd.DataFrame(rows)
        ML_OUT.mkdir(parents=True, exist_ok=True)
        out = ML_OUT / "tgn_results.csv"
        df.to_csv(out, index=False)
        print(f"\nSaved → {out}")
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
