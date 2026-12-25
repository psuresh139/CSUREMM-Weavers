"""Compare edge, neighbor, triangle and shuffled triangle models on generated graphs."""

from collections import defaultdict
import numpy as np
import torch as t
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

steps = [15, 40, 90, 180]
variants = ["dyad", "neighbor", "triangle", "placebo"]


def graph(d, reorder=None):
    e = {}
    neighbors = defaultdict(set)
    for i, (period, u, v) in enumerate(
        d[["period", "u", "v"]].itertuples(index=False, name=None)
    ):
        a, b = (period, min(u, v)), (period, max(u, v))
        assert (a, b) not in e and a != b
        e[a, b] = e[b, a] = i
        neighbors[a].add(b)
        neighbors[b].add(a)
    nodes = {k: i for i, k in enumerate(sorted(neighbors))}
    U = []
    V = []
    tri = []
    for (a, b), i in e.items():
        if a > b:
            continue
        U.append(nodes[a])
        V.append(nodes[b])
        for c in sorted(neighbors[a] & neighbors[b]):
            tri.append([i, e[a, c], e[b, c]])
    T = np.array(tri, int).reshape(-1, 3)
    if reorder is not None:
        rng = np.random.default_rng(reorder)
        idx = np.arange(len(d))
        for group in d.groupby(["period", "group"]).indices.values():
            idx[group] = rng.permutation(group)
        T = idx[T]
    assert (np.ptp(d.period.to_numpy()[T], axis=1) == 0).all()
    deg = np.maximum(1, np.bincount(U + V) - 1)
    count = np.maximum(1, np.bincount(T[:, 0], minlength=len(d)))
    return tuple(t.as_tensor(k, dtype=t.long) for k in [U, V, *T.T]) + tuple(
        t.as_tensor(k[:, None], dtype=t.float32) for k in [deg, count]
    )


class Net(nn.Module):
    def __init__(self, kind, width):
        super().__init__()
        self.kind = kind
        self.enc = nn.Sequential(
            nn.Linear(width, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU()
        )
        self.head = nn.Sequential(
            nn.Linear(48, 24), nn.SiLU(), nn.Dropout(0.15), nn.Linear(24, 1)
        )
        nn.init.constant_(self.head[-1].bias, -2.5)

    def forward(self, x, G):
        a = self.enc(x)
        u, v, k, i, j, deg, count = G
        if self.kind == "neighbor":
            pool = (
                a.new_zeros((len(deg), a.size(-1)))
                .index_add_(0, u, a)
                .index_add_(0, v, a)
            )
            b = (pool[u] - a) / deg[u]
            c = (pool[v] - a) / deg[v]
            h = t.cat([a, b + c, (b - c).abs()], 1)
        elif self.kind in ["triangle", "placebo"]:
            b = a[i]
            c = a[j]
            m = t.cat([b + c, (b - c).abs()], 1)
            Z = a.new_zeros((len(a), m.size(1))).index_add_(0, k, m) / count
            h = t.cat([a, Z], 1)
        else:
            h = t.cat([a, a.square(), a.abs()], 1)
        return self.head(h).flatten()


def prepare(tr, te, X):
    sc = StandardScaler().fit(tr[X])
    train = sc.transform(tr[X])
    test = sc.transform(te[X])
    base = LogisticRegression(C=1.0, max_iter=500, tol=1e-8).fit(train, tr.later)
    return (
        t.Tensor(train.clip(-5, 5)),
        t.Tensor(test.clip(-5, 5)),
        t.Tensor(tr.later.to_numpy(copy=True)),
        base.predict_proba(test)[:, 1],
        graph(tr),
        graph(te),
    )


def run(data, tr, te, kind, seed):
    if kind not in variants:
        raise ValueError(kind)
    train, test, y, base, g, h = data
    t.manual_seed(seed)
    if kind == "placebo":
        g = graph(tr, seed + 800000)
        h = graph(te, seed + 900000)
    net = Net(kind, train.shape[1])
    opt = t.optim.Adam(net.parameters(), lr=0.006, weight_decay=0.0003)
    loss = nn.BCEWithLogitsLoss()
    preds = []
    for epoch in range(1, 1 + max(steps)):
        net.train()
        opt.zero_grad(set_to_none=True)
        l = loss(net(train, g), y)
        l.backward()
        opt.step()
        if epoch in steps:
            net.eval()
            with t.no_grad():
                preds.append(net(test, h).sigmoid().numpy())
    return np.stack(preds)


def example():
    """Synthetic temporal split with a latent partition and noisy visit counts."""
    import pandas as pd
    from itertools import combinations
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(52)
    records = []
    for period in range(10):
        labels = rng.integers(0, 3, 16)
        for u, v in combinations(range(len(labels)), 2):
            same = labels[u] == labels[v]
            records.append(
                (
                    period,
                    0,
                    u,
                    v,
                    rng.poisson(1 + same),
                    rng.random() < (0.12 + 0.5 * same),
                )
            )
    edges = pd.DataFrame(records, columns="period group u v visits later".split())
    tr, te = edges[edges.period < 7], edges[edges.period >= 7]
    data = prepare(tr, te, ["visits"])
    print("Average precision on three later synthetic graphs")
    print("logistic", round(average_precision_score(te.later, data[3]), 3))
    for kind in variants:
        score = run(data, tr, te, kind, 42)[-1]
        print(kind, round(average_precision_score(te.later, score), 3))


if __name__ == "__main__":
    t.set_num_threads(1)
    example()
