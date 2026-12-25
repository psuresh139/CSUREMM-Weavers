"""Exact budget calendar and spatial optimization."""

import numpy as np, pandas as pd
from itertools import combinations


def train(b, y):
    h = b[b.year < y]
    g = (
        h.groupby(["slot", "scale"])[["cost", "info"]]
        .sum()
        .reindex(
            pd.MultiIndex.from_product(
                [sorted(h.slot.unique()), range(3)], names=["slot", "scale"]
            )
        )
        .fillna(0)
    )
    a = g.groupby(level=0).transform("sum")
    assert (a.cost > 0).all()
    g["mean"] = a["info"] / a.cost
    g["priority"] = (g["info"] + 240 * g["mean"]) / (g.cost + 240)
    return g


def attainable(cost, pct):
    reach = 1
    for k in cost:
        reach |= reach << int(k)
    return (reach & ((1 << ((int(sum(cost)) * pct) // 100 + 1)) - 1)).bit_length() - 1


def select(cost, order, budget):
    # lexicographically maximize preferred packet inclusion subject to exact price
    cost, order = np.asarray(cost), np.asarray(order)
    n = len(order)
    if (
        n != len(cost)
        or sorted(order) != list(range(n))
        or np.any(cost <= 0)
        or not np.issubdtype(cost.dtype, np.integer)
    ):
        raise ValueError("Expected positive integer costs and a permutation")
    c = cost[order].tolist()
    bits = [1] * (n + 1)
    for k in range(n - 1, -1, -1):
        b = bits[k + 1]
        bits[k] = b | (b << c[k])
    masks = np.zeros((len(budget), n), bool)
    for row, start in enumerate(budget):
        r = int(start)
        for k, w in enumerate(c):
            if not r:
                break
            if r >= w and bits[k + 1] >> (r - w) & 1:
                masks[row, order[k]] = True
                r -= w
        if r:
            raise ValueError("Unattainable budget")
    return masks


def priorities(x, rng):
    day = pd.factorize(x.day)[0]
    t = x.slot.to_numpy()
    p = x.priority.to_numpy()
    r = rng.random(len(x))

    def order(z):
        return np.lexsort((r, z))

    def rotate(z):
        # Use one packet per monitored date per round, then use the same base preference.
        temp = np.lexsort((r, z, day))
        seq = np.arange(len(x))
        rank = np.empty(len(x), int)
        rank[temp] = seq - np.maximum.accumulate(
            np.where(np.r_[True, np.diff(day[temp]) != 0], seq, 0)
        )
        return np.lexsort((r, z, rank))

    return [
        np.argsort(r),
        order(rng.random(day.max() + 1)[day]),
        rotate(r),
        order(t),
        order(-t),
        order(-p),
        rotate(-p),
    ]


methods = ["random", "packed", "spread", "morning", "evening", "history", "rotation"]
fractions = [10, 25, 50, 75]


def plan(b, year, seed_count):
    hist = train(b, year)
    x = (
        b[b.year == year][["packet", "cost", "group", "day", "slot", "scale", "block"]]
        .copy()
        .reset_index(drop=True)
    )
    x = x.join(hist.priority, on=["slot", "scale"])
    assert x.priority.notna().all()
    keep = np.empty((len(methods), seed_count, len(fractions), len(x)), dtype=bool)
    for k, (col, g) in enumerate(x.groupby("group")):
        cost = g.cost.to_numpy()
        bud = [attainable(cost, p) for p in fractions]
        for seed in range(seed_count):
            rng = np.random.default_rng([year, k, seed, 192760])
            for i, order in enumerate(priorities(g, rng)):
                picked = select(cost, order, bud)
                keep[i, seed][:, g.index] = picked
        assert (keep[:, :, :, g.index] @ cost == bud).all()
    index = pd.MultiIndex.from_product(
        [methods, range(seed_count), fractions], names=["method", "seed", "fraction"]
    ).to_frame(index=False)
    return (
        x,
        pd.concat(
            [index, pd.DataFrame([["full", 0, 100]], columns=index.columns)], ignore_index=True
        ),
        np.vstack([keep.reshape(-1, len(x)), np.ones((1, len(x)), bool)]),
    )


def solve(n, seam, value, penalty, budgets):
    # Ordered windows. State z=1 means the latest block was used.
    n, seam, value = np.asarray(n), np.asarray(seam), np.asarray(value)
    if (
        seam[0] != 0
        or len(n) != len(seam)
        or len(n) != len(value)
        or min(n) <= 0
        or min(budgets) < 0
    ):
        raise ValueError("Invalid chain inputs")
    B = max(budgets)
    f = np.full((2, B + 1), -np.inf)
    f[0, 0] = 0
    ptr = np.zeros((len(n), 2, B + 1), bool)
    for i, (m, k, w) in enumerate(zip(n, seam, value)):
        ptr[i, 0] = f[1] > f[0]
        if m > B:
            f = np.stack([np.maximum(f[0], f[1]), np.full(B + 1, -np.inf)])
            continue
        ptr[i, 1, m:] = f[1, : B + 1 - m] + penalty * k > f[0, : B + 1 - m]
        a = np.maximum(f[1], f[0])
        b = np.full(B + 1, -np.inf)
        b[m:] = np.maximum(f[1, : B + 1 - m] + penalty * k, f[0, : B + 1 - m]) + w - penalty * m
        f = np.stack((a, b))
    chosen = np.zeros((len(budgets), len(n)), bool)
    for j, target in enumerate(budgets):
        if not np.isfinite(f[:, target]).any():
            raise ValueError("Unattainable budget")
        state = int(f[1, target] > f[0, target])
        price = target
        for i in range(len(n))[::-1]:
            chosen[j, i] = state
            prev = int(ptr[i, state, price])
            price -= n[i] * state
            state = prev
        assert price == 0
        u = chosen[j]
        objective = u @ value - penalty * (target - (u & np.roll(u, 1)) @ seam)
        assert np.isclose(objective, f[:, target].max())
    return chosen


def candidates(sites, distance, k, pilot, oracle, blocks):
    # No later detections used except the two explicit clairvoyant baselines.
    if not 1 <= k <= len(sites):
        raise ValueError("Invalid device count")
    n = len(sites)
    C = np.array(list(combinations(range(n), k)), dtype=np.int16)
    D = distance.loc[list(sites), list(sites)].to_numpy()
    assert np.allclose(D, D.T) and np.allclose(D.diagonal(), 0)
    close = np.full(len(C), np.inf)
    spread = np.zeros(len(C))
    for i, j in combinations(range(k), 2):
        vec = D[C[:, i], C[:, j]]
        np.minimum(close, vec, out=close)
        spread += vec
    center = -D.mean(0)[C].sum(1)
    scores = {"central": center, "spread": spread}
    for tag, (x, p, idx) in zip(["", "oracle_"], [pilot, oracle]):
        allscore = np.zeros(len(C))
        tgt = np.zeros(len(C))
        q = x * (1 if tag else blocks)
        for start in range(0, len(C), 4096):
            sl = slice(start, start + 4096)
            r = C[sl]
            M = np.zeros((len(r), n))
            M[np.arange(len(r))[:, None], r] = 1
            tmp = np.log1p(M @ q)
            allscore[sl] = tmp.sum(1)
            tgt[sl] = tmp[:, idx].sum(1)
        scores[tag + "all"] = allscore
        scores[tag + "target"] = tgt
        if not tag:
            scores["traffic"] = p[C].sum(1)
    return C, close, scores


def choose_sites(C, close, scores, threshold):
    ids = np.flatnonzero(close >= threshold)
    if not len(ids):
        return {}

    def arg(name, x):
        ix = ids[np.round(x[ids], 10) == np.round(x[ids], 10).max()]
        if name.endswith("target"):
            sec = scores[name.replace("target", "all")]
            ix = ix[np.round(sec[ix], 10) == np.round(sec[ix], 10).max()]
        if len(ix) > 1:
            ix = ix[np.argmax(scores["spread"][ix]) :][:1]
        return int(ix[0])

    return {k: arg(k, x) for k, x in scores.items()}
