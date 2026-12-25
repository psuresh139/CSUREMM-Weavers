"""Availability sensitivities and external activity controls."""

from itertools import product
from scipy.optimize import linprog, minimize
from scipy.special import logit, expit
import pandas as pd, numpy as np


def distances(b, minute, p):
    minute = np.asarray(minute, dtype="int64")
    p = p.copy()
    p["minute"] = p.minute.astype("int64")
    cols = ["reader", "date"]
    assert p.minute.notna().all()
    s = p[cols + ["minute"]].drop_duplicates().sort_values("minute")
    o = b[cols].copy().reset_index(drop=True)
    o["m"] = np.asarray(minute, dtype="int64")

    def get(side):
        a = (
            pd.merge_asof(
                o.sort_values("m").reset_index(),
                s,
                left_on="m",
                right_on="minute",
                by=cols,
                direction=side,
                allow_exact_matches=side == "forward",
            )
            .set_index("index")
            .sort_index()
        )
        return a.minute.to_numpy()

    return np.nan_to_num(minute - get("backward"), nan=np.inf), np.nan_to_num(
        get("forward") - minute, nan=np.inf
    )


def gate(age, pi, tau):
    return pi + (1 - pi) * np.exp(-age / tau)


def bridge(l, r, pi, tau):
    return gate(l, pi, tau) * gate(r, pi, tau) / gate(l + r, pi, tau)


# E denotes true activity and U reader availability, each at episode level.
E, U = np.array(list(product([0.0, 1.0], repeat=2))).T


def silence_bounds(p, ul, uh, dl, dh):
    if not (0 <= ul <= uh <= 1 and 0 < dl <= dh <= 1 and 0 <= p <= uh * dh):
        raise ValueError("Infeasible probabilities")
    # A read is possible only in cell E=U=1. Uncertain detection there.
    T = E * U
    A = np.stack([U, -U, dl * T, -dh * T])
    b = [uh, -ul, p, -p]
    out = []
    for sign in [1.0, -1.0]:
        est = linprog(sign * (1 - E), A, b, [np.ones(4)], [1.0], method="highs")
        assert est.success
        out.append(sign * est.fun)
    assert np.allclose(out, [max(0.0, ul - p / dl), 1.0 - p / dh])
    return out


def smooth(k, n, params, loss=False):
    # Axis 0 is time, remaining dimensions independent blocks and pairs.
    k = np.asarray(k)
    n = np.asarray(n)
    if not len(k) or not np.all((0 <= k) & (k <= n)):
        raise ValueError("Invalid count data")
    p, a, b, l, h = params
    ll = k * np.log(h / l) + (n - k) * np.log((1 - h) / (1 - l))
    pred = p
    f = []
    total = 0.0
    for i in range(len(k)):
        if loss:
            u = k[i] * np.log(l) + (n - k[i]) * np.log1p(-l)
            total += np.sum(u + np.logaddexp(np.log1p(-pred), np.log(pred) + ll[i]))
        post = expit(logit(pred) + ll[i])
        f.append(post)
        pred = a + (b - a) * post
    if loss:
        return -total
    for i in range(len(k) - 2, -1, -1):
        pred = a + (b - a) * f[i]
        f[i] = f[i] * (b * f[i + 1] / pred + (1 - b) * (1 - f[i + 1]) / (1 - pred))
    return np.array(f)


def fit_activity(k, n):
    """Fit a two-state binomial model on training blocks only."""
    runs = []
    for init in [
        [0.4, 0.1, 0.9, 0.03, 0.45],
        [0.7, 0.35, 0.65, 0.12, 0.65],
        [0.25, 0.06, 0.75, 0.01, 0.25],
    ]:
        r = minimize(
            lambda x: smooth(k, n, x, True),
            init,
            bounds=[(0.0001, 0.9999)] * 5,
            method="L-BFGS-B",
            options={"ftol": 1e-13, "maxiter": 200},
        )
        if r.success:
            p, a, b, l, h = r.x
            params = r.x if l <= h else np.array([1 - p, 1 - b, 1 - a, h, l])
            runs.append((r.fun, params))
    if not runs:
        raise RuntimeError("No activity fit converged")
    return min(runs, key=lambda z: z[0])[1]


def adjust(visits, site, pair, params, sites):
    """Balanced array of slots x blocks x visitors. Zero denotes no detection.

    Positive integers label monitored reader locations. Exclude both focal
    visitors and the focal location when measuring external activity.
    """
    M = np.asarray(visits)
    if (
        M.ndim != 3
        or min(M.shape) < 1
        or site <= 0
        or len(set(pair)) != 2
        or min(pair) < 0
        or max(pair) >= M.shape[2]
    ):
        raise ValueError("Invalid activity panel")
    peers = np.delete(M, pair, axis=2)
    if site not in sites or not set(np.unique(M)) <= set(sites) | {0}:
        raise ValueError("Unknown reader")
    others = set(sites) - {0, site}
    k = np.zeros(M.shape[:2], dtype=int)
    for loc in others:
        k += (peers == loc).any(axis=2)
    post = smooth(k, len(others), params)
    x = M[:, :, pair[0]] == site
    y = M[:, :, pair[1]] == site
    hits = int((x & y).sum())
    U, V = float(x.sum()), float(y.sum())
    N = x.size
    base = U * V / N

    def calc(w):
        a1 = (x * w).sum()
        b1 = (y * w).sum()
        d = w.sum()
        return a1 * b1 / max(d, 1e-10) + (U - a1) * (V - b1) / max(N - d, 1e-10)

    e = calc(post)
    return dict(
        hits=hits,
        flat=base,
        cue=e,
        shifted=calc(np.roll(post, len(post) // 2, axis=0)),
        binary=calc(k > 0),
        adjusted=hits - np.clip(e - base, 0, hits),
        posterior=post,
    )
