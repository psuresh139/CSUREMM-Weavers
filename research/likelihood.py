"""Exact conditional likelihood and Bayes decisions on finite supports."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from itertools import product
from collections import defaultdict
from functools import lru_cache


class Likelihood:
    """Each input matrix contains all legal scores minus observed scores."""

    def __init__(self, blocks):
        groups = []
        multiplicities = []
        for x in blocks:
            x = np.asarray(x)
            if x.ndim != 2 or not (x == 0).all(1).any():
                raise ValueError("Expected at least one observed row per block")
            support, counts = np.unique(x, axis=0, return_counts=True)
            groups.append(support)
            multiplicities.append(counts)
        self.x = np.vstack(groups).astype(float)
        self.logcounts = np.log(np.concatenate(multiplicities))
        self.n = np.array([sum(m) for m in multiplicities])
        self.n_unique = np.array(list(map(len, groups)))
        self.start = np.cumsum(self.n_unique) - self.n_unique
        self.index = np.repeat(np.arange(len(groups)), self.n_unique)

    def terms(self, b):
        eta = self.x @ b + self.logcounts
        scale = np.maximum.reduceat(eta, self.start)
        p = np.exp(eta - scale[self.index])
        z = np.add.reduceat(p, self.start)
        p /= z[self.index]
        nll = scale + np.log(z)
        ex = np.add.reduceat(self.x * p[:, None], self.start, axis=0)
        return nll, ex, p

    def information(self, b):
        _, ex, p = self.terms(b)
        return self.x.T @ (self.x * p[:, None]) - ex.T @ ex

    def fit(self, keep=None):
        keep = np.ones(len(self.n), dtype=bool) if keep is None else keep

        def loss(b):
            nll, g, _ = self.terms(b)
            return (nll[keep] - np.log(self.n[keep])).sum(), g[keep].sum(axis=0)

        fit = minimize(
            loss,
            np.zeros(self.x.shape[1]),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-12, 12)] * self.x.shape[1],
            options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 300, "maxls": 80},
        )
        assert fit.success or np.max(np.abs(fit.jac)) < 1e-4, (fit.message, fit.jac)
        return fit.x, -fit.fun, np.max(np.abs(fit.jac))


def test(lr, w, alpha=0.05):
    idx = np.argsort(-lr)
    p = w[idx]
    q = lr[idx]
    assert np.isclose(q @ p, 1.0, rtol=1e-8)
    mass = np.clip(alpha - (np.cumsum(p) - p), 0, p)
    assert np.isclose(mass.sum(), alpha)
    return mass @ q


def decision(X, w, b, h):
    d = X.shape[1]
    bits = np.array(list(product((0, 1), repeat=d)))
    prior = np.prod(np.where(bits, h, 1 - h), axis=1)
    logw = np.log(w)
    eta = b * X @ bits.T
    lr = eta - logsumexp(eta + logw[:, None], axis=0)
    p = np.exp(lr + logw[:, None]) * prior
    mix = p.sum(1)
    assert np.allclose(p.sum(0), prior)
    post = p / mix[:, None]
    j = post @ bits
    correct = mix @ np.maximum(j, 1 - j)
    exact = p.max(1).sum()
    info = (p * (lr + logw[:, None] - np.log(mix[:, None]))).sum() / np.log(2)
    obs = np.where((X == 0).all(1))[0].item()
    return correct, exact, info, j[obs], post[obs, 0] / prior[0]


@lru_cache(None)
def binary(numerators, f):
    p = np.array([1.0])
    for a in numerators:
        p = np.convolve(p, [1 - a, a])
    alt = p * (f ** np.arange(len(p), dtype=float))
    alt /= alt.sum()
    return 0.5 * np.maximum(p, alt).sum() - 0.5


def naming(terms, f, count):
    # Under a single planted edge, identify via maximum likelihood. Other
    # candidates remain indistinguishable from the null. Join joint factors.
    if not terms:
        return 1 / count
    keys = sorted(set(i for ids, _ in terms for i in ids))
    assert len(keys) <= count
    # split into components, then integrate maximum by its CDF
    G = []
    for ids, H in terms:
        z = set(ids)
        keep = []
        for group in G:
            if group & z:
                z |= group
            else:
                keep.append(group)
        G = keep + [z]
    dist = []
    for comp in G:
        idx = sorted(comp)
        Q = {tuple([0] * len(idx)): 1.0}
        for ids, H in terms:
            if ids[0] not in comp:
                continue
            x = np.zeros((len(H), len(idx)), int)
            x[:, [idx.index(i) for i in ids]] = H
            v, n = np.unique(x, axis=0, return_counts=True)
            n = n / n.sum()
            out = defaultdict(float)
            for I, p in Q.items():
                for J, q in zip(v, n):
                    out[tuple(a + b for a, b in zip(I, J))] += p * q
            Q = out
        x = f ** np.array(list(Q), float)
        p = np.array(list(Q.values()))
        lr = x / (p @ x)
        dist.append((np.maximum(float(len(keys) < count), lr.max(1)), p))
    grid = np.unique(np.concatenate([x for x, p in dist]))
    cdf = np.ones(len(grid))
    for x, p in dist:
        cdf *= np.cumsum(np.bincount(np.searchsorted(grid, x), weights=p, minlength=len(grid)))
    assert np.isclose(cdf[-1], 1)
    return grid @ np.diff(np.r_[0, cdf]) / count
