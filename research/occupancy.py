"""Finite binary-table nulls preserving individual attendance and nest-slot counts."""

from collections import Counter
from functools import lru_cache
from itertools import combinations, product
from math import comb
import numpy as np


@lru_cache(maxsize=80000)
def completion(remaining, k):
    """Enumerate choices of k rows from a multiset of remaining degrees.

    Equal residual degrees are exchangeable. Keep their labeled multiplicities.
    """
    if k < 0 or k > len(remaining):
        return ()
    if not k:
        return ((remaining, 1),)
    val = remaining[0]
    n = remaining.count(val)
    out = []
    for take in range(max(0, k + n - len(remaining)), min(n, k) + 1):
        for tail, m in completion(remaining[n:], k - take):
            out.append(
                (
                    (val,) * (n - take) + ((val - 1,) * take if val > 1 else ()) + tail,
                    comb(n, take) * m,
                )
            )
    return tuple(out)


@lru_cache(maxsize=120000)
def polynomial(a, b, rest, cols):
    """Integer coefficient [x^d] counts labeled tables with d pair overlaps.

    In (count,pu,pv), count excludes all pinned rows. A pinned focal has
    degree zero and fixed state 0/1. The flag -1 means free.
    """
    if min(a, b) < 0 or max(a, b, rest[0] if rest else 0) > len(cols):
        return ()
    if not cols:
        return (1,)
    k, pu, pv = cols[0]
    tail = cols[1:]
    out = []
    for i, j in product(range(min(a, 1) + 1), range(min(b, 1) + 1)):
        shift = int(max(pu, i) * max(pv, j))
        for r, m in completion(rest, k - i - j):
            sub = polynomial(a - i, b - j, r, tail)
            if not sub:
                continue
            if shift + len(sub) > len(out):
                out.extend([0] * (shift + len(sub) - len(out)))
            for x, v in enumerate(sub):
                out[x + shift] += v * m
    return tuple(out)


def mass(rows, pinned, u, v, slots, margin=True):
    x = rows[u] & slots
    y = rows[v] & slots
    h = len(x & y)
    if not margin and (not x or not y or (u in pinned and v in pinned)):
        return (0,) * h + (1,)
    if not margin:
        return tuple(
            comb(len(x), i) * comb(len(slots) - len(x), len(y) - i)
            for i in range(min(len(x), len(y)) + 1)
        )
    free = rows.keys() - pinned
    rest = tuple(
        sorted((len(rows[g] & slots) for g in free - {u, v} if rows[g] & slots), reverse=True)
    )
    cols = tuple(
        sorted(
            (
                (
                    sum(t in rows[g] for g in free),
                    int(t in x) if u in pinned else -1,
                    int(t in y) if v in pinned else -1,
                )
                for t in slots
            ),
            reverse=True,
        )
    )
    a = len(x) if u in free else 0
    b = len(y) if v in free else 0
    p = polynomial(a, b, rest, cols)
    assert h < len(p) and p[h] > 0
    return p


def parts(external):
    levels = sorted(set(external.values()))
    if len(levels) < 2:
        return [set(external)]
    threshold = min(
        levels[:-1],
        key=lambda l: abs(len(external) - 2 * sum(x <= l for x in external.values())),
    )
    low = {t for t, x in external.items() if x <= threshold}
    return [low, external.keys() - low]


class Score:
    def __init__(self):
        self.obs = 0
        self.offset = 0
        self.p = np.ones(1)
        self.overlap_dates = set()
        self.residual = Counter()
        self.terms = 0
        self.variable_hits = 0
        self.tools = 0

    def add(self, obs, poly, date):
        assert poly[obs] > 0
        self.obs += obs
        self.terms += 1
        if obs > 0:
            self.overlap_dates.add(date)
        nz = [i for i, x in enumerate(poly) if x]
        self.offset += nz[0]
        if len(nz) < 2:
            return
        self.variable_hits += obs
        self.tools += 1
        mean = sum(x * i for i, x in enumerate(poly)) / sum(poly)
        self.residual[date] += obs - mean
        self.p = np.convolve(self.p, np.array(poly[nz[0] : nz[-1] + 1]) / float(sum(poly)))

    def result(self):
        x = self.offset + np.arange(len(self.p))
        mean = x @ self.p
        var = ((x - mean) ** 2) @ self.p
        assert (
            abs(sum(self.p) - 1) < 1e-10
            and abs(sum(self.residual.values()) - self.obs + mean) < 1e-9
        )
        significant = self.obs - mean > 1e-9
        d = self.obs - mean
        return [
            self.obs,
            len(self.overlap_dates),
            self.terms,
            self.tools,
            self.variable_hits,
            len(self.residual),
            self.offset,
            x[-1],
            mean,
            var,
            d,
            d / np.sqrt(var) if var > 0 else 0,
            self.p[self.obs - self.offset :].sum(),
            int(significant),
            d - max(self.residual.values(), default=0),
        ]


from scipy.special import logsumexp
from scipy.optimize import brentq


def statistics(rows, pinned, edges, slots):
    """Return the total count and a generating polynomial as integer weights."""
    visitors = tuple(sorted(i for i in rows if rows[i] & slots))
    taken = {t: frozenset(i for i in visitors if t in rows[i]) for t in slots}
    free = tuple(i for i in visitors if i not in pinned)

    def score(users):
        return sum((min(i, j), max(i, j)) in edges for i, j in combinations(users, 2))

    obs = sum(score(s) for s in taken.values())
    if len(free) <= 1:
        return obs, (0,) * obs + (1,)
    cols = tuple(
        sorted(
            ((len(s - pinned), s & pinned) for s in taken.values()),
            key=lambda x: (-x[0], tuple(sorted(x[1]))),
        )
    )
    start = tuple(len(rows[i] & slots) for i in free)

    @lru_cache(maxsize=None)
    def visit(state, step):
        if step == len(cols):
            return (1,)
        k, fixed = cols[step]
        remaining = len(cols) - step
        must = {i for i, x in enumerate(state) if x == remaining}
        eligible = [i for i, x in enumerate(state) if 0 < x < remaining]
        if len(must) > k or len(eligible) + len(must) < k:
            return ()
        counts = Counter()
        for add in combinations(eligible, k - len(must)):
            active = must.union(add)
            tail = visit(tuple(m - int(i in active) for i, m in enumerate(state)), step + 1)
            if not tail:
                continue
            shift = score(fixed.union(free[i] for i in active))
            for s, q in enumerate(tail):
                counts[s + shift] += q
        if not counts:
            return ()
        return tuple(counts[i] for i in range(max(counts) + 1))

    p = visit(start, 0)
    visit.cache_clear()
    assert p[obs] > 0
    return obs, p


def interval(a):
    """Tilt pooled null by exp(beta*sum of selected coincidences)."""
    x = a.offset + np.arange(len(a.p))
    ok = a.p > 0
    x = x[ok]
    logp = np.log(a.p[ok])
    t = a.obs
    if len(x) == 1:
        return [np.nan, -np.inf, np.inf, np.nan]

    def prob(b):
        h = logp + b * x
        return np.exp(h - logsumexp(h))

    def solve(f):
        return brentq(f, -128, 128)

    mle = (
        -np.inf
        if t == x.min()
        else np.inf if t == x.max() else solve(lambda b: prob(b) @ (x - t))
    )
    lower = -np.inf if t == x.min() else solve(lambda b: prob(b)[x >= t].sum() - 0.025)
    upper = np.inf if t == x.max() else solve(lambda b: prob(b)[x <= t].sum() - 0.025)
    return [mle, lower, upper, prob(0)[x <= t].sum()]


def feasible(rows, pinned, start):
    """Explicit list of all labeled tables with the same column and row margins."""
    if not rows or not set().union(*rows.values()) <= set(range(start, start + 30, 5)):
        raise ValueError("Expected sets of aligned five-minute slots in one half-hour")
    ids = tuple(sorted(rows))
    observed = np.array(
        [[int(t in rows[i]) for i in ids] for t in range(start, start + 30, 5)], dtype=np.int8
    )
    frozen = np.array([i in pinned for i in ids])
    cols = observed[:, ~frozen].sum(axis=1)
    out = observed.copy()
    mutable = np.where(~frozen)[0]

    def fill(j, state):
        if j == 6:
            assert not any(state)
            yield out.copy()
            return
        must = [i for i, m in enumerate(state) if m == 6 - j]
        options = [i for i, m in enumerate(state) if 0 < m < 6 - j]
        k = cols[j] - len(must)
        if not 0 <= k <= len(options):
            return
        for add in combinations(options, k):
            on = set(must).union(add)
            out[j, mutable] = [int(i in on) for i in range(len(state))]
            yield from fill(j + 1, tuple(m - int(i in on) for i, m in enumerate(state)))

    tables = np.array(list(fill(0, tuple(observed[:, ~frozen].sum(axis=0).tolist()))))
    assert np.all(tables.sum(axis=1) == observed.sum(axis=0))
    assert np.all(tables.sum(axis=2) == observed.sum(axis=1))
    assert np.all(tables[:, :, frozen] == observed[:, frozen])
    assert (tables == observed).all(axis=(1, 2)).sum() == 1
    return ids, observed, tables


def power(a):
    """Nonrandomized upper-tail test, alpha at most .05."""
    p = a.p
    x = np.arange(len(p)) + a.offset
    threshold = np.where((np.cumsum(p[::-1])[::-1] <= 0.05) & (p > 0))[0]
    if not len(threshold):
        return [np.nan, 0.0, 0.0, np.inf]
    cut = x[threshold[0]]
    use = p > 0
    x = x[use]
    logp = np.log(p[use])

    def prob(b):
        h = logp + b * x
        return np.exp(h - logsumexp(h))[x >= cut].sum()

    return [cut, prob(0.0), prob(np.log(2)), brentq(lambda b: prob(b) - 0.8, 0, 128)]


def masks(tables, observed, idx):
    adj = (tables[:, 1:, :] * tables[:, :-1, :]).sum(axis=1)
    runs = (adj == (observed[1:, :] * observed[:-1, :]).sum(axis=0)).all(axis=1)
    exact = runs & (tables[:, [0, -1], :] == observed[[0, -1], :]).all(axis=(1, 2))
    cue = (tables[:, idx, :].sum(axis=1) == observed[idx, :].sum(axis=0)).all(axis=1)
    return {
        "pulse": np.ones(len(tables), dtype=bool),
        "runs": runs,
        "boundary": exact,
        "cue": cue,
        "cue_runs": cue & runs,
        "cue_boundary": cue & exact,
    }
