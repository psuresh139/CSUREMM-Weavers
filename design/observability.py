"""Exact finite design calculations. Python 3.10+, standard library only."""
from fractions import Fraction
from itertools import combinations
from math import comb


def basis(rows):
    """Return a rational echelon basis keyed by pivot column."""
    pivots = {}
    for row in rows:
        r = list(map(Fraction, row))
        for j, x in enumerate(r):
            if not x:
                continue
            if j not in pivots:
                pivots[j] = [y/x for y in r]
                break
            r[:] = [a-x*b for a, b in zip(r, pivots[j], strict=True)]
    return pivots


def differences(scores):
    """Each block must be centered separately."""
    first, *rest = scores
    return [tuple(x-y for x, y in zip(s, first, strict=True)) for s in rest]


def split(vertices, k, edges):
    """All legal co-use scores for one exchangeable two-slot block."""
    v = set(vertices)
    if not 0 < k < len(v):
        raise ValueError("Both slots must be occupied")
    def score(a):
        return tuple(int(i in v and j in v and ((i in a) == (j in a)))
                     for i, j in edges)
    return [score(set(a)) for a in combinations(sorted(v), k)]


def cover(edges, cap=5):
    """Minimum panel cover by exact subset DP for small edge sets."""
    if cap < 2:
        raise ValueError("At least two endpoints required")
    panels = {0: frozenset()}
    plans = {0: ()}
    for mask in range(1, 1 << len(edges)):
        bit = mask & -mask
        panels[mask] = panels[mask ^ bit].union(edges[bit.bit_length()-1])
        if len(panels[mask]) <= cap:
            plans[mask] = (panels[mask],)
            continue
        sub = (mask-1) & mask
        options = []
        while sub:
            if sub & bit and len(panels[sub]) <= cap:
                options.append((panels[sub],) + plans[mask ^ sub])
            sub = (sub-1) & mask
        plans[mask] = min(options, key=len)
    return plans[(1 << len(edges))-1]


def errors(n, cutoff):
    """False positive and negative under independent 2+1 windows."""
    fp = sum(comb(n, j)*2**(n-j) for j in range(cutoff, n+1))
    fn = sum(comb(n, j) for j in range(cutoff))
    return Fraction(fp, 3**n), Fraction(fn, 2**n)


if __name__ == '__main__':
    edges = list(combinations(range(5), 2))
    for n, k in [(4, 2), (5, 2)]:
        e = list(combinations(range(n), 2))
        print(f"{k}+{n-k} complete panel: rank", len(basis(differences(split(range(n), k, e)))))
    print("2+3 with one excluded edge: rank", len(basis(differences(split(range(5), 2, edges[:-1])))))
    print("12-label union bound", float(12*max(errors(242, 101))))
