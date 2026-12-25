"""A fabricated graph with 19 candidate coefficients."""
from observability import basis, cover, differences, split
from itertools import pairwise


def example():
    missing = (list(pairwise(range(5))) + list(pairwise(range(5, 10)))
               + [(i, i+1) for i in range(10, 18, 2)])
    seen = [(i, i+1) for i in range(20, 34, 2)]
    edges = seen + missing
    rows = []
    for u, v in seen:
        rows.extend(differences(split([u, v, 99], 1, edges)))
    panels = cover(missing)
    ranks = [len(basis(rows))]
    for v in panels:
        padded = v.union(range(len(v)-5, 0))
        rows.extend(differences(split(padded, 2, edges)))
        ranks.append(len(basis(rows)))
    return panels, ranks


if __name__ == "__main__":
    panels, ranks = example()
    print("Historical synthetic rank:", ranks[0], "of 19")
    for panel, rank in zip(panels, ranks[1:]):
        print("Observe", sorted(panel), "padded to five -> rank", rank)
    assert ranks[-1] == 19
