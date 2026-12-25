"""Follow generated detections to an association graph without loading field data."""
import networkx as nx
import pandas as pd
from rebuild.networks import prepare, memberships, associations, metrics


def main():
    rows = []
    # A and B share an entrance twice. On day three B visits C instead.
    for day in range(1, 4):
        date = f"2020-01-{day:02d}"
        for bird, nest, time in [
            ("A", "east", "08:00:01"), ("A", "east", "08:00:09"),
            ("B", "east" if day < 3 else "west", "08:01:15"),
            ("C", "west", "08:02:00"), ("D", "south", "08:02:03"),
        ]:
            rows.append((bird, nest, f"{date}T{time}", date))
    columns = ["bird_id", "location_id", "timestamp", "behavioral_date"]
    reads = prepare(pd.DataFrame(rows, columns=columns))
    groups, _ = memberships(reads, "fixed5")
    edges, eligible, _ = associations(groups)
    graph = nx.Graph()
    graph.add_nodes_from(eligible.bird_id)
    for e in edges.itertuples():
        graph.add_edge(e.bird_a, e.bird_b, weight=e.weight, distance=1/e.weight)
    assert len(reads) == 12 and graph.number_of_edges() == 2
    assert graph["A"]["B"]["weight"] == 2/3 and graph.degree["D"] == 0
    print(f"{len(rows)} reads → {len(reads)} distinct bird-entrance minutes")
    print(edges[["bird_a", "bird_b", "shared_days", "weight"]].to_string(index=False))
    print(metrics(graph)[["bird_id", "strength"]].to_string(index=False))


if __name__ == "__main__":
    main()
