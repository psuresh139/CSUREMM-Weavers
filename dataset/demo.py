"""Synthetic RFID source → canonical records → two observation networks."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from dataset.build import build
from dataset.reader import connect
from dataset.verify import verify
from rebuild.run import build as rebuild


def generate(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    birds = ["XX11", "XX22", "XX33", "XX44"]
    with (root / "sex_labels.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metal", "combo", "uid", "sex"])
        for i, bird in enumerate(birds):
            writer.writerow([bird, f"alias{i}", f"person{i}", "MF"[i % 2]])
    with (root / "observations_seconds.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Date", "Time", "Kring", "plot", "colony", "nest"])
        for day in range(1, 4):
            date = f"2024-01-{day:02d}"
            for bird, minute, nest in zip(birds, [0, 1, 2, 3], [1, 1 if day < 3 else 2, 2, 3]):
                writer.writerow([date, f"08:0{minute}:00", bird, "DEMO", "DEMO_01", nest])
        writer.writerow([date, "08:03:00", birds[-1], "DEMO", "DEMO_01", 3])
        writer.writerow([date, "08:03:00", "TEST_TAG", "DEMO", "DEMO_01", 3])


def run(root):
    root = Path(root)
    inputs, canonical, graphs = root / "inputs", root / "canonical", root / "graphs"
    generate(inputs)
    build(inputs, canonical)
    audit = verify(canonical, data=inputs)
    assert audit["exported_detections"] == 12
    database = canonical / "study.sqlite"
    with connect(database) as db:
        assert db.execute("SELECT count(*) FROM birds WHERE canonical_uid IS NOT NULL").fetchone()[0] == 4
    rebuild(database, graphs)
    edges = {}
    for method in ("fixed5", "gmm"):
        path = graphs / "networks" / "2024" / "DEMO" / "daytime" / method
        edges[method] = pd.read_csv(path / "edges.csv")
    return edges


if __name__ == "__main__":
    with TemporaryDirectory() as root:
        for method, edges in run(root).items():
            print(method)
            print(edges[["bird_a", "bird_b", "shared_days", "weight"]].to_string(index=False))
