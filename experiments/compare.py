"""Run all four synthetic estimators in a temporary directory. No field inputs."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))


def main():
    import numpy as np
    from benchmark import synthetic
    from run import run
    from evaluate import recover

    previous = Path.cwd()
    with TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            for part, data in zip(("train", "test"), synthetic()):
                np.savez_compressed(f"synthetic_{part}.npz", **data)
            for method in ("controls", "bayes", "point", "latent", "gnn"):
                run(method, datasets=("synthetic",))
            recover()
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    main()
