"""Run Gaussian and categorical hidden-state recovery on generated profiles."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from latent import categorical, hmm, simulation
from study.transfer import run as transfer


def main():
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name, generate, estimator in [
            ("Gaussian", simulation.hmm_fixture, hmm.run_hmm),
            ("Categorical", simulation.categorical_fixture, categorical.run_hmm),
        ]:
            root = generate(work / name)
            estimator(root)
            gate = json.loads((root / "hmm_gate.json").read_text())
            print(name, "selected states", gate["regimes"][0]["selected_k"])
        result = transfer(work / "Categorical")
        for fold in result["folds"]:
            print("Held out", fold["axis"], fold["heldout"],
                  "gain over exchangeable baseline",
                  round(fold["gain_over_exchangeable_preference"], 4))


if __name__ == "__main__":
    main()
