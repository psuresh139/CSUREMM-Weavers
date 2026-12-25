# CSUREMM Weavers

**Which relationships can an RFID network distinguish?**

Two birds can visit the same nest because they travel together, react to a shared disturbance, or use the same entrance independently. This project follows that ambiguity from detection logs through graph construction, prediction, and observation design.

[RFID pipeline](dataset/README.md) · [Model comparison](experiments/README.md) · [Observation design](research/README.md) · [Working paper](design/note.pdf)

![Three separate visits give no timing contrast. A shared slot allows a pair to vary across legal assignments.](design/contrast.svg)

## Run the project

Start with the [exact design example](design/README.md). These commands need only Python 3.10 or newer.

```sh
python3 design/demo.py
python3 experiments/verify_gpu.py
```

For the full walkthrough, create an environment in the repository root. The examples generate their own observations and can run on CPU.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m dataset.demo
python -m latent.demo
python experiments/compare.py
python -m research
```

The first demo writes synthetic detections and identity labels to a temporary directory, builds a SQLite database, verifies source counts and reconstructs two networks. Three observation days give one pair an association weight of 2/3 and another 1/3. The remaining demos use separate simulations tailored to each question.

## Research guide

| Question | Code and experiment |
|---|---|
| How do repeats, aliases and tester reads affect the data? | [Ingestion](dataset/build.py), [identity and normalization](dataset/normalize.py), [source accounting](dataset/accounting.py) |
| Which visits belong to the same event? | [Network reconstruction](rebuild/networks.py) compares fixed windows with Gaussian mixtures and retains isolated nodes. [Original pipeline](pipeline/) includes the daily Simple Ratio Index. |
| Can the graph predict later associations? | [Chronological splits](rebuild/learning.py), [node2vec](embeddings/), [GraphSAGE](ml/gnn_link_prediction.py), [temporal networks](ml/tgn_dynamic.py), [triangle messages](inference/triangles.py) |
| How stable are observed patterns? | [Hidden Markov models](latent/README.md), [role simulations](roles/simulation.py), [year and plot transfer](study/transfer.py), [day/night analysis](analysis/) |
| Can missed observations mimic behavior? | [Reader coverage and shared activity](research/coverage.py), [transition likelihood](inference/mechanisms.py), [observation controls](study/) |
| Where should additional readers go? | [Conditional likelihood](research/likelihood.py), [placement and scheduling](research/schedules.py), [minimum panel cover](design/observability.py) |

## What the examples show

- In the synthetic [19-edge design](design/METHODS.md), four additional groups of five visitors raise the number of identifiable coefficients from 7 to 19. The result assumes the specified groups and attendance patterns are available. Full rank does not guarantee precise estimates.
- The [four-model benchmark](experiments/README.md) compares Bayesian, point-process, latent-position and graph neural estimators against simple baselines on the same generated graphs. Which model ranks highest depends on the simulated conditions.
- The [GPU study](experiments/gpu/REPORT.md) includes 315 synthetic runs. A detector can rank a planted pair yet fail when a group moves together. A shared schedule and a direct response can produce identical observations.

## Verify and extend

```sh
python -m unittest discover -s tests
python -m unittest discover -s design
python -m unittest research.test_methods
python -m inference.mechanisms
python -m inference.triangles
```

The mechanisms example checks an exact observational equivalence, likelihood gradients and population recovery under a calibrated reader model. The triangle example trains on seven simulated periods and scores three later periods. The [optional Python stack](requirements-optional.txt) supports additional embedding, clustering and graph learning scripts. The [R models](latent/README.md#optional-r-checks) have separate dependencies.

The original graph and ML scripts expect additional tables matching [config.py](config.py). For new work, start with the [input contract](dataset/README.md) and [reconstruction code](rebuild/). The two approaches use different sampling frames. The original daily index counts colony-days with raw detections. The rebuilt index counts plot-days with eligible event membership.

## Data and credit

This work builds on the CSUREMM project and the weaver study system of Yiru Cheng’s doctoral research. The public demonstrations use invented observations. Field detections, identity crosswalks, annotations, coordinates, individual networks and fitted field models remain private. The [standalone methods repository](https://github.com/psuresh139/edge-observability) contains the synthetic paper and exact solver.
