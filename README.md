# CSUREMM Weavers

**Which social relationships can an RFID network distinguish?**

Two birds may visit the same nest because they travel together, respond to the same disturbance, or simply use the same entrance. This project follows that ambiguity from raw RFID detections through graph construction, prediction, and the design of better observations.

[Working paper](design/note.pdf) · [Run the design example](design/README.md) · [Compare four models](experiments/README.md) · [GPU results](experiments/gpu/REPORT.md) · [Graph methods](rebuild/)

![Three separate visits give no timing contrast. A shared slot allows a pair to vary across legal assignments.](design/contrast.svg)

## Start with the smallest experiment

With three visitors in three separate slots, no rearrangement can produce a shared visit. With two visitors in one slot and one in another, a particular pair can be together or apart. The solver enumerates these possibilities and uses exact linear algebra to find which edge effects can be estimated separately.

Run from the repository root with Python 3.10 or newer. These commands need only the standard library.

```sh
python3 design/demo.py
python3 -m unittest discover -s design -v
(cd experiments && python3 verify_gpu.py)
```

In the [synthetic example](design/demo.py), only **7 of 19** edge effects are initially identifiable. The minimum design adds four groups of five visitors, taking the rank from **7 → 10 → 13 → 16 → 19**. This assumes we can choose the groups and observe the required attendance patterns. Full rank alone says little about how precisely we can estimate the effects.

## From field records to inference

| Question | Implementation |
|---|---|
| What counts as an encounter? | [Network reconstruction](rebuild/networks.py) compares five-minute windows and mixture-based gatherings, collapses repeated reads and keeps isolated nodes. |
| What does a graph predict? | [Chronological features](rebuild/learning.py), [node2vec](rebuild/embeddings.py) and [GraphSAGE](rebuild/graphsage.py) support link prediction. |
| How do model assumptions matter? | [Four estimators](models/) compare Bayesian, point-process, latent-position and neural approaches on the same simulated observations. |
| Which signals survive missing data? | [Simulation experiments](experiments/) compare statistical and neural models under changing conditions and shared cues. |
| What would another reader tell us? | [Observation design](design/METHODS.md) connects identifiable effects to the choice of additional observations. |

## Run the model comparison

Use a fresh virtual environment. The comparison runs on CPU and generates its own training and test graphs.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python demo.py
python experiments/compare.py
python -m unittest discover -s tests -v
```

The [RFID demo](demo.py) converts 15 synthetic detections into two weighted edges and keeps a fourth bird with no recorded associates. The comparison then runs four estimators against simple baselines on a separate simulated dataset.

The [five GPU experiments](experiments/gpu/REPORT.md) include saved results for 315 synthetic runs. A detector can rank a planted pair yet fail when a whole group moves together. The experiments separate prediction of a pattern from identification of its cause.

## Data and credit

This work builds on the CSUREMM project and the weaver study system of Yiru Cheng’s doctoral research. The public examples use generated observations. Field detections, individual metadata, original media, trained weights, and field networks are excluded. The companion [edge-observability repository](https://github.com/psuresh139/edge-observability) contains the standalone methods note and solver.

The original field workflow reconciled bird identities and linked RFID records to nest visits. This public package begins with generated reads and contains no loaders for restricted sources. The optional embedding and GraphSAGE modules require node2vec and torch-geometric respectively.
