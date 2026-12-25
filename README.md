# CSUREMM Weavers

**When two birds keep showing up together, how can we tell whether they're choosing each other?**

Weaver birds nest in colonies, sometimes with several nests in one tree. A small radio tag identifies each bird. A reader at a nest entrance records the tag and the time it passes nearby. This is radio-frequency identification, or RFID.

Imagine that one bird often arrives a minute after another. It might be following the first bird. Both might also be returning after the same disturbance. Those two stories can produce exactly the same timestamps.

This project asks what we can learn from those records, where the evidence runs out, and how we could design better observations. **All examples here use simulated data.**

[Try the demos](#try-it-yourself) · [Read the working paper](design/note.pdf) · [Explore the code](#research-guide)

## From visits to a social network

In the [RFID demo](dataset/README.md), four birds visit three nest entrances over three days. Call them A, B, C and D. For a first pass, count two birds as visiting together when the same reader detects them in the same five-minute window.

| Day | Entrance 1 | Entrance 2 | Entrance 3 |
|---|---|---|---|
| 1 | A and B | C | D |
| 2 | A and B | C | D |
| 3 | A | B and C | D |

Draw a dot for each bird and connect pairs that visited together. That's a network. The **weight** of a connection tells us how often the pair shared a visit out of the days we detected either bird.

A and B shared visits on **2 of 3 days**. B and C shared one. D stays in the network with no connections. We saw D every day, so we can distinguish that case from a bird the readers never detected.

The next question is whether the pattern depends on how we defined a visit. The demo repeats the analysis by grouping detections that cluster in time. Both methods give the same two connections in this example.

## What could the readers have told us?

Suppose A, B and C each visit once. Keep the times fixed and shuffle the birds' names. Could A and B end up together?

![With three separate time windows, A and B can never share one. With a shared window and a solo window, A and B are together in one of three possible groupings.](design/contrast.svg)

On the left, **no assignment** puts A and B together. Even a strong preference for each other would be invisible to a model that holds those time windows fixed. On the right, the shared window could contain A and B, A and C, or B and C. If all three groupings are equally likely, A and B have a one-in-three chance of being together.

This is the idea behind **identifiability**. If two explanations predict exactly the same probabilities for everything we can observe, no algorithm can tell them apart using those observations alone.

## How we test the idea

**Can a model find a relationship we know is there?** We build simulated networks, give some pairs a tendency to meet, and hide those labels from the models. In [one comparison](experiments/README.md), a model using encounter timing ranked those pairs better on average than a graph neural network. In [a separate experiment](experiments/gpu/REPORT.md), a model frequently flagged pairs even when an entire group was moving together and no pair had a special connection.

**Which extra observations would help?** In a [synthetic network with 19 candidate pairs](design/README.md), the initial observations let us distinguish only seven pair effects. We proved that four additional groups of five visitors were necessary and sufficient to distinguish all 19, assuming we could choose the groups and observe the required arrival patterns. Four groups are enough to make the effects mathematically distinguishable. Estimating their strength accurately can take many more observations.

**Why this matters beyond birds.** The same question comes up when people share a workplace or devices connect to the same access point. A shared schedule can look like a relationship. Before fitting a more complex model, ask what observation would separate those explanations.

## Try it yourself

From the repository root, run this with Python 3.10 or newer. It needs no extra packages.

```sh
python3 design/demo.py
```

Look for **7 → 10 → 13 → 16 → 19**. Each step shows how many pair effects the model can distinguish after adding another group. The code calls this number the *rank*.

<details>
<summary><strong>Run the RFID example and model comparisons</strong></summary>

These commands use a virtual environment on macOS or Linux. All examples run on CPU.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m dataset.demo
python experiments/compare.py
python -m latent.demo
python -m research
```

- `dataset.demo` builds the three-day network above from synthetic records. A, B, C and D appear as XX11, XX22, XX33 and XX44.
- `experiments/compare.py` compares four models with simpler prediction rules on the same generated networks.
- `latent.demo` tests whether models can recover changes in activity when some days are missing.
- `research` explores reader outages, shared activity and how to allocate limited monitoring time.

</details>

## Research guide

The [mathematical walkthrough](design/METHODS.md) explains how to turn possible observations into a matrix and test which effects can be estimated separately. The [five-page paper](design/note.pdf) gives the proofs.

<details>
<summary><strong>Browse the methods and source code</strong></summary>

| Question | Code and experiment |
|---|---|
| How do repeats, aliases and tester reads affect the data? | [Ingestion](dataset/build.py), [identity and normalization](dataset/normalize.py), [source accounting](dataset/accounting.py) |
| Which visits belong to the same event? | [Network reconstruction](rebuild/networks.py) compares fixed windows with Gaussian mixtures and retains isolated nodes. [Original pipeline](pipeline/) includes the daily Simple Ratio Index. |
| Can the graph predict later associations? | [Chronological splits](rebuild/learning.py), [node2vec](embeddings/), [GraphSAGE](ml/gnn_link_prediction.py), [temporal networks](ml/tgn_dynamic.py), [triangle messages](inference/triangles.py) |
| How stable are observed patterns? | [Hidden Markov models](latent/README.md), [role simulations](roles/simulation.py), [year and plot transfer](study/transfer.py), [day/night analysis](analysis/) |
| Can missed observations mimic behavior? | [Reader coverage and shared activity](research/coverage.py), [transition likelihood](inference/mechanisms.py), [observation controls](study/) |
| Where should additional readers go? | [Conditional likelihood](research/likelihood.py), [placement and scheduling](research/schedules.py), [minimum panel cover](design/observability.py) |

</details>

<details>
<summary><strong>Verify the experiments and extend the pipeline</strong></summary>

Run `python3 experiments/verify_gpu.py` to check the saved results from 315 simulation runs without a GPU. For the remaining checks, use the virtual environment above.

```sh
python -m unittest discover -s tests
python -m unittest discover -s design
python -m unittest research.test_methods
python -m inference.mechanisms
python -m inference.triangles
```

The mechanisms example checks an exact observational equivalence, likelihood gradients and population recovery under a calibrated reader model. The triangle example trains on seven simulated periods and scores three later periods. The [optional Python stack](requirements-optional.txt) supports additional embedding, clustering and graph learning scripts. The [R models](latent/README.md#optional-r-checks) have separate dependencies.

The original graph and ML scripts expect additional tables matching [config.py](config.py). For new work, start with the [input contract](dataset/README.md) and [reconstruction code](rebuild/). The two approaches use different sampling frames. The original daily index counts colony-days with raw detections. The rebuilt index counts plot-days with eligible event membership.

</details>

## Data and credit

This work builds on the CSUREMM project and the weaver study system of Yiru Cheng’s doctoral research. The public demonstrations use invented observations. Field detections, identity crosswalks, annotations, coordinates, individual networks and fitted field models remain private. The [standalone methods repository](https://github.com/psuresh139/edge-observability) contains the synthetic paper and exact solver.
