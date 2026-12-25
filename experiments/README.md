# Recovering planted relationships

## Four estimators on the same graphs

Run `python experiments/compare.py` from the repository root with the demo dependencies installed. This generates 30 training and 60 test graphs, runs the models in a temporary directory, and prints the results. Truth labels are withheld from the estimators. Each model scores the same test pairs.

| Model | What the score uses | Mean average precision |
|---|---|---:|
| [Hierarchical model](../models/bayes/model.py) | Shrinkage of co-detection residuals | 0.519 |
| [Point process](../models/point/model.py) | A likelihood model of encounter counts over time | 0.675 |
| [Latent model](../models/latent/model.py) | Learned position and pair structure | 0.444 |
| [Temporal GNN](../models/gnn/model.py) | Messages between incident pairs | 0.646 |
| [Ridge baseline](../models/controls.py) | Aggregated encounter features | 0.660 |
| Count baseline | Raw co-use totals | 0.479 |

Values are from the CPU replay at model seed 42, averaged over test graphs with planted positives. The generator includes persistent ties, changing ties, sparse reads, group pulses and null graphs. Null graphs have no positive pairs and are excluded from this ranking metric. A run may vary by library or device. These numbers describe the simulator only.

## Replaying the GPU experiments

The [results report](gpu/REPORT.md) describes five separate training batches on an RTX 3060. Each simulation generated its input in memory. These experiments use different tasks and metrics from the four-model comparison above.

| Batch | Program | Question |
|---|---|---|
| Benchmark | [experiment.py](gpu/experiment.py) | Can a detector rank a planted pair? |
| Robustness | [v2.py](gpu/v2.py) | What if related groups visit together? |
| Causal | [causal.py](gpu/causal.py) | When can an independent intervention distinguish mechanisms? |
| Selection | [v4.py](gpu/v4.py) | How does the initial screen affect calibration? |
| Transport | [v5.py](gpu/v5.py) | What changes when location patterns shift? |

From this directory, run `python verify_gpu.py` to reconstruct summary statistics from the saved JSONL and check the printed tables. This needs no GPU or third-party packages. For a small new run with PyTorch, use

```sh
DEVICE=cpu STEPS=4 BATCH=32 TESTS=1 DEPTHS=12 SECONDS_BUDGET=0 python gpu/experiment.py
```

For CUDA, set DEVICE to cuda. The first line of each batch JSONL records the settings, including starting seed, depth, training steps and budget. To replay one trial, set SEED_START to the desired seed and SECONDS_BUDGET to zero. Write fresh outputs outside the tracked results. The [pilot programs](pilots/) cover timing and message-passing ablations.
