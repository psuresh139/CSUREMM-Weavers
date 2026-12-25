# CSUREMM Weavers

Which social relationships can we infer from RFID detections? This project
follows colonial weaver birds from second-by-second nest records (2013–2017)
to network analysis, machine learning, and the design of better observations.

## From detections to networks

The [Python pipeline](python-graph-ml/README.md) cleans detection logs, links
bird identities across records, and groups visits into time windows to build
weighted association networks. We use graph metrics to study whether birds
retain their social roles across years and how those roles relate to breeding
success. We also generate node2vec embeddings and compare GraphSAGE with a
shared-neighbor baseline for link prediction.

The [original R analyses](r-analysis/) cover spatial and temporal associations,
mixed models, and birds that connect groups.

## Which relationships can the sensors distinguish?

Two pairs can have identical co-occurrence patterns simply because of how
visits are recorded. The [companion working paper](https://github.com/psuresh139/edge-observability/blob/main/note.pdf)
asks when the observations allow us to estimate each pair’s effect separately.

In a synthetic network, 7 of 19 edge effects are initially identifiable.
Under the model’s assumptions, four additional groups of five visitors are
necessary and sufficient to distinguish all 19 effects. The
[Python demo and tests](https://github.com/psuresh139/edge-observability)
reproduce this result without field data.

## Data availability

**No study data is included in this repository** — neither raw field data
(logger detections, banding, breeding, relatedness) nor any per-individual
derived data. Only analysis code and aggregate, non-identifying result tables
are tracked. The underlying data belongs to the original field project (based on
the study system of Yiru Cheng's PhD dissertation) and is available only on
request from the data custodians. To reproduce results, place the raw files at
the paths in `python-graph-ml/config.py` and run the pipeline.
