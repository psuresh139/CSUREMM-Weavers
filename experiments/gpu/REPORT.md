# What the RTX experiments recover

**Persistent statistical signatures can be ranked in simulated graphs. Mechanism recovery requires additional identifying information.** None of these percentages is an estimate of the proportion of real social ties recovered. All field data stayed local. The RTX 3060 ran only synthetic generators, with one new draw per training batch. Independent seeds quantify computational variability inside each scenario. The design changed as failures were discovered.

## Five batches

[Independent numerical replay](../verify_gpu.py)

| Run | Seeds | Range | Training families | GPU job minutes |
|---|---:|---|---:|---:|
| [benchmark](benchmark_summary.csv) | 83 | 61700–61782 | 76,492,800 | 44.9 |
| [robust](robust_summary.csv) | 71 | 81700–81770 | 116,326,400 | 90.0 |
| [causal](causal_summary.csv) | 90 | 91700–91789 | 73,728,000 | 134.5 |
| [selection](selection_summary.csv) | 47 | 101700–101746 | 57,753,600 | 88.5 |
| [transport](transport_summary.csv) | 24 | 111700–111723 | 29,491,200 | 29.9 |

Jobs overlapped. The minutes are elapsed time per job, not dedicated device time or distinct hours. In the causal batch each base family supplies two paired potential outcomes. These are training counts, excluding calibration and testing. [Run settings](../README.md)

## Identifying which pair

The first, second, fourth and fifth experiments simulate families of six, 15 possible undirected pairs, eight locations, two seasons, missing reads and site-level failures. An active simulated pair copies a visit probabilistically. Its presence is unknown. Train and evaluate on different draws. A response probability of .25 refers to a prospective leader visit, not to all occasions. At most one persistent signature is planted in each family.

**Initial failure.** At 216 occasions per season and response .25, count-based ranking placed a planted pair first 49.2% of the time versus 78.5% for a graph model. Yet with two synchronized subgroups and no planted link it named at least one link in 99.16% of families at its original .5 threshold. The first detector lacked training examples of such subgroups. The earliest transient negative also includes a wraparound case in which the follower becomes the leader. It is excluded from our conclusions. Audit

**Family-aware training.** A 16-class model allowed either no persistent pair or one of 15 alternatives. With a shared calibration rule, the triangle model placed the true link first in 70.02% of positive two-triad families, but issued a correct call in only 34.25%. The false-call probability in a matched two-triad null was 2.36%. It rose to 28.51% under an unseen two-and-four split. The differences between runs combine changes to supervision, calibration and architecture.

**Equal-size follow-up.** Every architecture now uses the same number of trainable parameters and the same data. The dyad model uses its own features, the global model also aggregates the other edges, the neighbor model uses links touching either endpoint, and the triangle model compares how both endpoints relate to each third bird. We score the primary challenge at 216 occasions, two triads, response .25 and the expanded null thresholds. Ranking and calling are different. The columns below condition on an active signature. Unassigned remaining probability after correct and wrong calls represents abstention.

| Model | V4 ranked first | V4 correct call | V4 wrong call | V5 correct call | V5 wrong call |
|---|---:|---:|---:|---:|---:|
| dyad | 48.25% | 7.35% | 2.06% | 6.28% | 1.78% |
| global | 57.01% | 16.74% | 1.37% | 15.30% | 1.02% |
| neighbor | 62.77% | 25.38% | 1.75% | 23.56% | 1.83% |
| triangle | 68.72% | 29.72% | 1.20% | 26.89% | 1.06% |

Measured in percentage points, the paired correct-call gain of triangle over neighboring-link models across seeds was +4.34 ± 0.17 in V4 and +3.33 ± 0.29 in V5 (mean ± one Monte Carlo standard error). The model comparison is retrospective. [V4 plan](selection_plan.md) · [V5 plan](transport_plan.md)

## When shared cues change

Calibrate on separate simulated families without a stable signature. The decision threshold is the maximum across nuisance strata of each best-link score's order statistic at rank ceil(.95 × (n+1)). Call only for a strict exceedance. Within any calibrated stratum this controls the marginal probability of any call in an all-null family at .05 under exchangeable sampling. The claim does not cover unrepresented subgroups, selection across models or causal inference.

V4 uses six null strata. V5 trains with mobile group examples and compares those six thresholds with nine including mobile groups. The “screened” columns recalibrate within families whose top first-season association index is at least .40 with a winning pair meeting three or more times. Entries are probabilities of any erroneous call in the specified null condition at 216 occasions.

| Scenario | V4 six | V4 screened | V5 six | V5 nine | V5 screened |
|---|---:|---:|---:|---:|---:|
| Two fixed triads | 1.81% | 2.07% | 1.36% | 1.36% | 1.24% |
| Two and four | 1.48% | 1.77% | 1.91% | 1.91% | 1.88% |
| Triads, changed follower | 3.90% | 3.47% | 3.60% | 3.60% | 2.40% |
| Triads moving between sites | 27.30% | 24.31% | 1.05% | 1.05% | 1.26% |
| First season only | 6.30% | 9.74% | 5.88% | 5.88% | 9.55% |
| Seasonal subgroup redraw | — | — | 0.31% | 0.31% | 0.34% |

The moving-location condition motivated V5 after observing V4. Improvement there is adaptation to a known failure. Compare V5 six to V5 nine to isolate the calibration change under the same trained weights. The seasonal redraw keeps the original unordered partition 10% of the time. The first-season-only signal remains a concern even after expanding the nulls. The selected threshold refers to this simulated screen only. Selection audit · Transport audit

A common plan can also schedule the exact same records as a pair that follows. Under this causal reinterpretation the V5 triangle model makes a call in 23.09% of ordinary active families at .25, exactly its detection rate using the same observations with following labels. This is a paired equality check. Calling the signature may be useful while attributing its cause remains unjustified.

## What additional information could help?

In a different simulation a directed candidate out of 30 is chosen, both birds have ordered visit times, and a hidden schedule or a direct response can produce identical records. A hypothetical independent assignment can prevent one bird's visit. Under following this can cancel its partner's response. Under the shared plan the partner can still arrive. No such randomized assignment is established in this archive.

At 432 opportunities per season in the valid simulated design with a .28 assignment probability, detection means any positive call and identification means naming the correct directed edge. The disclosed model is given the actual edge, so it only classifies mechanisms.

| Model | Mechanism AUC | False positive | Detection | Identification |
|---|---:|---:|---:|---:|
| difference | 0.605 | 4.89% | 13.92% | 9.58% |
| mlp | 0.677 | 4.90% | 25.97% | 24.74% |
| graph | 0.728 | 4.93% | 33.10% | 32.98% |
| disclosed | 0.824 | 5.01% | 40.20% | — |

The graph model has AUC 0.623 when assignments are rare and 0.638 with heavier read loss. If assignment partly changes the shared plan itself, its transported false-call rate is 15.62%. Pure observation, reader-only masking and a direct effect that cancels both plans identically all give AUC .500 for every model. These equality controls are structural, verified on paired records. Reader downtime cannot act as the simulated intervention. Independent binary and exact-test audit

**Decision.** Keep the triangle model as a simulator benchmark for identifying stable statistical signatures under tested observation conditions. For field forecasting retain the simpler local comparison. For the 20 real relationships use the audited observations and conditional evidence, without converting simulation scores to bond probabilities.
