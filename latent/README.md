# Latent behavior and observation controls

Run `python -m latent.demo` from the repository root. The example generates two-state processes with missing days in a temporary directory and fits [Gaussian](hmm.py) and [categorical](categorical.py) hidden Markov models. The algorithms account for the elapsed time across missing days. Padding after the last observation contributes no likelihood. The example compares candidate state counts, then performs a separate four-state transfer experiment.

The [transfer comparison](../study/transfer.py) holds out whole years or plots, retaining other groups for training. It compares sequence log likelihood against a stationary marginal, independent categories conditional on observation support, and stable individual preferences integrated over a Dirichlet distribution. The demo has two years and a single plot, so it tests year transfer only. The score reports gain per observed day. The same simulated individuals can occur in both years.

## Additional methods

- [Profiles](profiles.py) summarizes in-memory detections, identity aliases and observation intervals. Small examples with insufficient support deliberately fail the integrity check after writing diagnostics.
- [Reunions](../roles/reunions.py) requires positive evidence of separation and subsequent reunion. [Role controls](../roles/simulation.py) generate observations without role effects and test how location preferences or detection differences can still produce stable factors.
- [Conditional location models](../study/context_generator.py) compare preferences by clock period and recency. The set of active locations is conditioned on observed visits. These scores cannot estimate the probability of observing a silent location.

## Optional R checks

With R, glmmTMB and jsonlite installed, run the simulated serial-dependence check in a fresh directory.

```sh
out=$(mktemp -d)
Rscript study/temporal_sanity.R "$out"
cat "$out/temporal_synthetic_gate.json"
```

The simulation omits a calendar week and checks that the inferred correlation across this gap corresponds to two weekly steps. This is a single-seed sanity check.

The optional [hierarchical model](hierarchy.R) requires MCMCglmm, coda and jsonlite. Generate weekly inputs with `latent.simulation.hierarchical_fixture` and pass the resulting folder to the script. Treat convergence checks as part of the analysis. Only run the posterior scoring and prior diagnostics on successfully fitted chains generated locally. These models summarize detection patterns and do not establish behavioral duties.
