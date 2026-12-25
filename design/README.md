# Which network edges can a sensor identify?

Three visitors, three detections, one question. Can these records tell us whether A and B tend to arrive together?

![Three visitors seen separately give no contrast. With two in the first slot, the pair can vary across assignments.](contrast.svg)

If every occupied slot contains one visitor, any reassignment leaves the pair count at zero. With two visitors in one slot and one in another, A and B can be together or apart. Under uniform assignment they are together with probability 1/3. Doubling the weight of that outcome raises the probability to 1/2.

This project asks what a network model can learn **before training**. It enumerates the outcomes a design permits, identifies which parameter changes leave the entire distribution unchanged, and searches for observations that remove those ambiguities.

## Run in under a minute

Python 3.10 or newer, standard library only. Run from this directory.

```sh
python3 demo.py
python3 -m unittest -v
python3 observability.py
```

In the [synthetic example](demo.py), 7 of 19 coefficients are initially identifiable. The exact search finds four additional five-visitor panels. Their cumulative ranks are **7 → 10 → 13 → 16 → 19**. The example uses invented participants and attendance. No field data are needed.

## Try to break the design

```python
from observability import basis, differences, split

edges = [(0, 1), (2, 3)]
for n in (4, 5):
    rows = differences(split(range(n), 2, edges))
    print(n, len(basis(rows)))  # four visitors give rank 1, five give rank 2
```

In a balanced split, the two pairs are always together or always separated as pairs. Both columns vary, but only the sum of their coefficients can be estimated. The fifth visitor breaks this constraint.

[Read the five-page working paper](note.pdf) · [Read the proof](METHODS.md) · [Inspect the exact solver](observability.py) · [See the tests](test_design.py)

## What this demonstrates

- Exact arithmetic separates structural ambiguity from poor numerical conditioning.
- A panel is an assumed opportunity to observe a specified group. It takes more than choosing sensor locations to guarantee such opportunities.
- Full rank distinguishes probability laws. It does not guarantee a precise estimate from a small sample, a social bond, or a causal interpretation.

The subset solver uses exponential time, up to order 3^m for m missing edges. It targets small design audits. A production design would also model movement, reader uptime, alternative partners and the cost of finding informative panels.
