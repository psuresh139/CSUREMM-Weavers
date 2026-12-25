"""Run a deterministic example using invented visitors and schedules."""

import numpy as np
from .coverage import bridge, adjust, silence_bounds
from .occupancy import feasible, mass
from .likelihood import Likelihood, naming
from .schedules import select


def main():
    print("Availability between tests:", round(bridge(15, 45, 0.8, 60), 3))
    print("Bounds on inactivity:", np.round(silence_bounds(0.2, 0.8, 1, 0.5, 1), 3))
    visits = np.zeros((6, 3, 4), int)
    visits[::2, :, :] = [1, 1, 2, 3]
    result = adjust(visits, 1, (0, 1), (0.5, 0.3, 0.7, 0.1, 0.9), [1, 2, 3])
    print("Coincidences, raw and adjusted:", result["hits"], round(result["adjusted"], 3))

    rows = {"a": {5}, "b": {5}, "c": {15}}
    print("Legal assignments by AB overlap:", mass(rows, set(), "a", "b", {5, 15}))
    _, obs, tables = feasible(rows, set(), 0)
    scores = (tables[:, :, 0] * tables[:, :, 1]).sum(1)
    ll = Likelihood([(scores - int(obs[:, 0] @ obs[:, 1]))[:, None]])
    print("Information at zero:", ll.information([0.0]))
    print(
        "Naming probability among three hypothetical edges:",
        round(naming([([0], scores[:, None])], 2.0, 3), 3),
    )
    # The four-unit block would leave one unit unspendable.
    print("Chosen time blocks:", select([4, 3, 2], [0, 1, 2], [5])[0])


if __name__ == "__main__":
    main()
