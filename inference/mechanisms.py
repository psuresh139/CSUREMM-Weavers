"""Synthetic paired-transition likelihood. All data are generated in memory."""

from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax


names = "intercept_a intercept_b own_a own_b a_to_b b_to_a cue_a cue_b coupling".split()
theta = np.array([-1.6, -1.9, 0.65, 0.45, 0.7, 0.0, 0.8, 1.2, 1.0])
H = np.array(list(product([0, 1], repeat=3)))
Y = np.array(list(product([0, 1], repeat=2)))


def features(a, b, c, x, y):
    return [x, y, a * x, b * y, a * y, b * x, c * x, c * y, x * y]


X = np.array([[features(a, b, c, x, y) for x, y in Y] for a, b, c in H], float)


def transition(beta):
    return softmax(X @ beta, axis=1)


def truth(beta):
    # Stationary pair at start. Cue is independent across dates/episodes.
    t = transition(beta)
    p = t.reshape(4, 2, 4)
    m = 0.70 * p[:, 0] + 0.30 * p[:, 1]
    s = np.linalg.solve((np.eye(4) - m.T + np.ones((4, 4))), np.ones(4))
    assert np.all(s > 0) and np.allclose(s @ m, s)
    h = np.kron(s, [0.70, 0.30])
    return h, (h[:, None] * t).ravel()


def channel(q, up=1.0, a=0.8, b=0.7):
    if not all(0 <= x <= 1 for x in (q, up, a, b)):
        raise ValueError("Channel parameters must be probabilities")

    def reader(s):
        return np.array([[1.0, 1 - s], [0.0, s]])

    # The gate is shared by both birds, both bins. Cue log is external.
    cue = np.array([[q, 1 - q], [1 - q, q]])

    def full(A, B):
        pair = np.kron(reader(A), reader(B))
        return np.kron(np.kron(pair, cue), pair)

    K = up * full(a, b) + (1 - up) * full(0.0, 0.0)
    assert np.allclose(K.sum(axis=0), 1)
    return K


def conditioned(beta):
    # Standardize over the true stationary background. Same weights across fits.
    p = transition(beta)
    h = truth(theta)[0].reshape(2, 2, 2)
    rates = (p @ Y.astype(float)).reshape(2, 2, 2, 2)
    ab = np.sum(h.sum(axis=0) * (rates[1, :, :, 1] - rates[0, :, :, 1]))
    ba = np.sum(h.sum(axis=1) * (rates[:, 1, :, 0] - rates[:, 0, :, 0]))
    return np.r_[beta, ab, ba]


def objective(z, r, K):
    h = softmax(np.r_[0.0, z[9:]])
    p = transition(z[:9])
    joint = p * h[:, None]
    obs = K @ joint.ravel()
    G = (K.T @ (-r / obs)).reshape(8, 4)
    g = (G * joint).sum(axis=1)
    grad = np.einsum("ij,ijk->k", joint * G - p * g[:, None], X)
    return -r @ np.log(obs), np.r_[grad, (g - h * g.sum())[1:]]


def fit(r, K):
    sol = minimize(
        objective,
        np.zeros(16),
        args=(r, K),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-14, gtol=1e-9, maxiter=1200, maxls=40),
    )
    assert sol.success, sol.message
    return conditioned(sol.x[:9])


def proofs():
    # Exact equivalences, checked to floating precision.
    P = np.array([[0.522, 0.098], [0.198, 0.182]])
    cue = 0.7 * np.outer([0.8, 0.2], [0.9, 0.1]) + 0.3 * np.outer(
        [0.2, 0.8], [0.3, 0.7]
    )
    a, b = P[1, 0] / P[0, 0], P[0, 1] / P[0, 0]
    s = np.log(P[1, 1] * P[0, 0] / P[1, 0] / P[0, 1])
    alt = np.array([[1, b], [a, a * b * np.exp(s)]])
    assert np.allclose(P, alt / alt.sum()) and np.allclose(cue, P)
    lag = P[:, 1] / P.sum(axis=1)
    assert np.allclose(np.column_stack([1 - lag, lag]) * P.sum(axis=1)[:, None], P)
    print(
        "Hidden contemporaneous cue mimics log OR",
        s,
        "delayed cue mimics lag difference",
        np.diff(lag)[0],
    )
    # If outages force both true values to zero, external cue unaffected,
    # they generate the exact same recorded distribution as downtime.
    K = channel(0.8, 0.85)
    h, p = truth(theta)
    bothzero = np.zeros_like(p)
    bothzero[0] = 0.7
    bothzero[4] = 0.3
    assert np.allclose(K @ p, channel(0.8) @ (0.85 * p + 0.15 * bothzero))
    # Population regression after ideal inversion.
    A = (X[:, 1:] - X[:, :1]).reshape(-1, 9)
    assert np.linalg.matrix_rank(A) == 9
    out = []
    for q in [0.5, 0.51, 0.6, 0.8, 1.0]:
        for up in [0.0, 0.05, 0.85, 1.0]:
            k = channel(q, up)
            rank = np.linalg.matrix_rank(k)
            err = np.nan
            cond = np.nan
            if rank == 32:
                cond = np.linalg.cond(k)
                u = np.linalg.solve(k, k @ p).reshape(8, 4)
                est = np.linalg.lstsq(
                    A, np.log(u[:, 1:] / u[:, :1]).ravel(), rcond=None
                )[0]
                err = np.max(abs(est - theta))
                assert err < 1e-9
            out.append([q, up, rank, cond, err])
    checks = pd.DataFrame(
        out, columns="cue_accuracy up rank condition max_error".split()
    )
    # Finite difference audit of the 16-dimensional likelihood score.
    z = np.linspace(-1.0, 0.5, 16)
    f = lambda v: objective(v, K @ p, K)[0]
    test = np.array([(f(z + v) - f(z - v)) / 2e-6 for v in np.eye(16) * 1e-6])
    assert np.allclose(test, objective(z, K @ p, K)[1], atol=1e-8)
    est = fit(K @ p, K)
    assert np.allclose(est, conditioned(theta), atol=5e-5)
    print("True parameters and standardized effects", conditioned(theta))
    print("Population fit", est)
    return checks


def simulate(repetitions=50, sizes=(10000, 100000)):
    """Compare calibrated, outage-ignoring and naive fits on the same synthetic draws."""
    rng = np.random.default_rng(53)
    h, p = truth(theta)
    outputs = names + ["risk_a_to_b", "risk_b_to_a"]
    ground = conditioned(theta)
    records = []
    for q in [0.55, 0.8, 1.0]:
        K = channel(q, 0.85)
        for n in sizes:
            for rep in range(repetitions):
                obs = rng.multinomial(n, K @ p) / n
                # All variants trained on the same draw within condition.
                for tag, assumed in [
                    ("calibrated", K),
                    ("ignore_gate", channel(q)),
                    ("as_logged", np.eye(32)),
                ]:
                    est = fit(obs, assumed)
                    records.append([q, n, rep, tag, *est])
    d = pd.DataFrame(records, columns=["q", "n", "rep", "fit", *outputs])

    rows = []
    for labels, g in d.groupby(["q", "n", "fit"]):
        for k, truth_value in zip(outputs, ground):
            y = g[k].to_numpy()
            rows.append(
                [
                    *labels,
                    k,
                    truth_value,
                    *np.quantile(y, [0.1, 0.5, 0.9]),
                    np.mean(abs(y - truth_value)),
                    np.mean(abs(y - truth_value) > 0.2),
                ]
            )
    s = pd.DataFrame(
        rows,
        columns="q n fit term truth p10 median p90 mae fraction_error_above_0.2".split(),
    )
    return d, s


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--simulate", action="store_true", help="Also run the 900 likelihood fits"
    )
    args = parser.parse_args()
    print(proofs().to_string(index=False))
    if args.simulate:
        _, summary = simulate()
        print(summary[summary.term.isin(names[4:6])].round(4).to_string(index=False))
