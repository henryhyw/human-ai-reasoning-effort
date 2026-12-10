"""Fixed-effect projections and two-way clustered score variance."""

import numpy as np
import pandas as pd


def residualize(frame, values, factors, tolerance=1e-10, max_iterations=1000):
    """Project one or more columns off additive categorical fixed effects."""
    from scipy.sparse import coo_matrix, hstack
    from scipy.sparse.linalg import lsmr

    values = np.asarray(values, dtype=float)
    one_column = values.ndim == 1
    if one_column:
        values = values[:, None]
    blocks = []
    for factor in factors:
        group, levels = pd.factorize(frame[factor], sort=False)
        if (group < 0).any():
            raise ValueError("Missing fixed-effect identifier")
        blocks.append(
            coo_matrix(
                (np.ones(len(frame)), (np.arange(len(frame)), group)),
                shape=(len(frame), len(levels)),
            )
        )
    nuisance = hstack(blocks, format="csr")
    residual = np.empty_like(values)
    for column in range(values.shape[1]):
        fit = lsmr(
            nuisance,
            values[:, column],
            atol=tolerance,
            btol=tolerance,
            maxiter=max_iterations * 20,
        )
        if fit[1] not in (0, 1, 2, 4, 5):
            raise RuntimeError(f"Fixed-effect projection did not converge ({fit[1]})")
        residual[:, column] = values[:, column] - nuisance @ fit[0]
    return residual[:, 0] if one_column else residual


def variance(scores, items, actors, rank):
    """Compute the score variance clustered by puzzle and solver."""

    def component(labels):
        codes, levels = pd.factorize(labels)
        sums = np.bincount(codes, weights=scores)
        groups, n = len(levels), len(scores)
        return np.square(sums).sum() * groups / (groups - 1) * (n - 1) / (n - rank)

    joint = pd.MultiIndex.from_arrays([items, actors])
    return float(component(items) + component(actors) - component(joint))


def ordinary_fit(frame, response, factors):
    """Fit the correctness coefficient after removing categorical effects."""
    projected = residualize(frame, np.column_stack([frame.correct, response]), factors)
    x, y = projected.T
    beta = float(x @ y / (x @ x))
    return beta, x * (y - beta * x) / (x @ x)
