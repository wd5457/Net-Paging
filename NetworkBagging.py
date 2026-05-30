from __future__ import annotations

from typing import Callable

import numpy as np
from joblib import Parallel, delayed


GraphonFn = Callable[[float, float], float]
QuantileFn = Callable[[int], float]


def default_neighborhood_quantile(n: int) -> float:
    return float(np.sqrt(np.log(n) / n))


def _validate_adjacency(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square adjacency matrix.")
    if A.shape[0] < 2:
        raise ValueError("A must contain at least two nodes.")
    return A


def _upper_triangle_indices(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(n=n, k=1)


def sample_graphon(
    n: int,
    graphon: GraphonFn,
    *,
    sort: bool = True,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample an undirected graph from a graphon.

    Returns `(A, P, u)`, where `A` is the adjacency matrix, `P` is the
    edge-probability matrix, and `u` contains the latent positions.
    """
    if n < 2:
        raise ValueError("n must be at least 2.")
    if rng is None:
        rng = np.random.default_rng(42)

    u = np.linspace(1e-10, 1 - 1e-10, n)
    if sort:
        u = np.sort(u)[::-1]

    A = np.zeros((n, n), dtype=np.float64)
    P = np.zeros((n, n), dtype=np.float64)

    for i, u_i in enumerate(u):
        P[i, i] = graphon(u_i, u_i)
        for j in range(i + 1, n):
            p_ij = graphon(u_i, u[j])
            P[i, j] = P[j, i] = p_ij
            A[i, j] = A[j, i] = rng.binomial(1, p_ij)

    return A, P, u


def neighborhood_smoothing_distances(A: np.ndarray) -> np.ndarray:
    """Compute distances with max over k != i, i'."""
    A = _validate_adjacency(A)
    n = A.shape[0]
    inner_products = A @ A.T

    pairwise_diffs = np.abs(
        inner_products[:, None, :] - inner_products[None, :, :]
    ) / n

    node_ids = np.arange(n)
    pairwise_diffs[node_ids, :, node_ids] = 0
    pairwise_diffs[:, node_ids, node_ids] = 0

    return np.max(pairwise_diffs, axis=2)


def neighborhood_smoothing(
    A: np.ndarray,
    neighborhood_quantile: QuantileFn | None = None,
    *,
    return_details: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Estimate edge probabilities by neighborhood smoothing.

    The distance follows

        d_tilde^2(i, i') = max_{k != i, i'} |<A_i - A_i', A_k>| / n.
    """
    A = _validate_adjacency(A)
    n = A.shape[0]
    quantile_fn = neighborhood_quantile or default_neighborhood_quantile
    h = float(quantile_fn(n))

    distances = neighborhood_smoothing_distances(A)
    thresholds = np.quantile(distances, h, axis=1, keepdims=True)
    neighborhood_matrix = (distances < thresholds).astype(np.float64)
    np.fill_diagonal(neighborhood_matrix, 0)

    row_sums = neighborhood_matrix.sum(axis=1, keepdims=True)
    smoothing_matrix = neighborhood_matrix / (row_sums + 1e-10)

    P_hat = smoothing_matrix @ A
    P_hat = (P_hat + P_hat.T) / 2
    np.fill_diagonal(P_hat, 0)

    if not return_details:
        return P_hat

    return P_hat, {
        "distances": distances,
        "neighborhood_matrix": neighborhood_matrix,
        "smoothing_matrix": smoothing_matrix,
    }


def _masked_adjacency(
    A: np.ndarray,
    masking_rate: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    n = A.shape[0]
    upper_i, upper_j = _upper_triangle_indices(n)

    A_masked = A.copy()
    density = float(np.mean(A_masked[upper_i, upper_j]))

    num_masked = int(len(upper_i) * masking_rate)
    masked_edges = rng.choice(len(upper_i), size=num_masked, replace=False)

    row_ids = upper_i[masked_edges]
    col_ids = upper_j[masked_edges]
    sampled_edges = rng.binomial(1, density, size=num_masked)

    A_masked[row_ids, col_ids] = sampled_edges
    A_masked[col_ids, row_ids] = sampled_edges
    np.fill_diagonal(A_masked, 0)

    return A_masked, density


def _network_bagging_one(
    A: np.ndarray,
    masking_rate: float,
    neighborhood_quantile: QuantileFn,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    A_masked, density = _masked_adjacency(A, masking_rate, rng)

    P_hat, details = neighborhood_smoothing(
        A_masked,
        neighborhood_quantile=neighborhood_quantile,
        return_details=True,
    )
    P_hat = (P_hat - masking_rate * density) / (1 - masking_rate)
    P_hat = np.clip(P_hat, 0, 1)

    return P_hat, details["neighborhood_matrix"]


def network_bagging(
    A: np.ndarray,
    masking_rate: float,
    num_bags: int,
    neighborhood_quantile: QuantileFn | None = None,
    *,
    n_cores: int = 1,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    return_details: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, list[np.ndarray]]]:
    """Run network bagging with neighborhood smoothing as the base estimator."""
    A = _validate_adjacency(A)
    if not 0 <= masking_rate < 1:
        raise ValueError("masking_rate must satisfy 0 <= masking_rate < 1.")
    if num_bags < 1:
        raise ValueError("num_bags must be positive.")
    if n_cores < 1:
        raise ValueError("n_cores must be positive.")
    if rng is None:
        rng = np.random.default_rng(seed)

    quantile_fn = neighborhood_quantile or default_neighborhood_quantile
    seeds = rng.integers(
        0,
        np.iinfo(np.uint32).max,
        size=num_bags,
        dtype=np.uint32,
    )

    if n_cores == 1:
        results = [
            _network_bagging_one(A, masking_rate, quantile_fn, int(bag_seed))
            for bag_seed in seeds
        ]
    else:
        results = Parallel(n_jobs=n_cores, prefer="threads")(
            delayed(_network_bagging_one)(A, masking_rate, quantile_fn, int(bag_seed))
            for bag_seed in seeds
        )

    estimates, neighborhood_matrices = zip(*results)
    P_hat = np.mean(estimates, axis=0)

    if not return_details:
        return P_hat

    return P_hat, {
        "bag_estimates": list(estimates),
        "bag_neighborhood_matrices": list(neighborhood_matrices),
    }


def edge_probability_mse(P: np.ndarray, P_hat: np.ndarray) -> float:
    """Mean squared error over off-diagonal upper-triangle entries."""
    P = _validate_adjacency(P)
    P_hat = _validate_adjacency(P_hat)
    if P.shape != P_hat.shape:
        raise ValueError("P and P_hat must have the same shape.")

    upper = _upper_triangle_indices(P.shape[0])
    return float(np.mean((P[upper] - P_hat[upper]) ** 2))


__all__ = [
    "default_neighborhood_quantile",
    "edge_probability_mse",
    "neighborhood_smoothing",
    "neighborhood_smoothing_distances",
    "network_bagging",
    "sample_graphon",
]
