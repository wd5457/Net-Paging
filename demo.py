import numpy as np

from NetworkBagging import (
    default_neighborhood_quantile,
    edge_probability_mse,
    neighborhood_smoothing,
    network_bagging,
    sample_graphon,
)


graphons = (
    lambda x, y: 1 / (1 + np.exp(-max(x, y) ** 2 + min(x, y) ** 4)),
    lambda x, y: 0.6 * (round(10 * x) == round(10 * y))
    + 0.4 * (round(10 * x) != round(10 * y)),
    lambda x, y: np.exp(-max(x, y) ** 0.75),
    lambda x, y: (x**2 + y**2) / 3 * np.cos(1 / (x**2 + y**2)) + 0.15,
    lambda x, y: 1 / (1.5 + abs(np.cos(-20 * (x**3 + y**3)))),
    lambda x, y: (x + y) / 2,
    lambda x, y: 1
    / (
        1
        + np.exp(
            10
            * min(
                0.2 * abs(x - y),
                max(
                    0.18 - (x - 0.5) ** 2 - (y - 0.5) ** 2,
                    (x - 0.5) ** 2 + (y - 0.5) ** 2 - 0.245,
                ),
            )
        )
    ),
    lambda x, y: min(
        np.exp(0.05 - (x - 0.5) ** 2 - (y - 0.5) ** 2)
        * np.cos(0.4 / ((x - 0.5) ** 2 + (y - 0.5) ** 2))
        / 5,
        np.exp(0.0004 - (x - 0.125) ** 2 - (y - 0.125) ** 2)
        * np.cos(0.1 / ((x - 0.125) ** 2 + (y - 0.125) ** 2))
        / 5,
        np.exp(0.0004 - (x - 0.875) ** 2 - (y - 0.875) ** 2)
        * np.cos(0.1 / ((x - 0.875) ** 2 + (y - 0.875) ** 2))
        / 5,
    )
    + 0.4,
)


if __name__ == "__main__":
    sample_size = 200
    rng = np.random.default_rng(12345)

    A, P, _ = sample_graphon(sample_size, graphons[7], rng=rng)

    P_hat_ns = neighborhood_smoothing(
        A,
        neighborhood_quantile=default_neighborhood_quantile,
    )
    P_hat_nb = network_bagging(
        A,
        masking_rate=0.1,
        num_bags=350,
        neighborhood_quantile=default_neighborhood_quantile,
        n_cores=4,
        seed=1,
    )

    print(edge_probability_mse(P, P_hat_ns), edge_probability_mse(P, P_hat_nb))
