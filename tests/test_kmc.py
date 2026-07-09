import numpy as np

from committor_kmc import (
    branching_probabilities,
    gillespie,
    mfpt_matrix,
    stationary_distribution,
    validate_rate_matrix,
)


def test_kmc_rate_matrix_utilities():
    K = np.array(
        [
            [-0.3, 0.1, 0.2],
            [0.4, -0.5, 0.1],
            [0.3, 0.2, -0.5],
        ]
    )
    validate_rate_matrix(K)
    branch = branching_probabilities(K)
    assert np.allclose(branch.sum(axis=1), 1.0)
    assert np.allclose(np.diag(branch), 0.0)

    pi = stationary_distribution(K)
    assert np.allclose(pi @ K, 0.0)
    assert np.isclose(pi.sum(), 1.0)

    tau = mfpt_matrix(K)
    assert tau.shape == K.shape
    assert np.allclose(np.diag(tau), 0.0)
    assert np.all(tau[np.eye(3) == 0] > 0.0)

    trajectory = gillespie(K, start_state=0, n_hops_max=5, rng=np.random.default_rng(0))
    assert trajectory.states.size == trajectory.times.size
    assert trajectory.states.size == 6
    assert np.all(np.diff(trajectory.times) > 0.0)
