from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KMCTrajectory:
    states: np.ndarray
    times: np.ndarray


@dataclass(frozen=True)
class TPTResult:
    q_plus: np.ndarray
    q_minus: np.ndarray
    reactive_current: np.ndarray
    net_current: np.ndarray
    reactive_rate: float


def validate_rate_matrix(K, atol=1e-10):
    K = np.asarray(K, dtype=float)
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError("K must be a square matrix.")
    off_diagonal = K.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    if np.any(off_diagonal < -atol):
        raise ValueError("Off-diagonal entries of K must be nonnegative rates.")
    if not np.allclose(K.sum(axis=1), 0.0, atol=atol):
        raise ValueError("Rows of K must sum to zero.")
    rates = off_diagonal.sum(axis=1)
    expected_diagonal = -rates
    if not np.allclose(np.diag(K), expected_diagonal, atol=atol):
        raise ValueError("Diagonal entries must equal minus the escape rates.")
    if np.any(rates <= atol):
        raise ValueError("Every state must have a positive escape rate.")
    return K


def stationary_distribution(K):
    K = validate_rate_matrix(K)
    n_states = K.shape[0]
    lhs = np.vstack([K.T, np.ones(n_states)])
    rhs = np.zeros(n_states + 1)
    rhs[-1] = 1.0
    pi, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
    pi = np.maximum(pi, 0.0)
    return pi / pi.sum()


def escape_rates(K):
    K = validate_rate_matrix(K)
    return -np.diag(K)


def branching_probabilities(K):
    K = validate_rate_matrix(K)
    rates = escape_rates(K)
    branch = K / rates[:, None]
    np.fill_diagonal(branch, 0.0)
    return branch


def gillespie(K, start_state, t_max=None, n_hops_max=None, rng=None):
    K = validate_rate_matrix(K)
    rng = np.random.default_rng() if rng is None else rng
    rates = escape_rates(K)
    branch_cdf = np.cumsum(branching_probabilities(K), axis=1)
    state = int(start_state)
    time = 0.0
    states = [state]
    times = [time]
    hops = 0
    while True:
        u_wait, u_branch = rng.random(2)
        time += -np.log(u_wait) / rates[state]
        if t_max is not None and time > t_max:
            break
        state = int(np.searchsorted(branch_cdf[state], u_branch))
        states.append(state)
        times.append(time)
        hops += 1
        if n_hops_max is not None and hops >= n_hops_max:
            break
    return KMCTrajectory(np.asarray(states, dtype=np.int64), np.asarray(times))


def first_passage_time(K, start_state, target_state, rng=None):
    K = validate_rate_matrix(K)
    rng = np.random.default_rng() if rng is None else rng
    rates = escape_rates(K)
    branch_cdf = np.cumsum(branching_probabilities(K), axis=1)
    state = int(start_state)
    target = int(target_state)
    time = 0.0
    while state != target:
        u_wait, u_branch = rng.random(2)
        time += -np.log(u_wait) / rates[state]
        state = int(np.searchsorted(branch_cdf[state], u_branch))
    return float(time)


def sample_first_passage_times(K, start_state, target_state, n_samples, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    return np.asarray(
        [
            first_passage_time(K, start_state, target_state, rng=rng)
            for _ in range(int(n_samples))
        ],
        dtype=float,
    )


def mfpt_matrix(K):
    K = validate_rate_matrix(K)
    n_states = K.shape[0]
    output = np.zeros((n_states, n_states), dtype=float)
    for target in range(n_states):
        keep = [index for index in range(n_states) if index != target]
        subgenerator = K[np.ix_(keep, keep)]
        tau = -np.linalg.solve(subgenerator, np.ones(len(keep)))
        for local_index, state in enumerate(keep):
            output[state, target] = tau[local_index]
    return output


def time_weighted_populations(trajectory, t_max=None, n_states=None):
    states = np.asarray(trajectory.states, dtype=np.int64)
    times = np.asarray(trajectory.times, dtype=float)
    if t_max is None:
        t_max = float(times[-1])
    if n_states is None:
        n_states = int(states.max()) + 1
    dwell = np.diff(np.append(times, t_max))
    populations = np.zeros(n_states, dtype=float)
    for state in range(n_states):
        populations[state] = dwell[states == state].sum() / t_max
    return populations


def tpt_reactive_flux(K, pi, source_state, sink_state):
    K = validate_rate_matrix(K)
    pi = np.asarray(pi, dtype=float)
    n_states = K.shape[0]
    source = int(source_state)
    sink = int(sink_state)
    q_plus = np.zeros(n_states, dtype=float)
    q_plus[source] = 0.0
    q_plus[sink] = 1.0
    interior = [i for i in range(n_states) if i not in (source, sink)]
    if interior:
        K_ii = K[np.ix_(interior, interior)]
        rhs = -K[np.ix_(interior, [sink])].ravel()
        q_plus[interior] = np.linalg.solve(K_ii, rhs)

    q_minus = 1.0 - q_plus
    current = np.zeros_like(K, dtype=float)
    for i in range(n_states):
        for j in range(n_states):
            if i != j:
                current[i, j] = pi[i] * q_minus[i] * K[i, j] * q_plus[j]
    net = np.maximum(0.0, current - current.T)
    reactive_rate = float(net[source, :].sum() - net[:, source].sum())
    return TPTResult(q_plus, q_minus, current, net, reactive_rate)


def save_rate_matrix_bundle(directory, K, labels=None, pi=None):
    from pathlib import Path

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    K = validate_rate_matrix(K)
    if pi is None:
        pi = stationary_distribution(K)
    if labels is None:
        labels = np.asarray([str(index) for index in range(K.shape[0])])
    np.save(directory / "K_matrix.npy", K)
    np.save(directory / "pi.npy", np.asarray(pi, dtype=float))
    np.save(directory / "labels.npy", np.asarray(labels))


def load_rate_matrix_bundle(directory):
    from pathlib import Path

    directory = Path(directory)
    K = np.load(directory / "K_matrix.npy")
    pi = np.load(directory / "pi.npy")
    labels = np.load(directory / "labels.npy")
    validate_rate_matrix(K)
    return K, pi, labels
