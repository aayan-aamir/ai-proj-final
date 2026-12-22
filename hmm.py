"""Two-state categorical HMM, one sequence for each seat."""

import numpy as np

# Rows are latent states, columns are observed CNN votes.
# Fixed noisy-sensor assumption. Transition probabilities come from train.py.
EMISSION = np.array([[0.75, 0.25], [0.25, 0.75]])
INITIAL = np.array([0.99, 0.01])


def decode(votes, transition):
    """Return the most likely complete path and causal forward probabilities."""
    votes = np.asarray(votes, dtype=int)
    n = len(votes)
    if not n:
        return np.empty(0, dtype=int), np.empty(0)
    log_a = np.log(transition)
    likelihood = EMISSION[:, votes].T
    best = np.log(INITIAL) + np.log(likelihood[0])
    parent = np.zeros((n, 2), int)
    forward = np.empty((n, 2))
    forward[0] = INITIAL * likelihood[0]
    forward[0] /= forward[0].sum()
    for t in range(1, n):
        # Forward sums all possible previous paths. Viterbi keeps the best.
        forward[t] = (forward[t - 1] @ transition) * likelihood[t]
        forward[t] /= forward[t].sum()
        candidates = best[:, None] + log_a
        parent[t] = candidates.argmax(axis=0)
        best = candidates.max(axis=0) + np.log(likelihood[t])
    path = np.empty(n, int)
    path[-1] = best.argmax()
    for t in range(n - 1, 0, -1):
        path[t - 1] = parent[t, path[t]]
    return path, forward[:, 1]
