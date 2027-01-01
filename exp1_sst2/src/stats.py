"""Statistics on matched pairs. Correctness is 1/0 per sentence; an invalid answer counts as wrong."""
import numpy as np


def accuracy(correct):
    return float(np.mean(correct))


def paired_permutation_test(correct_neg, correct_pos, n_perm=10000, seed=0):
    """Two-sided sign-flip test on the paired differences (pos - neg). Returns (observed diff, p-value)."""
    d = np.asarray(correct_pos, float) - np.asarray(correct_neg, float)
    obs = d.mean()
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = (signs * d).mean(axis=1)
    p = (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)
    return float(obs), float(p)


def bootstrap_ci(correct_neg, correct_pos, n_boot=10000, seed=0, level=0.95):
    """Percentile bootstrap CI for the accuracy gap, resampling pairs."""
    d = np.asarray(correct_pos, float) - np.asarray(correct_neg, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))
