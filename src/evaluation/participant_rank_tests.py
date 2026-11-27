"""Small-sample randomization p-values for paired participant-AUC summaries."""

from functools import lru_cache
from itertools import permutations, product
from math import factorial

import numpy as np
from scipy import stats


def wilcoxon_permutation(differences):
    d = np.round(np.asarray(differences, dtype=float), 12)
    if d.ndim != 1 or not len(d) or not np.isfinite(d).all():
        raise ValueError('Expected a nonempty finite difference vector')
    d = d[d != 0]
    if len(d) > 30:
        raise ValueError('Exact signed-rank counts support at most 30 nonzero pairs')
    doubled_ranks = np.rint(2 * stats.rankdata(abs(d))).astype(int)
    total = int(doubled_ranks.sum())
    positive = int(doubled_ranks[d > 0].sum())
    lower = min(positive, total - positive)
    counts = np.zeros(total + 1, dtype=np.int64)
    counts[0] = 1
    for rank in doubled_ranks:
        counts[rank:] += counts[:-rank].copy()
    p = min(1.0, 2 * int(counts[:lower + 1].sum()) / (2 ** len(d)))
    return {'statistic': lower / 2, 'p_value': p, 'n_nonzero': len(d),
            'n_permutations': 2 ** len(d), 'method': 'exact sign permutations'}


@lru_cache(maxsize=24)
def _friedman_null(sorted_rows, exact_limit, n_resamples, seed):
    ranks = np.array(sorted_rows, dtype=np.int32)
    n, k = ranks.shape
    perm = np.array(list(permutations(range(k))), dtype=int)
    row_perms = [row[perm] for row in ranks]
    # Simultaneously relabelling all columns leaves the statistic unchanged.
    # Fix the first row and permute the remaining rows, including tied-rank multiplicities.
    states = factorial(k) ** (n - 1)
    if states <= exact_limit:
        sums = np.array([ranks[0] + sum((row_perms[i + 1][j] for i, j in enumerate(choice)),
                                      start=np.zeros(k, dtype=np.int32))
                         for choice in product(range(len(perm)), repeat=n - 1)])
        null = np.sum(sums.astype(np.int64) ** 2, axis=1)
        return np.sort(null), True
    rng = np.random.default_rng(seed)
    null = np.empty(n_resamples, dtype=np.int64)
    for start in range(0, n_resamples, 5000):
        size = min(5000, n_resamples - start)
        choices = rng.integers(len(perm), size=(size, n - 1))
        sums = np.broadcast_to(ranks[0], (size, k)).copy()
        for i in range(1, n):
            sums += row_perms[i][choices[:, i - 1]]
        null[start:start + size] = np.sum(sums.astype(np.int64) ** 2, axis=1)
    return np.sort(null), False


def friedman_permutation(values, *, exact_limit=200000, n_resamples=999999, seed=76):
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 3 or not np.isfinite(x).all():
        raise ValueError('Expected finite block-by-condition matrix with at least 2 blocks and 3 conditions')
    ranks = stats.rankdata(x, axis=1, method='average')
    doubled = np.rint(2 * ranks).astype(np.int32)
    if np.all(np.ptp(doubled, axis=1) == 0):
        return {'statistic': 0.0, 'p_value': 1.0, 'asymptotic_p_value': 1.0,
                'kendall_w': 0.0, 'method': 'degenerate: all within-block ranks tied',
                'n_permutations': 1, 'mc_standard_error': 0.0, 'seed': seed}
    statistic, asymptotic = stats.friedmanchisquare(*x.T)
    key = tuple(tuple(sorted(row)) for row in doubled.tolist())
    null, exact = _friedman_null(key, exact_limit, n_resamples, seed)
    observed = int(np.sum(doubled.sum(axis=0).astype(np.int64) ** 2))
    extreme = len(null) - int(np.searchsorted(null, observed, side='left'))
    p = extreme / len(null) if exact else (extreme + 1) / (len(null) + 1)
    return {'statistic': float(statistic), 'p_value': p,
            'asymptotic_p_value': float(asymptotic),
            'kendall_w': float(statistic) / (x.shape[0] * (x.shape[1] - 1)),
            'method': 'exact within-block permutations' if exact else 'Monte Carlo within-block permutations',
            'n_permutations': len(null),
            'mc_standard_error': 0.0 if exact else float(np.sqrt(p * (1 - p) / len(null))),
            'seed': seed}
