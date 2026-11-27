"""Pooled participant metrics with paired, stratified bootstrap across repeats."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.classification_metrics import (
    compute_binary_metrics,
    pick_threshold_by_specificity,
)

METRICS = ['auroc', 'sensitivity', 'specificity', 'sensitivity_spec70', 'accuracy',
           'f1', 'auprc', 'threshold_spec70', 'achieved_specificity']


def summarize_outer_models(subjects: pd.DataFrame, fold_scores: np.ndarray) -> dict:
    """Evaluate eligible participants per model; summarize all 5 or 25 model metrics."""
    scores = np.asarray(fold_scores, dtype=float)
    if scores.ndim != 3 or scores.shape[0] not in (1,5) or scores.shape[1:] != (5,len(subjects)):
        raise ValueError('Expected 1 or 5 repeats, five folds, and aligned participants')
    if subjects.ID.isna().any() or subjects.ID.duplicated().any():
        raise ValueError('Expected unique nonmissing participant IDs')
    if not subjects.fold.dropna().isin(range(5)).all() or not subjects.y_true.isin([0,1]).all():
        raise ValueError('Invalid participant labels or fold assignments')
    if not np.isfinite(subjects.n_coughs).all() or (subjects.n_coughs <= 0).any():
        raise ValueError('Invalid cough counts')
    rows = []
    for repeat, models in enumerate(scores,1):
        for fold, probabilities in enumerate(models):
            use = (subjects.fold.eq(fold) | subjects.fold.isna()).to_numpy()
            subset = subjects.loc[use]
            y, p = subset.y_true.to_numpy(), probabilities[use]
            context = f'repeat {repeat}, fold {fold}'
            if set(np.unique(y)) != {0,1}:
                raise ValueError(f'{context}: both classes required; no models may be omitted')
            if not np.isfinite(p).all() or ((p<0)|(p>1)).any():
                raise ValueError(f'{context}: invalid participant probabilities')
            row = compute_binary_metrics(y,p,.5)
            threshold = pick_threshold_by_specificity(y,p,.70)
            operating = compute_binary_metrics(y,p,threshold)
            row.update(repeat=repeat,fold=fold,threshold_spec70=threshold,
                       sensitivity_spec70=operating['sensitivity'],achieved_specificity=operating['specificity'],
                       n_participants=len(subset),n_tb=int(y.sum()),n_non_tb=int((y==0).sum()),
                       n_coughs=int(subset.n_coughs.sum()),n_assigned=int(subset.fold.notna().sum()),
                       n_external=int(subset.fold.isna().sum()))
            if not all(np.isfinite(row[m]) for m in METRICS):
                raise ValueError(f'{context}: undefined metric; no models may be omitted')
            rows.append(row)
    result = {'n_models':len(rows),'folds':rows}
    for metric in METRICS:
        values = [r[metric] for r in rows]
        result[f'{metric}_fold_mean'] = float(np.mean(values))
        result[f'{metric}_fold_sd'] = float(np.std(values,ddof=1))
    return result


def pool_participants(table: pd.DataFrame, fold_probabilities: np.ndarray) -> pd.DataFrame:
    """Select the held-out fold, or average five participant scores for external IDs."""
    required = {'ID', 'y_true', 'fold'}
    if not required.issubset(table.columns) or table.empty:
        raise ValueError('Nonempty ID, y_true, fold columns are required')
    if table.ID.isna().any() or table.ID.astype(str).str.strip().isin(['', 'nan', 'None']).any():
        raise ValueError('Missing participant ID')
    if not table.y_true.isin([0, 1]).all():
        raise ValueError('Invalid participant label')
    grouped = table.groupby('ID', sort=True)
    if not grouped.y_true.nunique().eq(1).all():
        raise ValueError('Conflicting participant labels')
    if not grouped.fold.nunique(dropna=False).eq(1).all():
        raise ValueError('Conflicting participant fold assignments')
    if not table.fold.dropna().isin(range(5)).all():
        raise ValueError('Invalid outer fold assignment')
    p = np.asarray(fold_probabilities, dtype=float)
    if p.shape != (5, len(table)):
        raise ValueError('Expected five outer-model probability arrays')
    counts = table.get('n_coughs', pd.Series(1, index=table.index)).to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError('Invalid cough counts')
    subject = grouped.agg(y_true=('y_true', 'first'), fold=('fold', 'first'))
    scores = []
    for fold in range(5):
        use = table.fold.eq(fold) | table.fold.isna()
        values = p[fold, use]
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError('Invalid required prediction probabilities')
        block = pd.DataFrame({'ID': table.loc[use, 'ID'], 'weighted': values * counts[use], 'n': counts[use]})
        sums = block.groupby('ID')[['weighted', 'n']].sum()
        scores.append((sums.weighted / sums.n).reindex(subject.index).to_numpy())
    matrix = np.stack(scores)
    final = np.empty(len(subject))
    assigned = subject.fold.notna().to_numpy()
    indices = np.flatnonzero(assigned)
    final[assigned] = matrix[subject.fold.iloc[indices].astype(int), indices]
    final[~assigned] = matrix[:, ~assigned].mean(axis=0)
    subject['p_hat'] = final
    subject['prediction_rule'] = np.where(assigned, 'held_out_fold', 'external_mean_5_models')
    subject['n_coughs'] = pd.Series(counts, index=table.index).groupby(table.ID).sum().reindex(subject.index).astype(int)
    return subject.reset_index()


def weighted_auc_distribution(y: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Exact AUC for bootstrap multiplicities, including half credit for ties."""
    y = np.asarray(y)
    scores = np.asarray(scores)
    weights = np.asarray(weights)
    order = np.argsort(scores, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order]) != 0) + 1]
    positive = np.add.reduceat(weights[:, order] * y[order], starts, axis=1)
    negative = np.add.reduceat(weights[:, order] * (1-y[order]), starts, axis=1)
    denominator = positive.sum(axis=1) * negative.sum(axis=1)
    if (denominator <= 0).any():
        raise ValueError('Both classes are required in each resample')
    return (positive * (negative.cumsum(axis=1) - negative/2)).sum(axis=1) / denominator


def bootstrap_mean_auc(y: np.ndarray, repeat_scores: np.ndarray, *, n_bootstrap: int = 10000, seed: int = 76) -> tuple[float, float]:
    """Percentile CI for the mean repeat AUC, with identical resamples across repeats."""
    y = np.asarray(y)
    scores = np.asarray(repeat_scores, dtype=float)
    if y.ndim != 1 or set(np.unique(y)) != {0, 1}:
        raise ValueError('Both binary outcome classes are required')
    if scores.ndim != 2 or scores.shape[1] != len(y) or not len(scores):
        raise ValueError('Expected aligned repeat-by-participant probabilities')
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('Invalid probabilities')
    if n_bootstrap < 2:
        raise ValueError('At least two bootstrap draws are required')
    rng = np.random.default_rng(seed)
    distribution = np.empty(n_bootstrap)
    classes = [np.flatnonzero(y == label) for label in [0, 1]]
    for start in range(0, n_bootstrap, 256):
        size = min(256, n_bootstrap-start)
        weights = np.zeros((size, len(y)), dtype=np.int64)
        for ids in classes:
            # Multinomial counts represent sampled IDs and their multiplicities.
            weights[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=size)
        distribution[start:start+size] = np.mean([weighted_auc_distribution(y, p, weights) for p in scores], axis=0)
    return tuple(float(v) for v in np.quantile(distribution, [.025, .975]))


def delong_ci(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    positive, negative = np.sort(p[y == 1]), np.sort(p[y == 0])
    m, n = len(positive), len(negative)
    less = np.searchsorted(negative, positive, side='left')
    equal = np.searchsorted(negative, positive, side='right')-less
    v10 = (less + equal/2)/n
    less = np.searchsorted(positive, negative, side='left')
    leq = np.searchsorted(positive, negative, side='right')
    v01 = (m-leq+(leq-less)/2)/m
    variance = (np.var(v10, ddof=1)/m if m>1 else 0)+(np.var(v01, ddof=1)/n if n>1 else 0)
    radius = 1.959963984540054*np.sqrt(variance)
    return max(0., float(v10.mean()-radius)), min(1., float(v10.mean()+radius))


def summarize_repeats(y: np.ndarray, repeat_scores: np.ndarray, *, n_bootstrap: int = 10000, seed: int = 76) -> dict:
    y = np.asarray(y)
    scores = np.asarray(repeat_scores, dtype=float)
    lower, upper = bootstrap_mean_auc(y, scores, n_bootstrap=n_bootstrap, seed=seed)
    repeats = []
    for number, p in enumerate(scores, 1):
        row = compute_binary_metrics(y, p, .5)
        threshold = pick_threshold_by_specificity(y, p, .70)
        operating = compute_binary_metrics(y, p, threshold)
        lo, hi = delong_ci(y, p)
        row.update(repeat=number, sensitivity_spec70=operating['sensitivity'], threshold_spec70=threshold,
                   achieved_specificity=operating['specificity'], delong_lower=lo, delong_upper=hi)
        repeats.append(row)
    result = {'bootstrap_lower': lower, 'bootstrap_upper': upper, 'n_repeats': len(scores), 'repeats': repeats}
    for metric in ['auroc', 'sensitivity', 'specificity', 'sensitivity_spec70', 'accuracy', 'f1', 'auprc', 'threshold_spec70', 'achieved_specificity']:
        values = [r[metric] for r in repeats]
        result[f'{metric}_mean'] = float(np.mean(values))
        result[f'{metric}_sd'] = float(np.std(values, ddof=1)) if len(values)>1 else None
    return result
