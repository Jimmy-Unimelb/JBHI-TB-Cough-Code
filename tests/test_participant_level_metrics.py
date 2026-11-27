import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.evaluation import participant_level_metrics as participant_metrics

from src.evaluation.participant_level_metrics import (
    pool_participants,
    bootstrap_mean_auc,
    weighted_auc_distribution,
    summarize_repeats,
)


class ParticipantMetricsTests(unittest.TestCase):
    def test_model_summary_uses_all_25_metrics_and_held_out_membership(self):
        subjects = pd.DataFrame({'ID':list(map(str, range(12))), 'y_true':[0,1]*6,
                                 'fold':np.repeat(range(5),2).tolist()+[np.nan,np.nan],
                                 'n_coughs':np.arange(1,13)})
        scores = np.random.default_rng(76).uniform(size=(5,5,12))
        result = participant_metrics.summarize_outer_models(subjects, scores)
        expected = []
        for rep in range(5):
            for fold in range(5):
                use = subjects.fold.eq(fold) | subjects.fold.isna()
                expected.append(roc_auc_score(subjects.loc[use,'y_true'], scores[rep,fold,use]))
        self.assertEqual(result['n_models'],25)
        np.testing.assert_allclose([r['auroc'] for r in result['folds']],expected)
        self.assertAlmostEqual(result['auroc_fold_mean'],np.mean(expected))
        self.assertAlmostEqual(result['auroc_fold_sd'],np.std(expected,ddof=1))
        self.assertNotAlmostEqual(result['auroc_fold_sd'],np.std(np.reshape(expected,(5,5)).mean(axis=1),ddof=1))
        for r in result['folds']:
            self.assertEqual((r['n_participants'],r['n_assigned'],r['n_external']), (4,2,2))
            self.assertGreaterEqual(r['achieved_specificity'],.7)

    def test_external_model_auc_is_distinct_from_combined_ensemble_auc(self):
        subjects = pd.DataFrame({'ID':['a','b','c','d'], 'y_true':[0,0,1,1],
                                 'fold':[np.nan]*4, 'n_coughs':[1]*4})
        scores = np.array([[[.1,.2,.3,.4]]*4+[[.9,.8,.1,.2]]])
        result = participant_metrics.summarize_outer_models(subjects,scores)
        self.assertEqual(result['n_models'],5)
        self.assertAlmostEqual(result['auroc_fold_mean'],.8)
        self.assertNotEqual(result['auroc_fold_mean'],roc_auc_score(subjects.y_true,scores.mean(axis=1)[0]))
        self.assertEqual([r['n_external'] for r in result['folds']],[4]*5)

    def test_undefined_fold_or_incomplete_repeats_fail_instead_of_shrinking_denominator(self):
        subjects = pd.DataFrame({'ID':['a','b'],'y_true':[0,1],'fold':[0,1],'n_coughs':[1,1]})
        with self.assertRaisesRegex(ValueError,'repeat 1, fold 0.*both classes'):
            participant_metrics.summarize_outer_models(subjects,np.full((1,5,2),.5))
        with self.assertRaisesRegex(ValueError,'1 or 5 repeats'):
            participant_metrics.summarize_outer_models(subjects,np.full((2,5,2),.5))

    def test_assigned_fold_and_external_are_each_counted_once(self):
        table = pd.DataFrame({'ID': ['a', 'a', 'b', 'b'], 'y_true': [0, 0, 1, 1], 'fold': [1, 1, np.nan, np.nan]})
        predictions = np.array([[.9, .9, .1, .3], [.2, .4, .2, .4], [.9, .9, .3, .5], [.9, .9, .4, .6], [.9, .9, .5, .7]])
        out = pool_participants(table, predictions)
        self.assertEqual(out.ID.tolist(), ['a', 'b'])
        np.testing.assert_allclose(out.p_hat, [.3, .4])
        self.assertEqual(out.n_coughs.tolist(), [2, 2])

    def test_conflicting_labels_are_rejected(self):
        table = pd.DataFrame({'ID': ['a', 'a'], 'y_true': [0, 1], 'fold': [0, 0]})
        with self.assertRaisesRegex(ValueError, 'label'):
            pool_participants(table, np.full((5, 2), .5))

    def test_weighted_auc_matches_explicit_duplicate_sampling_with_ties(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        scores = np.array([.1, .5, .5, .5, .8, .9])
        weights = np.array([[2, 1, 0, 2, 0, 1], [0, 2, 3, 1, 0, 0]])
        actual = weighted_auc_distribution(y, scores, weights)
        expected = []
        for w in weights:
            ids = np.repeat(np.arange(len(y)), w)
            expected.append(roc_auc_score(y[ids], scores[ids]))
        np.testing.assert_allclose(actual, expected)

    def test_bootstrap_uses_same_participants_across_repeats(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        p = np.array([.1, .4, .8, .2, .5, .9])
        out = bootstrap_mean_auc(y, np.stack([p, 1-p]), n_bootstrap=200, seed=76)
        np.testing.assert_allclose(out, [.5, .5], atol=1e-14)

    def test_bootstrap_is_reproducible_and_single_repeat_supported(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([[.1, .4, .3, .8]])
        self.assertEqual(bootstrap_mean_auc(y, p, n_bootstrap=200), bootstrap_mean_auc(y, p, n_bootstrap=200))

    def test_auc_is_averaged_after_evaluating_each_repeat(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([[.1, .2, .3, .4], [.9, .8, .1, .2]])
        result = summarize_repeats(y, scores, n_bootstrap=100)
        self.assertAlmostEqual(result['auroc_mean'], .5)
        self.assertAlmostEqual(result['auroc_sd'], np.std([1., 0.], ddof=1))
        self.assertNotEqual(result['auroc_mean'], roc_auc_score(y, scores.mean(axis=0)))
        single = summarize_repeats(y, scores[:1], n_bootstrap=100)
        self.assertIsNone(single['auroc_sd'])


if __name__ == '__main__':
    unittest.main()
