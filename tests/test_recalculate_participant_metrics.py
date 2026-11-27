import unittest
import hashlib
import json
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from scripts.recalculate_participant_metrics import (
    active_rows,
    aggregate_model_batches,
    export_workbooks,
    process_group,
    source_signatures,
    verify_workbooks,
)
from src.evaluation.participant_level_metrics import summarize_outer_models, summarize_repeats


class RecalculationTests(unittest.TestCase):
    def test_exported_workbook_preserves_metrics_and_blank_rows(self):
        subjects = pd.DataFrame({
            "ID": ["a", "b", "c", "d"],
            "fold": [np.nan] * 4,
            "y_true": [0, 0, 1, 1],
            "n_coughs": [1, 2, 3, 4],
        })
        scores = np.array([[[0.1, 0.6, 0.4, 0.8]] * 5])
        folds = summarize_outer_models(subjects, scores)
        for fold in folds["folds"]:
            fold["model_root"] = "models/local"
        pooled = summarize_repeats(subjects.y_true.to_numpy(), scores.mean(axis=1), n_bootstrap=30)
        results = [
            {
                **folds,
                **pooled,
                "key": "original|solicited_tb_non_tb_8|Handcrafted|Logistic Regression",
                "cohort": "T3",
                "mode": mode,
                "n_participants": 4,
                "n_tb": 2,
                "n_non_tb": 2,
                "n_coughs": 10,
                "n_assigned": 0,
                "n_external": 4,
                "source_run": "local/inference",
            }
            for mode in ["solicited", "longitudinal"]
        ]
        rows = [
            [None] * 15,
            [None] * 15,
            ["original", "solicited_tb_non_tb_8", "Handcrafted", "Logistic Regression", "T3"] + [0.5] * 10,
            ["original", "longitudinal_tb_non_tb_272", "Handcrafted", "Logistic Regression", "T3"] + [None] * 10,
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "event_metrics.xlsx"
            workbook = openpyxl.Workbook()
            for row in rows:
                workbook.active.append(row)
            workbook.save(original)
            workbook.close()
            book = {
                "input": original.name,
                "output": "participant_metrics.xlsx",
                "condition": "original",
                "rows": rows,
                "sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
            }
            export_workbooks(root, [book], results, bootstrap=30, seed=76)
            verify_workbooks(root, [book], results)

    def test_old_pooled_checkpoints_cannot_be_reused_as_fold_metrics(self):
        key='original|solicited_tb_non_tb_8|Handcrafted|Logistic Regression'
        groups={key:{'config':{'feature_type':'handcrafted'}}}
        with tempfile.TemporaryDirectory() as directory:
            work=Path(directory)
            for cohort in ['T2','T3']:
                for mode in ['solicited','longitudinal']:
                    (work/f'original_handcrafted_{cohort}_{mode}.json').write_text(json.dumps([{'key':key}]))
            with self.assertRaisesRegex(ValueError,'statistics version changed'):
                process_group([key],groups,work,batch_size=2,n_bootstrap=100,seed=76,threads=1)

    def test_neural_matrix_is_read_once_for_equivalent_feature_name_conventions(self):
        target=pd.DataFrame({'ID':['a','b'],'y_true':[0,1],'fold':[0,0]})
        class Model:
            def predict_proba(self,x): return np.column_stack([1-x[:,0],x[:,0]])
        groups={name:[{f:SimpleNamespace(model=Model(),scaler=None,feature_names=(name,)) for f in range(5)}]
                for name in ['Column_0','embedding_0']}
        with patch('scripts.recalculate_participant_metrics.inference.build_feature_matrix',return_value=np.array([[.2],[.8]])) as reader:
            _,predictions=aggregate_model_batches(target,groups,feature_type='wav2vec',feature_root=None)
        self.assertEqual(reader.call_count,1)
        np.testing.assert_array_equal(predictions['Column_0'],predictions['embedding_0'])

    def test_source_rows_can_be_reconstructed_without_an_excel_template(self):
        values={(cohort,mode):[f'{cohort}-{mode}-{i}' for i in range(5)]
                for cohort in ['T1','T2','T3'] for mode in ['solicited','longitudinal']}
        config={'task_name':'longitudinal_tb_non_tb_50','feature_type':'handcrafted','model_name':'lightgbm'}
        with patch('scripts.recalculate_participant_metrics.pd.read_csv',return_value=pd.DataFrame()) as reader:
            with patch('scripts.recalculate_participant_metrics.inference.build_workbook_values',return_value=values):
                rows=source_signatures(Path('/source'),config)
        self.assertEqual(reader.call_count,2)
        self.assertIn(tuple(['longitudinal_tb_non_tb_50','Handcrafted','LightGBM','T1',
                             *values[('T1','solicited')],*values[('T1','longitudinal')]]),rows)

    def test_blank_longitudinal_272_is_not_scheduled(self):
        rows = [[None]*15, [None]*15, ['s', 'longitudinal_tb_non_tb_272', 'F', 'M', 'T1']+[None]*10,
                ['s', 'solicited_tb_non_tb_8', 'F', 'M', 'T1']+[.5]*10]
        self.assertEqual(len(active_rows(rows)), 1)

    def test_streaming_matches_cough_means_and_keeps_repeats_separate(self):
        target = pd.DataFrame({'ID':['a','a','b','b','b'],'y_true':[0,0,1,1,1],
                               'fold':[0,0,np.nan,np.nan,np.nan], 'x':[.1,.3,.2,.4,.6]})
        class Model:
            def __init__(self, offset): self.offset=offset
            def predict_proba(self, x):
                p=x[:,0]+self.offset
                return np.column_stack([1-p,p])
        groups={'model':[{f:SimpleNamespace(model=Model(f*.01+r*.1),scaler=None,feature_names=('x',)) for f in range(5)} for r in range(2)]}
        subjects, predictions, fold_scores = aggregate_model_batches(target, groups, feature_type='handcrafted', feature_root=None, batch_size=2, include_folds=True)
        self.assertEqual(subjects.ID.tolist(), ['a','b'])
        self.assertEqual(subjects.n_coughs.tolist(), [2,3])
        np.testing.assert_allclose(predictions['model'], [[.2,.42],[.3,.52]])
        np.testing.assert_allclose(fold_scores['model'][:,:,1], [[.4,.41,.42,.43,.44],[.5,.51,.52,.53,.54]])
        self.assertTrue(np.isnan(fold_scores['model'][:,1:,0]).all())


if __name__ == '__main__': unittest.main()
