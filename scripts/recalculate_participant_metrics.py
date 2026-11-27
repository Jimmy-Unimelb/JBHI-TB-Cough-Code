#!/usr/bin/env python
"""Recompute participant-level summaries from saved models without retaining event predictions."""

from __future__ import annotations

import argparse
from datetime import datetime
import gc
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill
import pandas as pd
import torch

from scripts import infer_tb_non_tb_audio_only as inference
from src.evaluation.participant_level_metrics import METRICS, pool_participants, summarize_repeats, summarize_outer_models

INPUTS = ['metrics_summary.xlsx', 'metrics_lo_summary.xlsx', 'metrics_summary_FNN.xlsx', 'metrics_summary_U-Net.xlsx']
STATISTICS_VERSION = 'participant_outer_models_v2'


def active_rows(rows):
    return [row for row in rows[2:] if any(value is not None for value in row[5:15])]


def source_signatures(path, config):
    """Reconstruct source rows even when its Excel template omits the task size."""
    values = inference.build_workbook_values(
        fold_metrics=pd.read_csv(path/'fold_metrics.csv'),
        combined_metrics=pd.read_csv(path/'combined_metrics.csv'))
    return {tuple([config['task_name'], inference.FEATURE_DISPLAY[config['feature_type']],
                   inference.MODEL_DISPLAY[config['model_name']], cohort,
                   *values[(cohort, 'solicited')], *values[(cohort, 'longitudinal')]])
            for cohort in inference.COHORTS}


def discover_sources(base):
    books, groups, needed = [], {}, {}
    for name in INPUTS:
        path = base/name
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        rows = [list(row) for row in workbook.active.values]
        workbook.close()
        condition = 'FNN' if name.endswith('_FNN.xlsx') else 'U-Net' if name.endswith('_U-Net.xlsx') else 'original'
        book = {'input': name, 'output': path.stem+'_participant_level.xlsx', 'rows': rows,
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'condition': condition}
        books.append(book)
        for row in active_rows(rows):
            key = '|'.join([condition, *row[1:4]])
            needed.setdefault(key, set()).add(tuple(row[1:15]))
    candidates = list(base.glob('*/*/*/inference/*/metrics_summary.xlsx'))+list(base.glob('audio_only_*/metrics_summary.xlsx'))
    matches = {key: [] for key in needed}
    for path in sorted(candidates):
        if not (path.parent/'run_config.json').is_file():
            continue
        config = json.loads((path.parent/'run_config.json').read_text())
        signatures = source_signatures(path.parent, config)
        for key, wanted in needed.items():
            if wanted.issubset(signatures):
                matches[key].append(path.parent)
    for key, paths in matches.items():
        if not paths:
            raise ValueError(f'No complete source inference run matches {key}')
        path = paths[-1]
        config = json.loads((path/'run_config.json').read_text())
        roots = [Path(p) for p in config.get('replicate_model_roots', [config['model_root']])]
        expected = 5 if config['task_name'].startswith('longitudinal') else 1
        if len(roots) != expected:
            raise ValueError(f'{key}: expected {expected} repeats, found {len(roots)}')
        for root in roots:
            for fold in range(5):
                for name in ['model.joblib', 'metadata.json']:
                    if not (root/f'outer_fold_{fold}'/name).is_file():
                        raise FileNotFoundError(root/f'outer_fold_{fold}'/name)
        for feature_path in config['feature_tables'].values():
            if not Path(feature_path).is_file():
                raise FileNotFoundError(feature_path)
        groups[key] = {'config': config, 'roots': roots, 'source': str(path.relative_to(base))}
    return books, groups


def aggregate_model_batches(target, artifact_groups, *, feature_type, feature_root, batch_size=4096, include_folds=False):
    if target.ID.isna().any() or not target.y_true.isin([0,1]).all():
        raise ValueError('Missing IDs or invalid labels')
    grouped = target.groupby('ID', sort=True)
    if not grouped.y_true.nunique().eq(1).all() or not grouped.fold.nunique(dropna=False).eq(1).all():
        raise ValueError('Participant labels or assigned folds are inconsistent')
    subjects = grouped.agg(y_true=('y_true','first'), fold=('fold','first'), n_coughs=('ID','size')).reset_index()
    codes = pd.Categorical(target.ID, categories=subjects.ID).codes
    fold_values = target.fold.to_numpy(dtype=float)
    sums = {key: np.zeros((len(reps),5,len(subjects))) for key,reps in artifact_groups.items()}
    started = time.monotonic()
    for begin in range(0,len(target),batch_size):
        end = min(begin+batch_size,len(target))
        batch = target.iloc[begin:end]
        matrices = {}
        for fold in range(5):
            use = (fold_values[begin:end] == fold) | np.isnan(fold_values[begin:end])
            if not use.any():
                continue
            positions = codes[begin:end][use]
            for key, reps in artifact_groups.items():
                for repeat, artifacts in enumerate(reps):
                    artifact = artifacts[fold]
                    names = artifact.feature_names
                    # Neural vectors retain their saved order; model column names only check dimension.
                    matrix_key = names if feature_type=='handcrafted' else len(names)
                    if matrix_key not in matrices:
                        matrices[matrix_key] = inference.build_feature_matrix(batch, feature_type=feature_type, feature_names=names, feature_root=feature_root)
                    matrix = matrices[matrix_key][use]
                    if artifact.scaler is not None:
                        matrix = artifact.scaler.transform(matrix)
                    prediction = inference.predict_model_probability(artifact.model, matrix)
                    if not np.isfinite(prediction).all() or ((prediction<0)|(prediction>1)).any():
                        raise ValueError(f'Invalid probabilities: {key}, repeat {repeat+1}, fold {fold}')
                    sums[key][repeat,fold] += np.bincount(positions, weights=prediction, minlength=len(subjects))
        if begin == 0 or end == len(target) or (begin//batch_size)%20 == 0:
            print(f'  {end}/{len(target)} events; elapsed {time.monotonic()-started:.1f}s', flush=True)
    predictions, fold_scores = {}, {}
    for key, array in sums.items():
        all_means = array/subjects.n_coughs.to_numpy()[None,None,:]
        for fold in range(5):
            ineligible = subjects.fold.notna() & ~subjects.fold.eq(fold)
            all_means[:,fold,ineligible] = np.nan
        fold_scores[key] = all_means
        rows = []
        for means in all_means:
            pooled = pool_participants(subjects, means)
            if pooled.ID.tolist() != subjects.ID.tolist():
                raise ValueError('Participant order changed across repeats')
            rows.append(pooled.p_hat.to_numpy())
        predictions[key] = np.stack(rows)
    return (subjects, predictions, fold_scores) if include_folds else (subjects, predictions)


def process_group(keys, groups, work, *, batch_size, n_bootstrap, seed, threads, smoke=False):
    first = groups[keys[0]]['config']
    condition = keys[0].split('|')[0]
    feature = first['feature_type']
    expected = [(cohort,mode) for cohort in ['T2','T3'] for mode in inference.COUGH_MODES]
    if smoke:
        expected = [('T2','solicited')]
    paths = [work/f'{condition}_{feature}_{cohort}_{mode}.json' for cohort,mode in expected]
    def read_checkpoint(path):
        rows = json.loads(path.read_text())
        if {r['key'] for r in rows} != set(keys) or any(r.get('statistics_version') != STATISTICS_VERSION for r in rows):
            raise ValueError(f'Checkpoint model selection or statistics version changed: {path}')
        if any(r.get('bootstrap_draws') != n_bootstrap or r.get('seed') != seed for r in rows):
            raise ValueError(f'Checkpoint bootstrap settings changed: {path}')
        return rows
    if all(p.is_file() for p in paths) and not smoke:
        return [r for p in paths for r in read_checkpoint(p)]
    t1, folds = inference.load_t1_ids_and_folds(Path(first['t1_path']),Path(first['participant_folds']))
    artifacts = {}
    for key in keys:
        config = groups[key]['config']
        for field in ['dream_feature_root','tbscreen_feature_root','t1_path','participant_folds']:
            if config[field] != first[field]:
                raise ValueError(f'Inconsistent {field} in grouped models')
        artifacts[key] = [inference.load_artifacts(root) for root in groups[key]['roots']]
        for rep in artifacts[key]:
            for artifact in rep.values():
                estimator = getattr(artifact.model,'estimator',artifact.model)
                if hasattr(estimator,'get_params') and 'n_jobs' in estimator.get_params():
                    estimator.set_params(n_jobs=threads)
    print(f'LOADED {condition} {feature}: {len(keys)} model settings', flush=True)
    results = []
    for (cohort,mode), checkpoint in zip(expected,paths):
        if checkpoint.is_file() and not smoke:
            results.extend(read_checkpoint(checkpoint))
            continue
        root = Path(first['tbscreen_feature_root'] if cohort=='T3' else first['dream_feature_root'])
        source = inference.feature_table_path(root,feature,mode)
        raw = inference.read_feature_table(source)
        if raw.ID.isna().any():
            raise ValueError(f'Missing input IDs: {source}')
        target = inference.prepare_target_table(raw,cohort=cohort,cough_mode=mode,t1=t1,folds=folds,missing_rows=[])
        del raw
        if cohort == 'T2':
            missing = set(t1.ID)-set(target.ID)
            if missing:
                raise ValueError(f'{condition} {feature} {mode}: {len(missing)} T1 participants missing from feature data')
            if target.loc[target.ID.isin(set(t1.ID)), 'fold'].isna().any():
                raise ValueError('T1 participants must have assigned held-out folds')
        print(f'PREDICT {condition} {feature} {cohort} {mode}: {len(target)} events', flush=True)
        subjects, predictions, fold_scores = aggregate_model_batches(target,artifacts,feature_type=feature,feature_root=root,batch_size=batch_size,include_folds=True)
        del target
        gc.collect()
        block = []
        for key, scores in predictions.items():
            for actual_cohort in (['T1','T2'] if cohort=='T2' else ['T3']):
                use = subjects.ID.isin(set(t1.ID)).to_numpy() if actual_cohort=='T1' else np.ones(len(subjects),dtype=bool)
                subset = subjects.loc[use]
                stats = summarize_repeats(subset.y_true.to_numpy(),scores[:,use],n_bootstrap=n_bootstrap,seed=seed)
                model_stats = summarize_outer_models(subset,fold_scores[key][:,:,use])
                for row in model_stats['folds']:
                    row['model_root'] = str(groups[key]['roots'][row['repeat']-1])
                result = {'key':key,'cohort':actual_cohort,'mode':mode,'n_participants':len(subset),
                          'n_tb':int(subset.y_true.sum()),'n_non_tb':int((subset.y_true==0).sum()),
                          'n_coughs':int(subset.n_coughs.sum()),'n_assigned':int(subset.fold.notna().sum()),
                          'n_external':int(subset.fold.isna().sum()),'source_run':groups[key]['source'],
                          'statistics_version':STATISTICS_VERSION,'bootstrap_draws':n_bootstrap,'seed':seed,
                          **stats,**model_stats}
                if result['n_participants'] != result['n_assigned']+result['n_external']:
                    raise ValueError('Participant counts do not reconcile')
                block.append(result)
        if not smoke:
            checkpoint.write_text(json.dumps(block,allow_nan=False))
        results.extend(block)
        print(f'FINISHED {condition} {feature} {cohort} {mode}: {len(block)} pooled evaluations', flush=True)
    return results


def verify_workbooks(base, books, results, *, output_dir=None):
    """Check exported values against calculated metrics, including preserved blanks."""
    indexed = {(r['key'],r['cohort'],r['mode']):r for r in results}
    metrics = METRICS
    for book in books:
        workbook = openpyxl.load_workbook((output_dir or base)/book['output'],data_only=True)
        if workbook.sheetnames != ['Participant summary','Numeric summary','Fold details','Repeat details','Methods']:
            raise ValueError(f'Unexpected output sheets: {book["output"]}')
        sheet = workbook['Participant summary']
        blocks = {}
        for row in book['rows'][2:]:
            blocks.setdefault((row[2],row[3]),[]).append(row)
        if sheet.max_row != len(book['rows'])+len(blocks) or sheet.max_column != 12:
            raise ValueError('Unexpected main table dimensions')
        main_sources, position = [], 3
        for (feature,model), sources in blocks.items():
            if sheet.cell(position,1).value != f'Feature: {feature}    Model: {model}    Setting: {book["condition"]}':
                raise ValueError('Missing feature/model block identity')
            position += 1
            for source in sources:
                main_sources.append((position,source))
                position += 1
        for i, source in main_sources:
            row = [c.value for c in sheet[i]]
            if row[:2] != [source[1],source[4]]:
                raise ValueError('Source row identifiers changed')
            if not any(v is not None for v in source[5:15]):
                if any(v is not None for v in row[2:]):
                    raise ValueError('Intentionally blank result was populated')
                continue
            key = '|'.join([book['condition'],*source[1:4]])
            for m, mode in enumerate(['solicited','longitudinal']):
                r = indexed[(key,source[4],mode)]
                expected = [(r[metric+'_fold_mean'],r[metric+'_fold_sd']) for metric in metrics[:4]]
                expected.append((r['auroc_mean'],r['bootstrap_lower'],r['bootstrap_upper']))
                for actual, value in zip(row[2+5*m:7+5*m],expected):
                    parts = re.findall(r'\d+\.\d+',actual) if isinstance(actual,str) else []
                    valid = len(parts)==len(value) and all(abs(float(a)-b)<=.000500000001 for a,b in zip(parts,value))
                    if not valid:
                        raise ValueError(f'Incorrect exported summary: {book["output"]}, row {i}, {mode}')
        for row in list(workbook['Numeric summary'].values)[1:]:
            r = indexed[('|'.join(row[:4]),row[4],row[5])]
            count_keys = ['n_participants','n_tb','n_non_tb','n_coughs','n_assigned','n_external','n_repeats']
            if list(row[6:13]) != [r[k] for k in count_keys] or row[33]!=r['n_models']:
                raise ValueError('Incorrect participant/model counts')
            if not np.allclose(row[13:15],[r['bootstrap_lower'],r['bootstrap_upper']],rtol=0,atol=1e-12):
                raise ValueError('Incorrect Combined bootstrap bounds')
            for i,metric in enumerate(metrics):
                for j,suffix in enumerate(['_mean','_sd']):
                    expected, actual = r[metric+suffix],row[15+2*i+j]
                    if expected is None:
                        valid = actual is None
                    else:
                        valid = actual is not None and np.isclose(actual,expected,rtol=0,atol=1e-12)
                    if not valid:
                        raise ValueError(f'Incorrect numeric {metric}{suffix}: {book["output"]}')
                if not np.allclose(row[34+2*i:36+2*i],[r[metric+'_fold_mean'],r[metric+'_fold_sd']],rtol=0,atol=1e-12):
                    raise ValueError(f'Incorrect outer-model summary: {metric}')
        fold_seen = set()
        for row in list(workbook['Fold details'].values)[1:]:
            key = ('|'.join(row[:4]),row[4],row[5])
            r = indexed[key]
            identity = (*key,row[6],row[7])
            if identity in fold_seen or row[6] not in range(1,r['n_repeats']+1) or row[7] not in range(5):
                raise ValueError('Duplicate or invalid fold detail')
            fold_seen.add(identity)
            f = r['folds'][(row[6]-1)*5+row[7]]
            expected = [f[k] for k in ['n_participants','n_tb','n_non_tb','n_coughs','n_assigned','n_external',*metrics,'tp','fp','tn','fn']]
            if not np.allclose(row[8:27],expected,rtol=0,atol=1e-12) or row[27]!=f['model_root']:
                raise ValueError('Incorrect fold metric or saved model identity')
        seen = set()
        for row in list(workbook['Repeat details'].values)[1:]:
            key = ('|'.join(row[:4]),row[4],row[5])
            r = indexed[key]
            identity = (*key,row[6])
            if identity in seen or row[6] not in range(1,r['n_repeats']+1):
                raise ValueError('Duplicate or invalid repeat detail')
            seen.add(identity)
            rep = r['repeats'][row[6]-1]
            expected = [rep[m] for m in metrics]+[rep[m] for m in ['delong_lower','delong_upper','tp','fp','tn','fn']]
            if not np.allclose(row[7:],expected,rtol=0,atol=1e-12):
                raise ValueError('Incorrect exported repeat detail')
        wanted = {('|'.join([book['condition'],*r[1:4]]),r[4],mode)
                  for r in active_rows(book['rows']) for mode in ['solicited','longitudinal']}
        if len(seen)!=sum(indexed[key]['n_repeats'] for key in wanted):
            raise ValueError('Missing repeat details')
        if len(fold_seen)!=sum(indexed[key]['n_models'] for key in wanted):
            raise ValueError('Missing fold details')
        for sheet in workbook:
            if any(cell.data_type=='e' for row in sheet for cell in row):
                raise ValueError(f'Excel error in {book["output"]}, {sheet.title}')
        workbook.close()
        if hashlib.sha256((base/book['input']).read_bytes()).hexdigest()!=book['sha256']:
            raise ValueError('Original workbook changed')
        print(f'VERIFIED {book["output"]}: exported values, preserved blanks, original SHA-256',flush=True)


def export_workbooks(output_dir, books, results, *, bootstrap, seed):
    """Write five summary tabs with the calculated values available without Excel."""
    id_headers = ['Condition', 'Training task', 'Feature', 'Model', 'Cohort', 'Test cough mode']
    count_fields = ['n_participants', 'n_tb', 'n_non_tb', 'n_coughs', 'n_assigned', 'n_external', 'n_repeats']
    count_headers = ['N participants', 'N TB', 'N non-TB', 'N coughs', 'N assigned fold', 'N external', 'N repeats']
    metric_headers = ['AUC', 'Sensitivity (0.5)', 'Specificity (0.5)', 'Sensitivity at ≥70% specificity',
                      'Accuracy (0.5)', 'F1 (0.5)', 'AUPRC', 'Threshold for ≥70% specificity',
                      'Achieved specificity']
    confusion = ['TP (0.5)', 'FP (0.5)', 'TN (0.5)', 'FN (0.5)']
    summary_headers = [*metric_headers[:4], 'Combined AUC (95% CI)']
    indexed = {(row['key'], row['cohort'], row['mode']): row for row in results}

    for book in books:
        wb = openpyxl.Workbook()
        main_sheet = wb.active
        main_sheet.title = 'Participant summary'
        numeric = wb.create_sheet('Numeric summary')
        folds = wb.create_sheet('Fold details')
        repeats = wb.create_sheet('Repeat details')
        methods = wb.create_sheet('Methods')
        main_sheet.append([None, None, 'Solicited', None, None, None, None, 'Longitudinal'])
        main_sheet.merge_cells('C1:G1')
        main_sheet.merge_cells('H1:L1')
        main_sheet.append(['Training data', 'Test set', *summary_headers, *summary_headers])
        numeric.append([*id_headers, *count_headers, 'Combined AUC bootstrap 95% CI lower',
                        'Combined AUC bootstrap 95% CI upper',
                        *[f'{name} {stat}' for name in metric_headers for stat in ('Pooled mean', 'Repeat SD')],
                        'N outer models',
                        *[f'{name} {stat}' for name in metric_headers for stat in ('Outer-model mean', 'Outer-model SD')]])
        folds.append([*id_headers, 'Repeat', 'Outer fold (0–4)', *count_headers[:-1],
                      *metric_headers, *confusion, 'Saved model root'])
        repeats.append([*id_headers, 'Repeat', *metric_headers, 'AUC DeLong CI lower (supplement)',
                        'AUC DeLong CI upper (supplement)', *confusion])
        provenance = {}
        blocks = {}
        for source in book['rows'][2:]:
            blocks.setdefault((source[2], source[3]), []).append(source)

        for (feature, model), sources in blocks.items():
            main_sheet.append([f'Feature: {feature}    Model: {model}    Setting: {book["condition"]}'])
            header = main_sheet.max_row
            main_sheet.merge_cells(start_row=header, start_column=1, end_row=header, end_column=12)
            main_sheet.cell(header, 1).font = Font(bold=True)
            for source in sources:
                summary = [source[1], source[4]]
                if any(value is not None for value in source[5:15]):
                    key = '|'.join([book['condition'], *source[1:4]])
                    for mode in inference.COUGH_MODES:
                        result = indexed[key, source[4], mode]
                        provenance[key] = result['source_run']
                        ids = [*key.split('|'), result['cohort'], mode]
                        numeric.append([*ids, *[result[field] for field in count_fields],
                                        result['bootstrap_lower'], result['bootstrap_upper'],
                                        *[result[f'{metric}_{stat}'] for metric in METRICS for stat in ('mean', 'sd')],
                                        result['n_models'],
                                        *[result[f'{metric}_fold_{stat}'] for metric in METRICS for stat in ('mean', 'sd')]])
                        for fold in result['folds']:
                            fields = [*count_fields[:-1], *METRICS, 'tp', 'fp', 'tn', 'fn', 'model_root']
                            folds.append([*ids, fold['repeat'], fold['fold'], *[fold[field] for field in fields]])
                        for repeat in result['repeats']:
                            fields = [*METRICS, 'delong_lower', 'delong_upper', 'tp', 'fp', 'tn', 'fn']
                            repeats.append([*ids, repeat['repeat'], *[repeat[field] for field in fields]])
                        for metric in METRICS[:4]:
                            summary.append(f'{result[metric + "_fold_mean"]:.3f} ± {result[metric + "_fold_sd"]:.3f}')
                        summary.append(
                            f'{result["auroc_mean"]:.3f} ({result["bootstrap_lower"]:.3f}–{result["bootstrap_upper"]:.3f})'
                        )
                main_sheet.append(summary)

        method_rows = [
            ('Statistical item', 'Definition'),
            ('Analysis unit', 'Mean cough probabilities within each participant and outer model.'),
            ('Outer-model summary', 'Mean and sample SD across 5 outer models or 25 models for 5 longitudinal replicates.'),
            ('Assigned participant', 'Use the participant’s assigned held-out outer model.'),
            ('Unassigned participant', 'Combine the five outer-model probabilities within the replicate.'),
            ('Combined AUC', 'Pool participant scores per replicate and average the replicate AUCs.'),
            ('AUC 95% CI', f'{bootstrap} stratified participant bootstrap draws with paired replicates and seed {seed}.'),
            ('Classification threshold', '0.5. The ROC-derived sensitivity uses a specificity of at least 70%.'),
            ('Supplementary DeLong CI', 'Repeat details retain the DeLong interval for each pooled replicate.'),
            ('Original event workbook', book['input']),
            ('Original event workbook SHA-256', book['sha256']),
            ('Model setting', 'Source inference run'),
            *provenance.items(),
        ]
        for row in method_rows:
            methods.append(row)
        for sheet in wb:
            header_row = 2 if sheet is main_sheet else 1
            sheet.freeze_panes = f'A{header_row + 1}'
            for cell in sheet[header_row]:
                cell.fill = PatternFill('solid', fgColor='E8EDF2')
                cell.font = Font(bold=True)
            for column in range(1, sheet.max_column + 1):
                letter = openpyxl.utils.get_column_letter(column)
                sheet.column_dimensions[letter].width = 23
        methods.column_dimensions['A'].width = 48
        methods.column_dimensions['B'].width = 100
        wb.save(output_dir / book['output'])
        wb.close()


def verify_previous_combined(base, books, results):
    """Require pooled results and bootstrap bounds to agree before overwriting prior outputs."""
    indexed = {(r['key'],r['cohort'],r['mode']):r for r in results}
    checked = set()
    for book in books:
        path = base/book['output']
        if not path.is_file():
            raise FileNotFoundError(f'Previous participant workbook required for Combined comparison: {path}')
        workbook = openpyxl.load_workbook(path,data_only=True)
        wanted = {('|'.join([book['condition'],*r[1:4]]),r[4],mode)
                  for r in active_rows(book['rows']) for mode in ['solicited','longitudinal']}
        matched = set()
        for row in list(workbook['Numeric summary'].values)[1:]:
            key = ('|'.join(row[:4]),row[4],row[5])
            if key not in wanted:
                continue
            r = indexed[key]
            for old,field in zip([row[13],row[14],row[15]],['bootstrap_lower','bootstrap_upper','auroc_mean']):
                if old is None or not np.isclose(old,r[field],rtol=0,atol=1e-12):
                    raise ValueError(f'Previous Combined result differs: {key}, {field}: {old} vs {r[field]}')
            matched.add(key)
        workbook.close()
        if matched != wanted:
            raise ValueError(f'Missing previous Combined comparison rows: {book["output"]}')
        checked.update(matched)
    print(f'VERIFIED previous Combined AUC and CI: {len(checked)} evaluations, absolute tolerance 1e-12',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setting-root',type=Path,default=ROOT/'7.TB classification/tb_non_tb_classification_class_weight_balanced')
    parser.add_argument('--work-dir',type=Path)
    parser.add_argument('--output-dir',type=Path,help='Export to a new directory instead of updating prior participant workbooks')
    parser.add_argument('--batch-size',type=int,default=4096)
    parser.add_argument('--bootstrap',type=int,default=10000)
    parser.add_argument('--seed',type=int,default=76)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--json-only',action='store_true',help='Write participant statistics to results.json without exporting Excel workbooks')
    parser.add_argument('--keep-work',action='store_true',help='Keep marked scratch directory for visual review; remove it after verification')
    args = parser.parse_args()
    if min(args.batch_size,args.threads)<1 or args.bootstrap<2:
        parser.error('Batch size/threads must be positive; bootstrap must be at least 2')
    if args.output_dir and args.output_dir.exists():
        parser.error('--output-dir must be a new directory')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    base = args.setting_root.resolve()
    books,groups = discover_sources(base)
    print(f'PREFLIGHT: {len(groups)} model settings; {sum(len(g["roots"])*5 for g in groups.values())} saved fold models; input rows matched',flush=True)
    work = args.work_dir.resolve() if args.work_dir else Path(tempfile.mkdtemp(prefix='tb-participant-'))
    work.mkdir(parents=True,exist_ok=True)
    marker = work/'.participant_recalculation'
    identity = json.dumps({'statistics_version':STATISTICS_VERSION,'books':[(b['input'],b['sha256']) for b in books], 'bootstrap':args.bootstrap,'seed':args.seed},sort_keys=True)
    if marker.exists():
        if marker.read_text()!=identity:
            raise ValueError('Checkpoint inputs or statistical parameters changed')
    elif any(work.iterdir()):
        raise ValueError('Work directory must be empty or belong to this calculation')
    else:
        marker.write_text(identity)
    if args.smoke:
        key = next(k for k in groups if k.startswith('original|solicited_tb_non_tb_8|Handcrafted|LightGBM'))
        result = process_group([key],groups,work,batch_size=args.batch_size,n_bootstrap=args.bootstrap,seed=args.seed,threads=args.threads,smoke=True)
        print('SMOKE RESULTS',json.dumps(result,allow_nan=False),flush=True)
        shutil.rmtree(work)
        return
    results = []
    for condition in ['original','FNN','U-Net']:
        for feature in ['handcrafted','wav2vec','hubert','whisper']:
            keys = [k for k,g in groups.items() if k.split('|')[0]==condition and g['config']['feature_type']==feature]
            results.extend(process_group(keys,groups,work,batch_size=args.batch_size,n_bootstrap=args.bootstrap,seed=args.seed,threads=args.threads))
            gc.collect()
    if len(results)!=len(groups)*6:
        raise ValueError('Missing pooled evaluations')
    for book in books:
        if hashlib.sha256((base/book['input']).read_bytes()).hexdigest()!=book['sha256']:
            raise ValueError('Original workbook changed during analysis')
    payload = work/'results.json'
    payload.write_text(json.dumps({'base':str(base),'books':books,'results':results,'bootstrap':args.bootstrap,'seed':args.seed},allow_nan=False))
    if args.json_only:
        print(f'Participant metrics written to {payload}',flush=True)
        return
    if args.output_dir is None:
        verify_previous_combined(base,books,results)
    export_workbooks(work,books,results,bootstrap=args.bootstrap,seed=args.seed)
    verify_workbooks(base,books,results,output_dir=work)
    install_root = args.output_dir.resolve() if args.output_dir else base
    archive = (install_root if args.output_dir else
               base/'participant_level_statistics'/datetime.now().strftime('%Y%m%d_%H%M%S'))
    archive.mkdir(parents=True,exist_ok=False)
    shutil.copy2(payload,archive/'metrics.json')
    previous_check = ('Previous Combined AUC and CI matched within 1e-12. '
                      if args.output_dir is None else '')
    (archive/'run.log').write_text(f'Statistics version: {STATISTICS_VERSION}\nBootstrap draws: {args.bootstrap}; seed: {args.seed}\n'
                                 f'Model settings: {len(groups)}; evaluation blocks: {len(results)}\n'
                                 f'{previous_check}All staged workbooks verified before export.\n')
    for book in books:
        shutil.copy2(work/book['output'],install_root/book['output'])
    verify_workbooks(base,books,results,output_dir=install_root)
    print(f'COMPLETE: four participant-level workbooks exported to {install_root}',flush=True)
    # Only this marked scratch directory is removed, never source models/features.
    if not args.keep_work:
        shutil.rmtree(work)
    else:
        print(f'REVIEW SCRATCH: {work}',flush=True)


if __name__ == '__main__':
    main()
