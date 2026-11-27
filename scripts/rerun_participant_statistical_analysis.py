#!/usr/bin/env python3
"""Recompute the existing TB rank analyses from full-precision participant AUCs.

Write analysis workbooks and their JSON/CSV sources to a separate output directory.
"""

import argparse
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.evaluation.participant_rank_tests import friedman_permutation, wilcoxon_permutation
from src.evaluation.tb_auc_wilcoxon import (
    ComparisonSpec, analyze_auc_conditions, apply_bh_fdr, _interpretation,
)
from src.evaluation.tb_fused_feature_rank_analysis import (
    FEATURE_CONDITIONS, FUSION_FEATURE_MAP, FUSION_DELTA_PAIRS,
)

FEATURES = ['Handcrafted', 'HuBERT', 'Wav2vec', 'Whisper']
MODELS = ['LightGBM', 'SVM', 'Logistic Regression', 'MLP']
SHEETS = ['Wil_so_T1_cis', 'Wil_lo_T1_cis', 'Wil_so_T1_trans', 'Wil_lo_T1_tran',
          'Wil_so_T3_cis', 'Wil_lo_T3_cis', 'Wil_so_T3_trans', 'Wil_lo_T3_trans']


def source_files(root):
    base = root / 'tb_non_tb_classification_class_weight_balanced'
    paths = {
        'baseline': base / 'metrics_summary_participant_level.xlsx',
        'longitudinal_sizes': base / 'metrics_lo_summary_participant_level.xlsx',
        'ori_FNN': base / 'metrics_summary_FNN_participant_level.xlsx',
        'ori_U-Net': base / 'metrics_summary_U-Net_participant_level.xlsx',
    }
    for label in ['bandpass', 'eq', 'gain', 'noise', 'pitch', 'shift', 'speed']:
        paths[label] = root / f'tb_non_tb_classification_class_weight_balanced_{label}_train_augmented/metrics_summary_participant_level.xlsx'
    for label in ['FNN_denoised', 'UNet_denoised', 'clinical_full', 'clinical_external', 'fused']:
        paths[label] = root / f'tb_non_tb_classification_class_weight_balanced_{label}/metrics_summary_participant_level.xlsx'
    return paths


def clean(value):
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def table(df):
    return clean([list(df.columns), *df.itertuples(index=False, name=None)])


def validate_numeric_headers(headers):
    expected = {
        1: ('Training task',), 2: ('Feature',), 3: ('Model',),
        4: ('Cohort',), 5: ('Test cough mode',), 12: ('N repeats',),
        13: ('AUC bootstrap\n95% CI lower', 'Combined AUC bootstrap\n95% CI lower'),
        14: ('AUC bootstrap\n95% CI upper', 'Combined AUC bootstrap\n95% CI upper'),
        15: ('AUC\nEstimate / repeat mean', 'AUC\nPooled estimate / repeat mean'),
    }
    for index, name in [(17, 'Sensitivity (0.5)'), (19, 'Specificity (0.5)'),
                        (21, 'Sensitivity at ≥70% specificity')]:
        expected[index] = (name + '\nEstimate / repeat mean', name + '\nPooled estimate / repeat mean')
    if len(headers) not in (33, 52) or any(headers[i] not in names for i, names in expected.items()):
        raise ValueError('Unsupported Numeric summary schema: expected pooled AUC/CI and metric columns in the original positions')


def load_sources(inputs_root):
    sources = {}
    manifest = []
    for label, path in source_files(inputs_root).items():
        if not path.is_file():
            raise FileNotFoundError(path)
        w = load_workbook(path, read_only=True, data_only=True)
        records = {}
        rows = w['Numeric summary'].iter_rows(values_only=True)
        headers = next(rows)
        validate_numeric_headers(headers)
        for r in rows:
            key = tuple(r[1:6])
            if key in records:
                raise ValueError(f'Duplicate metric key: {label}: {key}')
            if not all(isinstance(r[i], (int, float)) and np.isfinite(r[i]) and 0 <= r[i] <= 1
                       for i in [13, 14, 15]):
                raise ValueError(f'Invalid AUC or CI: {label}: {key}')
            records[key] = list(r)
        sources[label] = records
        manifest.append({'source': label, 'path': str(path), 'numeric_rows': len(records),
                         'numeric_columns': len(headers), 'auc_field': headers[15],
                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        w.close()
    return sources, manifest


def condition(condition_name):
    words = condition_name.removeprefix('Wil_').split('_')
    training, cohort, transfer = words
    task = ('solicited' if training == 'so' else 'longitudinal') + '_tb_non_tb_8'
    mode = ('solicited' if training == 'so' else 'longitudinal')
    if transfer in ['trans', 'tran']:
        mode = 'longitudinal' if mode == 'solicited' else 'solicited'
    return task, cohort, mode


def metric(sources, label, condition_name, feature, model):
    task, cohort, mode = condition(condition_name)
    return sources[label][(task, feature, model, cohort, mode)]


def auc_text(r):
    return f'{r[15]:.3f} (95% CI {r[13]:.3f}–{r[14]:.3f})'


def methods(family):
    return [['Item', 'Definition'],
            ['Analysis', family],
            ['AUC input', 'Full-precision AUC estimate / repeat mean from Numeric summary in participant-level workbooks.'],
            ['Solicited training', 'Single participant-level AUC after pooling held-out folds.'],
            ['Longitudinal training', 'Mean of participant-level pooled AUCs across five repeats.'],
            ['CI', 'Participant bootstrap 95% CI; intervals are displayed, not entered into rank tests.'],
            ['Wilcoxon', 'Two-sided exact sign permutations; average ranks for ties; discard zero differences; round differences to 12 decimal places. All-zero differences: W=0, p=1.'],
            ['Friedman', 'Tie-corrected Friedman statistic; exact within-block label permutations when reduced space <=200000; otherwise 999999 permutations, seed 76.'],
            ['Permutation reduction', 'Fix one block by simultaneous column relabelling; permutation statistic is invariant. Tied-rank permutation multiplicities are retained.'],
            ['Monte Carlo p', '(extreme permutations + 1) / (999999 + 1); MC standard error retained.'],
            ['BH-FDR families', 'Main Wilcoxon: 26 tests. Each comparator: its 8 or 4 tests. Basic Friedman: 16 tests. Fused Friedman: 8 tests. Size Friedman: 4 tests. Pairwise post hoc: within each panel.'],
            ['Interpretation boundary', 'Exploratory comparisons across feature/model blocks evaluated on shared participants. Blocks may be dependent; these tests do not establish independent population-level superiority.'],
            ['SciPy', __import__('scipy').__version__],
            ['Wilcoxon reference', 'https://docs.scipy.org/doc/scipy-1.13.1/reference/generated/scipy.stats.wilcoxon.html'],
            ['Friedman reference', 'https://docs.scipy.org/doc/scipy-1.13.1/reference/generated/scipy.stats.friedmanchisquare.html'],
            ['Permutation reference', 'https://docs.scipy.org/doc/scipy-1.13.1/reference/generated/scipy.stats.permutation_test.html']]


class Outputs:
    def __init__(self, stage):
        self.stage = stage
        self.books = []
        self.files = []

    def book(self, relative, sheets, family, add_methods=True):
        if add_methods:
            sheets = {**sheets, 'Methods': methods(family)}
        self.books.append({'relative': str(relative), 'sheets': [
            {'name': name, 'values': clean(rows)} for name, rows in sheets.items()]})
        self.files.append(str(relative))

    def csv(self, relative, df):
        path = self.stage / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding='utf-8-sig', sep='\t' if path.suffix == '.tsv' else ',')
        self.files.append(str(relative))


def ready_table(sources, label, sheet):
    task, cohort, mode = condition(sheet)
    records = [r for (t, f, m, c, cm), r in sources[label].items() if (t, c, cm) == (task, cohort, mode)]
    if not records:
        return None
    rows = [[None] * 5 + [mode] + [None] * 7,
            ['setting', 'type/size', 'Feature', 'Model', 'Test set',
             'AUC estimate / repeat mean (full precision)',
             'Sensitivity (0.5): estimate / repeat mean', 'Specificity (0.5): estimate / repeat mean',
             'Sensitivity at ≥70% specificity: estimate / repeat mean',
             'Combined ROC-AUC (95% participant bootstrap CI)', 'AUC bootstrap CI lower',
             'AUC bootstrap CI upper', 'N repeats']]
    for r in records:
        rows.append([label, *r[1:5], r[15], r[17], r[19], r[21], auc_text(r), r[13], r[14], r[12]])
    return rows


def run_wilcoxon(sources, output, templates_dir):
    all_summaries = []
    for spec_path in sorted(templates_dir.rglob('*_comparison_spec.csv')):
        spec_df = pd.read_csv(spec_path)
        specs = [ComparisonSpec(**{k: getattr(r, k) for k in
                 ['comparison_id', 'analysis_group', 'comparison_label', 'left_condition', 'right_condition']})
                 for r in spec_df.itertuples(index=False)]
        relative = spec_path.relative_to(templates_dir)
        prefix = str(relative).removesuffix('_comparison_spec.csv')
        old_pairs = pd.read_csv(templates_dir / (prefix + '_paired_values.csv'))
        label = 'baseline' if len(relative.parts) == 1 else relative.parts[1].replace('ori→', 'ori_')
        vectors = {}
        for spec in specs:
            pair_rows = old_pairs[old_pairs.comparison_id == spec.comparison_id]
            for side in ['left', 'right']:
                name = getattr(spec, side + '_condition')
                source = label if side == 'left' else 'baseline'
                cond = name if label == 'baseline' else name.split('_Wil_', 1)[1]
                if label == 'baseline':
                    source = 'baseline'
                values = []
                for row in pair_rows.itertuples(index=False):
                    f = row.feature
                    if source.startswith('clinical'):
                        f = {'Handcrafted': 'handcrafted_clinical', 'HuBERT': 'hubert_clinical',
                             'Wav2vec': 'wav2vec_clinical', 'Whisper': 'whisper_clinical'}[f]
                    values.append(metric(sources, source, cond, f, row.model)[15])
                index = pd.MultiIndex.from_frame(pair_rows[['feature', 'model']])
                series = pd.Series(values, index=index, dtype=float)
                if name in vectors and not series.equals(vectors[name]):
                    raise ValueError(f'Inconsistent paired vector {name}')
                vectors[name] = series
        summary, paired, comparison = analyze_auc_conditions(vectors, comparison_specs=specs)
        for i, spec in enumerate(specs):
            data = paired[paired.comparison_id == spec.comparison_id]
            result = wilcoxon_permutation(data.left_AUROC.to_numpy() - data.right_AUROC.to_numpy())
            summary.loc[i, 'wilcoxon_statistic'] = result['statistic']
            summary.loc[i, 'p_value_two_sided'] = result['p_value']
            summary.loc[i, 'p_value_method'] = result['method']
            summary.loc[i, 'n_nonzero_differences'] = result['n_nonzero']
            summary.loc[i, 'n_sign_permutations'] = result['n_permutations']
        summary['BH_FDR_q_value'] = apply_bh_fdr(summary.p_value_two_sided)
        summary['brief_interpretation'] = [_interpretation(spec, row.median_delta_AUROC, row.BH_FDR_q_value, .05)
                                           for spec, row in zip(specs, summary.itertuples(index=False))]
        for suffix, df in [('summary', summary), ('paired_values', paired), ('comparison_spec', comparison)]:
            output.csv(prefix + '_' + suffix + '.csv', df)
        output.book(prefix + '.xlsx', {'Wilcoxon_summary': table(summary), 'Paired_values': table(paired),
                    'Comparison_spec': table(comparison)}, 'Paired Wilcoxon ' + label)
        summary.insert(0, 'source_folder', 'main' if label == 'baseline' else relative.parts[1])
        all_summaries.append(summary)
        print('Wilcoxon', label, len(summary), flush=True)
    return pd.concat(all_summaries, ignore_index=True)


def pairwise(wide, family):
    rows = []
    for left, right in combinations(wide.columns, 2):
        diff = wide[left].to_numpy() - wide[right].to_numpy()
        res = wilcoxon_permutation(diff)
        rows.append({'panel': family, 'comparison': f'{left} vs {right}', 'mean_delta_AUC': float(diff.mean()),
                     'median_delta_AUC': float(np.median(diff)), 'wilcoxon_statistic': res['statistic'],
                     'p_value_two_sided': res['p_value'], 'n_nonzero': res['n_nonzero'],
                     'method': res['method']})
    df = pd.DataFrame(rows)
    df['BH_FDR_q_value'] = apply_bh_fdr(df.p_value_two_sided)
    return df


def report_panel(wide, result, posthoc):
    ranks = wide.rank(axis=1, ascending=False, method='average')
    summary = pd.DataFrame({'setting': wide.columns, 'Mean AUC': wide.mean().values,
                           'Median AUC': wide.median().values, 'Mean rank': ranks.mean().values})
    summary['Rank'] = summary['Mean rank'].rank(method='min').astype(int)
    summary = summary.sort_values(['Mean rank', 'Median AUC'], ascending=[True, False])
    rows = [['1. Friedman overall comparison'], [], ['Rank', 'setting', 'Mean AUC', 'Median AUC', 'Mean rank']]
    rows += summary[['Rank', 'setting', 'Mean AUC', 'Median AUC', 'Mean rank']].values.tolist()
    rows += [[], ['Friedman statistic', result['statistic']], ['Permutation p', result['p_value']],
             ['BH-FDR q (overall)', result['BH_FDR_q_value']], ["Kendall's W", result['kendall_w']],
             ['Permutation method', result['method']], ['Permutation count', result['n_permutations']],
             ['Monte Carlo SE', result['mc_standard_error']], ['Chi-square p (reference only)', result['asymptotic_p_value']],
             [], ['2. Pairwise Wilcoxon comparisons (exact sign permutations)'], [],
             ['Comparison', 'Mean ΔAUC', 'Median ΔAUC', 'Wilcoxon p, two-sided', 'BH-FDR q (within panel)']]
    rows += posthoc[['comparison', 'mean_delta_AUC', 'median_delta_AUC', 'p_value_two_sided', 'BH_FDR_q_value']].values.tolist()
    return clean(rows)


def run_friedman(sources, output, longitudinal_sizes_path):
    overall_audit = []
    baseline_matrices, long, ranked, summaries = {}, [], [], []
    for cohort in ['T1', 'T3']:
        for train in ['so', 'lo']:
            for transfer in ['cis', 'trans']:
                name = f'{cohort}_{train}_{transfer}';cond = f'{train}_{cohort}_{transfer}'
                wide = pd.DataFrame([[metric(sources, 'baseline', cond, f, m)[15] for f in FEATURES]
                                     for m in MODELS], index=MODELS, columns=FEATURES)
                baseline_matrices[name] = [['Model', *FEATURES], *[[m, *wide.loc[m]] for m in MODELS]]
                for m in MODELS:
                    for f in FEATURES:
                        long.append({'sheet': name, 'model': m, 'feature_family': f, 'auc': wide.loc[m, f],
                                     'auc_ci_text': auc_text(metric(sources, 'baseline', cond, f, m))})
                for comparison, block, matrix in [('feature_family', 'model', wide), ('model', 'feature_family', wide.T)]:
                    res = friedman_permutation(matrix.to_numpy())
                    ranks = matrix.rank(axis=1, ascending=False, method='average')
                    row = {'sheet': name, 'comparison': comparison, 'block_unit': block, 'n_blocks': len(matrix),
                           'n_groups': len(matrix.columns), 'df': len(matrix.columns)-1, 'friedman_chi2': res['statistic'],
                           **res, 'rank_direction': '1 = highest AUC'}
                    row.update({'mean_rank_' + col: ranks[col].mean() for col in matrix.columns})
                    summaries.append(row)
                    for b, r in ranks.iterrows():ranked.append({'sheet': name, 'comparison': comparison, 'block': b,
                                                               **{'rank_' + c: v for c, v in r.items()}})
    basic = pd.DataFrame(summaries);basic['BH_FDR_q_value'] = apply_bh_fdr(basic.p_value)
    output.book('friedman.xlsx', baseline_matrices, 'Baseline Friedman matrices; cells retain full precision')
    output.book('friedman_results.xlsx', {'summary': table(basic), 'long_values': table(pd.DataFrame(long)),
                'rank_by_block': table(pd.DataFrame(ranked))}, 'Baseline Friedman: 16 overall comparisons')
    overall_audit.extend(basic.assign(family='baseline').to_dict('records'))

    fused_wide = {};fused_summary=[];fused_long=[];fused_deltas=[];fused_overall=[]
    inverse = {v:k for k,v in FUSION_FEATURE_MAP.items()}
    for sheet in SHEETS:
        wide = pd.DataFrame(index=MODELS, columns=FEATURE_CONDITIONS, dtype=float)
        for m in MODELS:
            for f in FEATURE_CONDITIONS:
                label = 'fused' if f in inverse else 'baseline'
                r = metric(sources, label, sheet, inverse.get(f, f), m)
                wide.loc[m,f] = r[15]
                fused_long.append({'sheet': sheet, 'model': m, 'feature_condition': f,
                                   'AUROC': r[15], 'auc_ci_text': auc_text(r)})
        fused_wide[sheet]=wide;ranks=wide.rank(axis=1,ascending=False,method='average')
        for f in FEATURE_CONDITIONS:
            v=wide[f];rs=ranks[f]
            fused_summary.append({'sheet':sheet,'feature_condition':f,'n_classifier_blocks':4,'mean_AUROC':v.mean(),
                                  'median_AUROC':v.median(),'SD_AUROC':v.std(),'min_AUROC':v.min(),'max_AUROC':v.max(),
                                  'mean_rank':rs.mean(),'median_rank':rs.median(),
                                  'rank_position_by_mean_rank':ranks.mean().rank(method='min')[f],
                                  'best_rank_count':int((rs==1).sum()),'rank_note':'1 = highest AUROC within classifier block'})
        for group,left,right in FUSION_DELTA_PAIRS:
            d=wide[left]-wide[right];q1,q3=np.percentile(d,[25,75])
            fused_deltas.append({'sheet':sheet,'comparison_group':group,'comparison':f'{left} vs {right}',
                                 'left_condition':left,'right_condition':right,'delta_definition':'left_condition - right_condition',
                                 'n_classifier_blocks':4,'left_mean_AUROC':wide[left].mean(),'right_mean_AUROC':wide[right].mean(),
                                 'mean_delta_AUROC':d.mean(),'median_delta_AUROC':d.median(),'IQR_delta_AUROC':q3-q1,
                                 'delta_Q1_AUROC':q1,'delta_Q3_AUROC':q3,'positive_count':int((d>0).sum()),
                                 'negative_count':int((d<0).sum()),'zero_count':int((d==0).sum())})
        res=friedman_permutation(wide.to_numpy())
        fused_overall.append({'sheet':sheet,'comparison':'feature_condition','block':'classifier_model',
                              'n_blocks':4,'n_conditions':7,'friedman_statistic':res['statistic'],**res})
        print('Friedman fused',sheet,res['p_value'],flush=True)
    fused=pd.DataFrame(fused_overall);fused['BH_FDR_q_value']=apply_bh_fdr(fused.p_value)
    fused_values=pd.DataFrame(fused_long)
    fused_values['rank_within_model']=fused_values.groupby(['sheet','model']).AUROC.rank(ascending=False,method='average')
    posthoc={sheet:pairwise(wide,sheet) for sheet,wide in fused_wide.items()}
    panels={sheet:report_panel(fused_wide[sheet],res,posthoc[sheet]) for sheet,res in zip(SHEETS,fused.to_dict('records'))}
    output.book('aug:denoise:fusion/fused_feature_rank_friedman_results.xlsx',
                {'descriptive_rank_summary':table(pd.DataFrame(fused_summary)), 'descriptive_deltas':table(pd.DataFrame(fused_deltas)),
                 'friedman':table(fused),'long_values':table(fused_values),'pairwise_wilcoxon':table(pd.concat(posthoc.values()))},'Fused feature ranking')
    matrices={'Sheet1':table(fused_values)}
    matrices.update({sheet:[['Model',*wide.columns],*[[m,*wide.loc[m]] for m in wide.index]] for sheet,wide in fused_wide.items()})
    output.book('aug:denoise:fusion/fused/friedman.xlsx',matrices,'Fused feature matrices; full precision')
    output.book('aug:denoise:fusion/fused/friedman_feature_report.xlsx',panels,'Fused Friedman and pairwise comparisons')
    overall_audit.extend(fused.assign(family='fused').to_dict('records'))

    sizes=sorted({int(k[0].split('_')[-1]) for k in sources['longitudinal_sizes']})
    size_wide={};size_results=[]
    for name,cohort,mode in [('T1_WC','T1','longitudinal'),('T1_CC','T1','solicited'),
                             ('T3_WC','T3','longitudinal'),('T3_CC','T3','solicited')]:
        keys=[(f,m) for f in ['Handcrafted','Wav2vec','HuBERT','Whisper'] for m in MODELS]
        wide=pd.DataFrame([[sources['longitudinal_sizes'][(f'longitudinal_tb_non_tb_{size}',f,m,cohort,mode)][15]
                            for size in sizes] for f,m in keys],columns=[f'lo_{x}' for x in sizes],
                          index=pd.MultiIndex.from_tuples(keys,names=['Feature','Model']))
        size_wide[name]=wide;res=friedman_permutation(wide.to_numpy())
        size_results.append({'sheet':name,**res,'n_blocks':16,'n_conditions':len(sizes)})
        print('Friedman sizes',name,res['p_value'],flush=True)
    size_df=pd.DataFrame(size_results);size_df['BH_FDR_q_value']=apply_bh_fdr(size_df.p_value)
    w=load_workbook(longitudinal_sizes_path,read_only=True,data_only=True)
    size_matrices={'Sheet1':list(w['Participant summary'].values)};w.close()
    size_matrices.update({name:table(wide.reset_index()) for name,wide in size_wide.items()})
    output.book('longitudinal_friedman/friedman.xlsx',size_matrices,'Training-size matrices; full precision')
    size_posthoc={name:pairwise(wide,name) for name,wide in size_wide.items()}
    size_panels={name:report_panel(size_wide[name],res,size_posthoc[name])
                 for name,res in zip(size_wide,size_df.to_dict('records'))}
    size_panels['Overall_summary']=table(size_df)
    output.book('longitudinal_friedman/friedman_size_report.xlsx',size_panels,'Training-size Friedman and pairwise comparisons')
    overall_audit.extend(size_df.assign(family='training_size').to_dict('records'))
    return pd.DataFrame(overall_audit), pd.concat([*posthoc.values(),*size_posthoc.values()],ignore_index=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs-root', type=Path, required=True, help='Root of trained-run metric workbooks.')
    parser.add_argument('--templates-dir', type=Path, required=True, help='Existing statistical specifications and pairing templates.')
    parser.add_argument('--stage-dir', type=Path, required=True, help='New or empty results directory.')
    args = parser.parse_args()
    stage = args.stage_dir.resolve()
    templates_dir = args.templates_dir.resolve()
    if not templates_dir.is_dir() or not any(templates_dir.rglob('*_comparison_spec.csv')):
        parser.error('--templates-dir must contain the original comparison specifications')
    if stage.exists() and (not stage.is_dir() or any(stage.iterdir())):
        parser.error('--stage-dir must be a new or empty directory')
    sources, manifest = load_sources(args.inputs_root)
    stage.mkdir(parents=True, exist_ok=True)
    out = Outputs(stage)
    (stage/'source_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    wilcoxon=run_wilcoxon(sources,out,templates_dir)
    for path in sorted(templates_dir.rglob('wilcoxon_*_metrics_summary.xlsx')):
        if '备份' in path.parts:continue
        label=path.name.removeprefix('wilcoxon_').removesuffix('_metrics_summary.xlsx')
        if label=='filled_from':continue
        if label not in sources:raise ValueError(f'Unknown extraction label: {label}')
        template = load_workbook(path, read_only=True)
        input_sheets = [name for name in template.sheetnames if name.startswith('Wil_')]
        template.close()
        sheets={sheet:rows for sheet in input_sheets if (rows:=ready_table(sources,label,sheet)) is not None}
        out.book(path.relative_to(templates_dir),sheets,'Participant AUCs prepared for '+label)
    paired_sheets={}
    for cohort in ['T1','T2','T3']:
        for transfer in ['cis','trans']:
            left=ready_table(sources,'baseline',f'so_{cohort}_{transfer}')
            right=ready_table(sources,'baseline',f'lo_{cohort}_{transfer}')
            right_map={(r[2],r[3]):r for r in right[2:]}
            rows=[left[0]+[None]+right[0],left[1]+[None]+right[1]]
            rows += [r+[None]+right_map[(r[2],r[3])] for r in left[2:]]
            paired_sheets[f'Wil_so vs lo_{cohort}_{transfer}']=rows
    out.book('wilcoxon_filled_from_metrics_summary.xlsx',paired_sheets,'Main paired AUC inputs')
    friedman, posthoc = run_friedman(sources, out, source_files(args.inputs_root)['longitudinal_sizes'])
    selected=wilcoxon[(wilcoxon.source_folder!='main')&(wilcoxon.BH_FDR_q_value<.05)&(wilcoxon.median_delta_AUROC>0)]
    out.book('aug:denoise:fusion/significant_positive_AUROC_vs_baseline_wilcoxon_results.xlsx',
             {'selected_rows':table(selected)},'Positive median AUC change and BH-FDR q < 0.05')
    for old in templates_dir.rglob('*_feature_mapping.csv'):
        out.csv(old.relative_to(templates_dir),pd.read_csv(old))
    out.csv('participant_level_rerun_logs/wilcoxon_all_comparisons.tsv',wilcoxon)
    out.csv('participant_level_rerun_logs/friedman_all_comparisons.tsv',friedman)
    out.csv('participant_level_rerun_logs/posthoc_all_comparisons.tsv',posthoc)
    text=['Participant-level statistical reanalysis','',
          '全精度 participant-level AUC；双侧 Wilcoxon 精确符号置换；Friedman 区组内置换；随机种子 76。',
          '这些是共享评估数据上的特征/模型组合比较，作为探索性结果解释，不代表独立参与者层面的优效性检验。','',
          f'主要及对照 Wilcoxon：{len(wilcoxon)} 项；BH-FDR q<0.05：{sum(wilcoxon.BH_FDR_q_value<.05)} 项。',
          f'Friedman 总体比较：{len(friedman)} 项；BH-FDR q<0.05：{sum(friedman.BH_FDR_q_value<.05)} 项。',
          f'Friedman 配套两两比较：{len(posthoc)} 项；各面板 BH-FDR q<0.05：{sum(posthoc.BH_FDR_q_value<.05)} 项。',
          '', '主分析逐项结论：']
    for r in wilcoxon[wilcoxon.source_folder=='main'].itertuples(index=False):
        direction='左侧更高' if r.median_delta_AUROC>0 else '右侧更高' if r.median_delta_AUROC<0 else '中位差为零'
        verdict='BH-FDR 校正后显著' if r.BH_FDR_q_value<.05 else 'BH-FDR 校正后未显著'
        text.append(f'{r.comparison_label}: 中位 ΔAUC={r.median_delta_AUROC:.6f}; p={r.p_value_two_sided:.6g}; q={r.BH_FDR_q_value:.6g}; {direction}，{verdict}。')
    text+=['','相对 baseline 的显著正向比较（中位 ΔAUC>0 且 q<0.05）：']
    for r in selected.itertuples(index=False):text.append(f'{r.source_folder} | {r.comparison_label} | 中位 ΔAUC={r.median_delta_AUROC:.6f} | q={r.BH_FDR_q_value:.6g}')
    (stage/'总结.txt').write_text('\n'.join(text)+'\n');out.files.append('总结.txt')
    existing={str(p.relative_to(templates_dir)) for p in templates_dir.rglob('*') if p.suffix in ['.xlsx','.csv','.txt'] and '备份' not in p.parts and not p.name.startswith('~$')}
    excluded={'metrics_summary.xlsx','metrics_summary_participant_level.xlsx','metrics_summary_participant_level_libro.xlsx'}
    missing=existing-excluded-set(out.files)
    if missing:raise ValueError(f'Uncovered existing results: {sorted(missing)}')
    assert len(wilcoxon)==126 and len(friedman)==28 and len(posthoc)==252
    for book in out.books:
        path = stage / book['relative']
        path.parent.mkdir(parents=True, exist_ok=True)
        workbook = Workbook(write_only=True)
        for item in book['sheets']:
            worksheet = workbook.create_sheet(item['name'])
            for row in item['values']:
                worksheet.append(row)
        workbook.save(path)
    (stage/'workbooks.json').write_text(json.dumps(clean(out.books),ensure_ascii=False,allow_nan=False))
    (stage/'expected_files.json').write_text(json.dumps(out.files,ensure_ascii=False,indent=2))
    print(json.dumps({'workbooks':len(out.books),'wilcoxon':len(wilcoxon),'friedman':len(friedman),
                      'posthoc':len(posthoc),'positive_comparisons':len(selected)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
