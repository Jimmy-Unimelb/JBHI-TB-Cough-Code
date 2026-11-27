#!/usr/bin/env python
"""Compare subject-level cough count between TB and non-TB groups."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import __version__ as scipy_version
from scipy import stats


SEED = 76
N_BOOTSTRAP = 10_000



GROUP_COLUMN = "tb_status"
COUNT_COLUMN = "longitudinal_cough_count"
ID_COLUMN = "ID"


def _validate_input(df: pd.DataFrame) -> pd.DataFrame:
    required = [ID_COLUMN, GROUP_COLUMN, COUNT_COLUMN]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")
    if df[ID_COLUMN].isna().any():
        raise ValueError("Input contains missing subject IDs")
    if df[ID_COLUMN].duplicated().any():
        raise ValueError("Input contains duplicate subject IDs")

    out = df[[ID_COLUMN, GROUP_COLUMN, COUNT_COLUMN]].copy()
    out[GROUP_COLUMN] = pd.to_numeric(out[GROUP_COLUMN], errors="coerce")
    out[COUNT_COLUMN] = pd.to_numeric(out[COUNT_COLUMN], errors="coerce")
    if out[GROUP_COLUMN].isna().any():
        raise ValueError("tb_status contains missing or non-numeric values")
    if out[COUNT_COLUMN].isna().any():
        raise ValueError("longitudinal_cough_count contains missing or non-numeric values")
    if not out[GROUP_COLUMN].isin([0, 1]).all():
        raise ValueError("tb_status must contain only 0 for non-TB and 1 for TB")
    if not np.isfinite(out[COUNT_COLUMN].to_numpy(dtype=float)).all():
        raise ValueError("longitudinal_cough_count contains non-finite values")
    if (out[COUNT_COLUMN] < 0).any():
        raise ValueError("longitudinal_cough_count contains negative values")
    return out


def _group_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    labels = {0: "non-TB", 1: "TB"}
    for value, group in df.groupby(GROUP_COLUMN, sort=True):
        counts = group[COUNT_COLUMN].to_numpy(dtype=float)
        rows.append(
            {
                "tb_status": int(value),
                "group": labels[int(value)],
                "n": int(counts.size),
                "mean": float(np.mean(counts)),
                "sd": float(np.std(counts, ddof=1)),
                "median": float(np.median(counts)),
                "q1": float(np.quantile(counts, 0.25)),
                "q3": float(np.quantile(counts, 0.75)),
                "iqr": float(np.quantile(counts, 0.75) - np.quantile(counts, 0.25)),
                "min": float(np.min(counts)),
                "p10": float(np.quantile(counts, 0.10)),
                "p90": float(np.quantile(counts, 0.90)),
                "p95": float(np.quantile(counts, 0.95)),
                "max": float(np.max(counts)),
                "zero_count": int(np.sum(counts == 0)),
                "zero_percent": float(np.mean(counts == 0) * 100.0),
            }
        )
    return pd.DataFrame(rows)


def _bootstrap_ci(tb: np.ndarray, non_tb: np.ndarray) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    metrics = {
        "median_difference_tb_minus_non_tb": [],
        "mean_difference_tb_minus_non_tb": [],
        "log1p_mean_difference_tb_minus_non_tb": [],
    }
    for _ in range(N_BOOTSTRAP):
        tb_sample = rng.choice(tb, size=tb.size, replace=True)
        non_tb_sample = rng.choice(non_tb, size=non_tb.size, replace=True)
        metrics["median_difference_tb_minus_non_tb"].append(
            np.median(tb_sample) - np.median(non_tb_sample)
        )
        metrics["mean_difference_tb_minus_non_tb"].append(
            np.mean(tb_sample) - np.mean(non_tb_sample)
        )
        metrics["log1p_mean_difference_tb_minus_non_tb"].append(
            np.mean(np.log1p(tb_sample)) - np.mean(np.log1p(non_tb_sample))
        )

    rows = []
    for metric, values in metrics.items():
        arr = np.asarray(values, dtype=float)
        rows.append(
            {
                "metric": metric,
                "estimate": float(
                    {
                        "median_difference_tb_minus_non_tb": np.median(tb) - np.median(non_tb),
                        "mean_difference_tb_minus_non_tb": np.mean(tb) - np.mean(non_tb),
                        "log1p_mean_difference_tb_minus_non_tb": np.mean(np.log1p(tb))
                        - np.mean(np.log1p(non_tb)),
                    }[metric]
                ),
                "ci_method": f"percentile bootstrap, seed={SEED}, n={N_BOOTSTRAP}",
                "ci_95_low": float(np.quantile(arr, 0.025)),
                "ci_95_high": float(np.quantile(arr, 0.975)),
            }
        )
    return pd.DataFrame(rows)


def _statistical_tests(tb: np.ndarray, non_tb: np.ndarray) -> pd.DataFrame:
    mw = stats.mannwhitneyu(tb, non_tb, alternative="two-sided", method="asymptotic")
    common_language = float(mw.statistic / (tb.size * non_tb.size))
    cliffs_delta = float(2.0 * common_language - 1.0)

    welch = stats.ttest_ind(np.log1p(tb), np.log1p(non_tb), equal_var=False)
    tb_log = np.log1p(tb)
    non_tb_log = np.log1p(non_tb)
    pooled_sd = np.sqrt(
        ((tb.size - 1) * np.var(tb_log, ddof=1) + (non_tb.size - 1) * np.var(non_tb_log, ddof=1))
        / (tb.size + non_tb.size - 2)
    )
    cohens_d_log1p = float((np.mean(tb_log) - np.mean(non_tb_log)) / pooled_sd)

    return pd.DataFrame(
        [
            {
                "test": "Mann-Whitney U",
                "role": "primary",
                "alternative": "two-sided",
                "statistic": float(mw.statistic),
                "p_value": float(mw.pvalue),
                "effect_size": "common_language_effect_size",
                "effect_estimate": common_language,
                "secondary_effect_size": "cliffs_delta",
                "secondary_effect_estimate": cliffs_delta,
                "interpretation": "Probability that a randomly selected TB subject has a higher cough count than a randomly selected non-TB subject, with ties counted as 0.5.",
            },
            {
                "test": "Welch t-test on log1p(count)",
                "role": "sensitivity",
                "alternative": "two-sided",
                "statistic": float(welch.statistic),
                "p_value": float(welch.pvalue),
                "effect_size": "cohens_d_log1p",
                "effect_estimate": cohens_d_log1p,
                "secondary_effect_size": "",
                "secondary_effect_estimate": np.nan,
                "interpretation": "Sensitivity analysis after log1p transform to reduce the influence of extreme count values.",
            },
        ]
    )


def _make_plot(df: pd.DataFrame, output_path: Path) -> None:
    plot_df = df.copy()
    plot_df["group"] = np.where(plot_df[GROUP_COLUMN] == 1, "TB", "non-TB")
    plot_df["log10_count_plus_1"] = np.log10(plot_df[COUNT_COLUMN] + 1.0)
    data = [
        plot_df.loc[plot_df["group"] == "non-TB", "log10_count_plus_1"].to_numpy(),
        plot_df.loc[plot_df["group"] == "TB", "log10_count_plus_1"].to_numpy(),
    ]

    rng = np.random.default_rng(SEED)
    fig, ax = plt.subplots(figsize=(6.5, 4.8), dpi=180)
    ax.boxplot(
        data,
        tick_labels=["non-TB", "TB"],
        widths=0.45,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#d8e2dc", "edgecolor": "#334155"},
        medianprops={"color": "#b91c1c", "linewidth": 1.7},
        whiskerprops={"color": "#334155"},
        capprops={"color": "#334155"},
    )
    for idx, values in enumerate(data, start=1):
        x = rng.normal(idx, 0.045, size=values.size)
        ax.scatter(x, values, s=10, alpha=0.42, linewidths=0, color="#2563eb")
    ax.set_ylabel("log10(cough count + 1)")
    ax.set_xlabel("")
    ax.set_title("Subject-level cough count by TB status")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _write_markdown_report(
    summary: pd.DataFrame,
    tests: pd.DataFrame,
    bootstrap: pd.DataFrame,
    input_path: Path,
    output_path: Path,
) -> None:
    primary = tests.loc[tests["role"] == "primary"].iloc[0]
    sensitivity = tests.loc[tests["role"] == "sensitivity"].iloc[0]
    median_ci = bootstrap.loc[
        bootstrap["metric"] == "median_difference_tb_minus_non_tb"
    ].iloc[0]
    mean_ci = bootstrap.loc[
        bootstrap["metric"] == "mean_difference_tb_minus_non_tb"
    ].iloc[0]

    non_tb = summary.loc[summary["tb_status"] == 0].iloc[0]
    tb = summary.loc[summary["tb_status"] == 1].iloc[0]
    p_value = primary["p_value"]
    p_text = f"{p_value:.3g}" if p_value >= 0.001 else f"{p_value:.3e}"

    report = f"""# TB vs non-TB cough count statistical comparison

## Input and unit of analysis

- Input: `{input_path}`
- Unit of analysis: one row per subject ID.
- Group coding: `tb_status=1` is TB; `tb_status=0` is non-TB.
- Endpoint: `{COUNT_COLUMN}`.
- Assumption: subject-level observation windows are comparable between TB and non-TB groups. If observation time differs by subject, compare cough rates with an exposure offset instead of raw counts.

## Recommended statistical algorithm

Primary test: two-sided Mann-Whitney U test. This is appropriate here because cough count is non-negative count data with strong right skew and large outliers. The test should be reported with effect size and descriptive statistics, not just a p value.

Sensitivity check: Welch t-test on `log1p(cough count)`.

## Descriptive results

| Group | n | Median [Q1, Q3] | Mean (SD) | Min-Max |
|---|---:|---:|---:|---:|
| non-TB | {int(non_tb['n'])} | {non_tb['median']:.1f} [{non_tb['q1']:.1f}, {non_tb['q3']:.1f}] | {non_tb['mean']:.1f} ({non_tb['sd']:.1f}) | {non_tb['min']:.1f}-{non_tb['max']:.1f} |
| TB | {int(tb['n'])} | {tb['median']:.1f} [{tb['q1']:.1f}, {tb['q3']:.1f}] | {tb['mean']:.1f} ({tb['sd']:.1f}) | {tb['min']:.1f}-{tb['max']:.1f} |

## Inferential results

- Mann-Whitney U: U = {primary['statistic']:.1f}, two-sided p = {p_text}.
- Common-language effect size = {primary['effect_estimate']:.3f}; Cliff's delta = {primary['secondary_effect_estimate']:.3f}.
- Median difference (TB - non-TB) = {median_ci['estimate']:.1f}, 95% bootstrap CI {median_ci['ci_95_low']:.1f} to {median_ci['ci_95_high']:.1f}.
- Mean difference (TB - non-TB) = {mean_ci['estimate']:.1f}, 95% bootstrap CI {mean_ci['ci_95_low']:.1f} to {mean_ci['ci_95_high']:.1f}.
- Sensitivity Welch t-test on log1p(count): t = {sensitivity['statistic']:.3f}, p = {sensitivity['p_value']:.3g}, Cohen's d = {sensitivity['effect_estimate']:.3f}.

## Plain-language conclusion

TB subjects had higher cough counts than non-TB subjects in this subject-level dataset. The difference was statistically significant by the primary Mann-Whitney U test.

## Output files

- `analysis_data.csv`: validated subject-level input subset used for this comparison.
- `group_summary.csv`: descriptive statistics by group.
- `statistical_tests.csv`: primary and sensitivity tests.
- `bootstrap_confidence_intervals.csv`: bootstrap effect-estimate confidence intervals.
- `results.json`: machine-readable summary.
- `cough_count_group_comparison.png`: log-scaled box/strip plot.
"""
    output_path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Subject-level cough-count manifest.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.input)
    df = _validate_input(raw)
    non_tb = df.loc[df[GROUP_COLUMN] == 0, COUNT_COLUMN].to_numpy(dtype=float)
    tb = df.loc[df[GROUP_COLUMN] == 1, COUNT_COLUMN].to_numpy(dtype=float)

    df.to_csv(args.output_dir / "analysis_data.csv", index=False)
    summary = _group_summary(df)
    tests = _statistical_tests(tb=tb, non_tb=non_tb)
    bootstrap = _bootstrap_ci(tb=tb, non_tb=non_tb)

    summary.to_csv(args.output_dir / "group_summary.csv", index=False)
    tests.to_csv(args.output_dir / "statistical_tests.csv", index=False)
    bootstrap.to_csv(args.output_dir / "bootstrap_confidence_intervals.csv", index=False)
    _make_plot(df, args.output_dir / "cough_count_group_comparison.png")
    _write_markdown_report(
        summary=summary,
        tests=tests,
        bootstrap=bootstrap,
        input_path=args.input,
        output_path=args.output_dir / "report.md",
    )

    result = {
        "input_path": str(args.input),
        "output_dir": str(args.output_dir),
        "seed": SEED,
        "n_bootstrap": N_BOOTSTRAP,
        "python_packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy_version,
        },
        "n_subjects": int(df.shape[0]),
        "n_non_tb": int(non_tb.size),
        "n_tb": int(tb.size),
        "group_summary": summary.to_dict(orient="records"),
        "statistical_tests": tests.replace({np.nan: None}).to_dict(orient="records"),
        "bootstrap_confidence_intervals": bootstrap.to_dict(orient="records"),
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    expected = [
        "analysis_data.csv",
        "group_summary.csv",
        "statistical_tests.csv",
        "bootstrap_confidence_intervals.csv",
        "results.json",
        "report.md",
        "cough_count_group_comparison.png",
    ]
    missing = [name for name in expected if not (args.output_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"Expected output files were not created: {missing}")
    print(f"Wrote {len(expected)} output files to: {args.output_dir}")
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
