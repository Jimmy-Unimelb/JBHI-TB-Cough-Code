from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cough_denoising.src.dataset import prepare_noisy_test_set


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare deterministic noisy cough test set.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--wav_dir", type=Path)
    parser.add_argument("--textgrid_dir", type=Path)
    parser.add_argument("--noise_dir", type=Path)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--snr_levels", nargs="+", type=float)
    parser.add_argument("--cough_labels", nargs="+")
    parser.add_argument("--sample_rate", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--debug_first_n", type=int)
    parser.add_argument("--regenerate", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = _load_config(args.config)
    resolved = _resolve_arguments(args, config)
    prepare_noisy_test_set(**resolved)


def _load_config(config_path: Path | None) -> dict[str, Any]:
    if config_path is None:
        return {}
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Config must contain a mapping: {config_path}")
    return config


def _resolve_arguments(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    resolved = {
        "wav_dir": _coalesce(args.wav_dir, config.get("wav_dir")),
        "textgrid_dir": _coalesce(args.textgrid_dir, config.get("textgrid_dir")),
        "noise_dir": _coalesce(args.noise_dir, config.get("noise_dir")),
        "output_dir": _coalesce(args.output_dir, config.get("output_dir")),
        "snr_levels": _coalesce(
            args.snr_levels,
            config.get("snr_levels"),
            config.get("snr_test"),
            [20, 10, 0],
        ),
        "cough_labels": _coalesce(args.cough_labels, config.get("cough_labels"), ["cough"]),
        "sample_rate": _coalesce(args.sample_rate, config.get("sample_rate"), 16000),
        "seed": _coalesce(args.seed, config.get("seed"), 76),
        "debug_first_n": _coalesce(args.debug_first_n, config.get("debug_first_n")),
        "regenerate": bool(args.regenerate or config.get("regenerate", False)),
    }
    missing = [
        name
        for name in ["wav_dir", "textgrid_dir", "noise_dir", "output_dir"]
        if resolved[name] is None
    ]
    if missing:
        missing_flags = ", ".join(f"--{name}" for name in missing)
        raise ValueError(f"Missing required path arguments: {missing_flags}")
    resolved["wav_dir"] = Path(resolved["wav_dir"])
    resolved["textgrid_dir"] = Path(resolved["textgrid_dir"])
    resolved["noise_dir"] = Path(resolved["noise_dir"])
    resolved["output_dir"] = Path(resolved["output_dir"])
    resolved["snr_levels"] = [float(value) for value in resolved["snr_levels"]]
    resolved["cough_labels"] = [str(value) for value in resolved["cough_labels"]]
    resolved["sample_rate"] = int(resolved["sample_rate"])
    resolved["seed"] = int(resolved["seed"])
    if resolved["debug_first_n"] is not None:
        resolved["debug_first_n"] = int(resolved["debug_first_n"])
    return resolved


def _coalesce(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


if __name__ == "__main__":
    main()
