from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class CoughEvent:
    source_wav: Path
    source_textgrid: Path
    sample_id: str
    cough_start: float
    cough_end: float
    label: str


def parse_cough_events(
    wav_path: Path,
    textgrid_path: Path,
    cough_labels: Sequence[str] = ("cough",),
    tier_name: str = "cough_events",
) -> list[CoughEvent]:
    textgrid_path = Path(textgrid_path)
    wav_path = Path(wav_path)
    if not textgrid_path.exists():
        raise FileNotFoundError(textgrid_path)

    accepted_labels = {label.strip().lower() for label in cough_labels}
    lines = textgrid_path.read_text(encoding="utf-8").splitlines()
    tier_block = _find_interval_tier(lines, tier_name, textgrid_path)

    events = []
    for xmin, xmax, label in _parse_intervals(tier_block, textgrid_path):
        if label.strip().lower() not in accepted_labels:
            continue
        event_index = len(events) + 1
        events.append(
            CoughEvent(
                source_wav=wav_path,
                source_textgrid=textgrid_path,
                sample_id=f"{wav_path.stem}_cough_{event_index:03d}",
                cough_start=xmin,
                cough_end=xmax,
                label=label,
            )
        )
    return events


def parse_nonempty_notes(textgrid_path: Path, tier_name: str = "notes") -> list[str]:
    textgrid_path = Path(textgrid_path)
    if not textgrid_path.exists():
        raise FileNotFoundError(textgrid_path)

    lines = textgrid_path.read_text(encoding="utf-8").splitlines()
    tier_block = _find_tier_block(lines, tier_name)
    if tier_block is None:
        return []
    if _find_quoted_field(tier_block, "class") != "TextTier":
        return []

    notes = []
    for point_block in _parse_point_blocks(tier_block):
        note = _find_quoted_field(point_block, "mark")
        if note is None or not note.strip():
            note = _find_quoted_field(point_block, "text")
        if note is not None and note.strip():
            notes.append(note.strip())
    return notes


def has_nonempty_notes(textgrid_path: Path, tier_name: str = "notes") -> bool:
    return bool(parse_nonempty_notes(textgrid_path, tier_name=tier_name))


def _find_interval_tier(lines: list[str], tier_name: str, textgrid_path: Path) -> list[str]:
    block = _find_tier_block(lines, tier_name)
    if block is not None:
        tier_class = _find_quoted_field(block, "class")
        if tier_class == "IntervalTier":
            return block
        raise ValueError(
            f'TextGrid tier "{tier_name}" in {textgrid_path} is not an IntervalTier'
        )

    raise ValueError(f'TextGrid tier "{tier_name}" was not found as an IntervalTier in {textgrid_path}')


def _find_tier_block(lines: list[str], tier_name: str) -> list[str] | None:
    for block in _iter_tier_blocks(lines):
        if _find_quoted_field(block, "name") == tier_name:
            return block
    return None


def _iter_tier_blocks(lines: list[str]) -> list[list[str]]:
    item_indices = [
        index for index, line in enumerate(lines) if re.match(r"^\s*item\s+\[\d+\]:\s*$", line)
    ]
    blocks = []
    for position, start_index in enumerate(item_indices):
        end_index = item_indices[position + 1] if position + 1 < len(item_indices) else len(lines)
        blocks.append(lines[start_index:end_index])
    return blocks


def _parse_point_blocks(tier_block: list[str]) -> list[list[str]]:
    point_indices = [
        index
        for index, line in enumerate(tier_block)
        if re.match(r"^\s*points\s+\[\d+\]:\s*$", line)
    ]
    blocks = []
    for position, start_index in enumerate(point_indices):
        end_index = point_indices[position + 1] if position + 1 < len(point_indices) else len(tier_block)
        blocks.append(tier_block[start_index:end_index])
    return blocks


def _parse_intervals(tier_block: list[str], textgrid_path: Path) -> list[tuple[float, float, str]]:
    interval_indices = [
        index
        for index, line in enumerate(tier_block)
        if re.match(r"^\s*intervals\s+\[\d+\]:\s*$", line)
    ]
    intervals = []
    for position, start_index in enumerate(interval_indices):
        end_index = (
            interval_indices[position + 1] if position + 1 < len(interval_indices) else len(tier_block)
        )
        block = tier_block[start_index:end_index]
        xmin = _find_float_field(block, "xmin")
        xmax = _find_float_field(block, "xmax")
        label = _find_quoted_field(block, "text")
        if xmin is None or xmax is None or label is None:
            raise ValueError(f"Malformed interval in {textgrid_path}")
        if xmax <= xmin:
            raise ValueError(
                f"Malformed interval in {textgrid_path}: xmax must be greater than xmin"
            )
        intervals.append((xmin, xmax, label))
    return intervals


def _find_float_field(lines: list[str], field_name: str) -> float | None:
    pattern = re.compile(rf"^\s*{re.escape(field_name)}\s*=\s*([-+0-9.eE]+)\s*$")
    for line in lines:
        match = pattern.match(line)
        if match:
            return float(match.group(1))
    return None


def _find_quoted_field(lines: list[str], field_name: str) -> str | None:
    pattern = re.compile(rf'^\s*{re.escape(field_name)}\s*=\s*"(.*)"\s*$')
    for line in lines:
        match = pattern.match(line)
        if match:
            return match.group(1)
    return None
