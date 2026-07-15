#!/usr/bin/env python3
"""Validate model and JSONL inputs before launching an expensive training job."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def fail(message: str) -> None:
    raise SystemExit(f"ERROR: {message}")


def media_values(sample: dict[str, Any], singular: str, plural: str) -> list[str]:
    value = sample.get(plural, sample.get(singular, []))
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value]
    return []


def validate_messages(messages: Any, mode: str, line_number: int) -> None:
    if not isinstance(messages, list) or not messages:
        fail(f"line {line_number}: 'messages' must be a non-empty list")
    first = messages[0]
    if not isinstance(first, dict):
        fail(f"line {line_number}: message entries must be objects")
    if not ({"from", "value"} <= first.keys() or {"role", "content"} <= first.keys()):
        fail(f"line {line_number}: messages require from/value or role/content fields")


def validate_sample(sample: Any, mode: str, line_number: int, check_media: bool) -> None:
    if not isinstance(sample, dict):
        fail(f"line {line_number}: each JSONL entry must be an object")
    validate_messages(sample.get("messages"), mode, line_number)
    if mode == "grpo" and not str(sample.get("solution", "")).strip():
        fail(f"line {line_number}: GRPO sample requires a non-empty 'solution'")
    if check_media:
        paths = media_values(sample, "video", "videos") + media_values(sample, "audio", "audios")
        for media_path in paths:
            if not Path(media_path).is_file():
                fail(f"line {line_number}: media file not found: {media_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("sft", "grpo"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--skip-media-check", action="store_true")
    args = parser.parse_args()

    model = Path(args.model)
    dataset = Path(args.dataset)
    if not model.is_dir():
        fail(f"model directory not found: {model}")
    if not (model / "config.json").is_file():
        fail(f"model config not found: {model / 'config.json'}")
    if not dataset.is_file():
        fail(f"dataset not found: {dataset}")

    checked = 0
    with dataset.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(f"line {line_number}: invalid JSON: {exc}")
            validate_sample(sample, args.mode, line_number, not args.skip_media_check)
            checked += 1
            if checked >= args.samples:
                break
    if checked == 0:
        fail(f"dataset is empty: {dataset}")
    print(f"Preflight OK: mode={args.mode}, checked={checked}, dataset={dataset}")


if __name__ == "__main__":
    main()

