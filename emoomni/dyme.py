"""Paper-aligned Dynamic Modality-Entropy (DyME) reward.

Implements EmoOmni Equations (2)--(9):
R = R_fmt * R_acc + alpha * (1 - p_star) * sum_m(w_m * H_m).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

GUIDED_TOKENS = ("[vision]", "[audio]", "[dialogue]", "[analysis]")
_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.IGNORECASE | re.DOTALL)
_NORMALIZE_RE = re.compile(r"[^a-z0-9_+-]+")


@dataclass(frozen=True)
class DyMEConfig:
    alpha: float = 0.1
    epsilon: float = 1e-8


@dataclass(frozen=True)
class RewardComponents:
    format_reward: float
    accuracy_reward: float
    modality_reward: float
    total_reward: float
    vision_entropy: float = 0.0
    audio_entropy: float = 0.0
    vision_probability: float = 0.0
    audio_probability: float = 0.0
    answer_probability: float = 0.0


def normalize_label(value: Any) -> str:
    return _NORMALIZE_RE.sub(" ", str(value).strip().lower()).strip()


def extract_answer(completion: str) -> str | None:
    match = _ANSWER_RE.search(completion)
    return match.group(1).strip() if match else None


def has_omnicot_format(completion: str) -> bool:
    think_match = _THINK_RE.search(completion)
    answer_match = _ANSWER_RE.search(completion)
    if think_match is None or answer_match is None or think_match.end() > answer_match.start():
        return False
    reasoning = think_match.group(1).lower()
    positions = [reasoning.find(token) for token in GUIDED_TOKENS]
    return all(position >= 0 for position in positions) and positions == sorted(positions)


def find_subsequence(sequence: Sequence[int], pattern: Sequence[int], start: int = 0) -> int:
    if not pattern:
        return -1
    stop = len(sequence) - len(pattern) + 1
    for index in range(max(0, start), max(0, stop)):
        if list(sequence[index:index + len(pattern)]) == list(pattern):
            return index
    return -1


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def _marker_patterns(tokenizer: Any, marker: str) -> list[list[int]]:
    patterns: list[list[int]] = []
    for text in (marker, f"\n{marker}", f" {marker}"):
        ids = _encode(tokenizer, text)
        if ids and ids not in patterns:
            patterns.append(ids)
    return sorted(patterns, key=len)


def _find_marker_span(tokenizer: Any, token_ids: Sequence[int], marker: str) -> tuple[int, int] | None:
    for pattern in _marker_patterns(tokenizer, marker):
        index = find_subsequence(token_ids, pattern)
        if index >= 0:
            return index, index + len(pattern)
    return None


def _offset_mapping(
    tokenizer: Any,
    token_ids: Sequence[int],
    text: str,
) -> list[tuple[int, int]] | None:
    """Retokenize decoded text and return offsets only when token IDs agree."""
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        encoded_ids = list(encoded["input_ids"])
        offsets = [tuple(pair) for pair in encoded["offset_mapping"]]
    except (KeyError, TypeError, ValueError, NotImplementedError):
        return None
    if encoded_ids != list(token_ids) or len(offsets) != len(token_ids):
        return None
    return offsets


def _overlapping_tokens(offsets: Sequence[tuple[int, int]], start: int, end: int) -> list[int]:
    return [
        index
        for index, (token_start, token_end) in enumerate(offsets)
        if token_end > start and token_start < end
    ]


def _semantic_marker_position(
    tokenizer: Any, token_ids: Sequence[int], marker: str, text: str | None = None
) -> int | None:
    if text is not None:
        marker_start = text.lower().find(marker.lower())
        offsets = _offset_mapping(tokenizer, token_ids, text)
        if marker_start >= 0 and offsets is not None:
            candidates = _overlapping_tokens(offsets, marker_start + 1, marker_start + len(marker) - 1)
            if candidates:
                return candidates[0]
    span = _find_marker_span(tokenizer, token_ids, marker)
    if span is None:
        return None
    start, end = span
    semantic = marker.strip("[]").lower()
    for index in range(start, end):
        decoded = tokenizer.decode([int(token_ids[index])], skip_special_tokens=False).lower()
        if semantic in decoded:
            return index
    return end - 1


def _answer_token_span(
    tokenizer: Any, token_ids: Sequence[int], text: str | None = None
) -> tuple[int, int] | None:
    if text is not None:
        match = _ANSWER_RE.search(text)
        offsets = _offset_mapping(tokenizer, token_ids, text)
        if match is not None and offsets is not None:
            start, end = match.span(1)
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            candidates = _overlapping_tokens(offsets, start, end)
            if candidates:
                return candidates[0], candidates[-1] + 1
    open_span = _find_marker_span(tokenizer, token_ids, "<answer>")
    if open_span is None:
        return None
    for pattern in _marker_patterns(tokenizer, "</answer>"):
        index = find_subsequence(token_ids, pattern, start=open_span[1])
        if index >= 0 and open_span[1] < index:
            return open_span[1], index
    return None


def _probability(log_probability: float) -> float:
    return min(1.0, max(0.0, math.exp(float(log_probability))))


def _correct_answer_probability(
    tokenizer: Any,
    token_ids: Sequence[int],
    token_logps: Sequence[float],
    is_correct: bool,
    completion: str | None = None,
) -> float:
    """Return p_star for the generated ground-truth label trajectory.

    Emotion labels are normally one token. For a multi-token correct label,
    the geometric mean avoids an artificial length penalty. For an incorrect
    trajectory p_star is zero because the ground-truth trajectory was not
    generated.
    """
    if not is_correct:
        return 0.0
    span = _answer_token_span(tokenizer, token_ids, completion)
    if span is None:
        return 0.0
    selected_logps = []
    for index in range(*span):
        piece = tokenizer.decode([int(token_ids[index])], skip_special_tokens=False)
        if piece.strip():
            selected_logps.append(float(token_logps[index]))
    if not selected_logps:
        return 0.0
    return _probability(sum(selected_logps) / len(selected_logps))


def compute_reward_components(
    completion: str,
    solution: Any,
    token_stats: Mapping[str, Sequence[float] | Sequence[int]],
    tokenizer: Any,
    config: DyMEConfig = DyMEConfig(),
) -> RewardComponents:
    token_ids = [int(value) for value in token_stats.get("token_ids", [])]
    token_logps = [float(value) for value in token_stats.get("logps", [])]
    token_entropies = [float(value) for value in token_stats.get("entropies", [])]
    if not (len(token_ids) == len(token_logps) == len(token_entropies)):
        raise ValueError("token_ids, logps and entropies must have identical lengths")

    r_fmt = float(has_omnicot_format(completion))
    answer = extract_answer(completion)
    r_acc = float(answer is not None and normalize_label(answer) == normalize_label(solution))

    vision_pos = _semantic_marker_position(tokenizer, token_ids, "[vision]", completion)
    audio_pos = _semantic_marker_position(tokenizer, token_ids, "[audio]", completion)
    if vision_pos is None or audio_pos is None:
        return RewardComponents(r_fmt, r_acc, 0.0, r_fmt * r_acc)

    h_v = max(config.epsilon, token_entropies[vision_pos])
    h_a = max(config.epsilon, token_entropies[audio_pos])
    p_v = _probability(token_logps[vision_pos])
    p_a = _probability(token_logps[audio_pos])

    u_v = p_v / h_v
    u_a = p_a / h_a
    usage_sum = max(config.epsilon, u_v + u_a)
    w_v = u_v / usage_sum
    w_a = u_a / usage_sum
    r_mod_raw = w_v * h_v + w_a * h_a

    p_star = _correct_answer_probability(tokenizer, token_ids, token_logps, bool(r_acc), completion)
    r_mod = (1.0 - p_star) * r_mod_raw
    total = r_fmt * r_acc + config.alpha * r_mod
    return RewardComponents(
        format_reward=r_fmt,
        accuracy_reward=r_acc,
        modality_reward=r_mod,
        total_reward=total,
        vision_entropy=h_v,
        audio_entropy=h_a,
        vision_probability=p_v,
        audio_probability=p_a,
        answer_probability=p_star,
    )
