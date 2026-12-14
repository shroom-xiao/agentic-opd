"""Teacher-forced scoring of recorded chat turns across tokenizer vocabularies.

The native-turn alignment is adapted from SWE-OPD's teacher_trajectory.py (MIT).
"""

from __future__ import annotations

import asyncio
import json
from difflib import SequenceMatcher
from functools import lru_cache

from .teachers import TeacherError, _score_one, trajectory_arrays


@lru_cache(maxsize=8)
def _tokenizer(path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError(f"{path} requires a fast tokenizer with token offsets")
    return tokenizer


def _teacher_message(message, *, truncated=False):
    message = dict(message)
    if message["role"] == "developer":
        message["role"] = "system"
    reasoning = message.pop("reasoning", None)
    if reasoning is not None and message.get("reasoning_content") is None:
        message["reasoning_content"] = reasoning
    if message.get("tool_calls"):
        calls = []
        for call in message["tool_calls"]:
            function = dict(call["function"])
            arguments = function["arguments"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                raise ValueError("tool arguments must be a JSON object")
            calls.append({**call, "function": {**function, "arguments": arguments}})
        message["tool_calls"] = calls
    if truncated:
        message["wo_eos"] = True
    return message


def _encode(tokenizer, text):
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(encoded["input_ids"]), list(encoded["offset_mapping"])
    if len(ids) != len(offsets):
        raise ValueError("tokenizer returned invalid offsets")
    return ids, offsets


def align_turn(student, teacher, student_ids, teacher_ids, teacher_text):
    """Pair tokens with equal vocabulary entries and complete equal-text spans."""
    student_text = student.decode(student_ids, skip_special_tokens=False)
    canonical_ids, student_offsets = _encode(student, student_text)
    encoded_ids, teacher_offsets = _encode(teacher, teacher_text)
    if encoded_ids != teacher_ids:
        raise ValueError("Teacher completion alone does not round-trip to its token IDs")

    teacher_positions = {}
    for position, (start, end) in enumerate(teacher_offsets):
        if start < end:
            teacher_positions.setdefault((start, end), []).append(position)

    stored_to_canonical = [
        (stored + offset, canonical + offset)
        for stored, canonical, size in SequenceMatcher(
            None, student_ids, canonical_ids, autojunk=False
        ).get_matching_blocks()
        for offset in range(size)
    ]
    blocks = iter(SequenceMatcher(None, student_text, teacher_text, autojunk=False).get_matching_blocks())
    student_start, teacher_start, size = next(blocks)
    pairs = []
    for student_index, canonical_index in stored_to_canonical:
        start, end = student_offsets[canonical_index]
        while size and start >= student_start + size:
            student_start, teacher_start, size = next(blocks)
        if not size or not student_start <= start < end <= student_start + size:
            continue
        shift = teacher_start - student_start
        candidates = teacher_positions.get((start + shift, end + shift), ())
        if len(candidates) != 1:
            continue
        teacher_index = candidates[0]
        if student.convert_ids_to_tokens(student_ids[student_index]) != teacher.convert_ids_to_tokens(
            teacher_ids[teacher_index]
        ):
            continue
        if pairs and teacher_index == pairs[-1][1]:
            # Several byte-level fragments can share a character span.
            continue
        if pairs and teacher_index < pairs[-1][1]:
            raise ValueError("Teacher token positions are out of order")
        pairs.append((student_index, teacher_index))
    return pairs


def _render_turn(tokenizer, record, reasoning_effort):
    messages = [_teacher_message(message) for message in record["messages"]]
    assistant = _teacher_message(record["assistant"], truncated=record["finish_reason"] == "length")
    kwargs = {"tools": record.get("tools") or None, "tokenize": False}
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, **kwargs)
    full = tokenizer.apply_chat_template([*messages, assistant], add_generation_prompt=False, **kwargs)
    prompt_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    ids = list(tokenizer(full, add_special_tokens=False)["input_ids"])
    if (
        not prompt_ids or len(ids) <= len(prompt_ids)
        or not full.startswith(prompt) or ids[:len(prompt_ids)] != prompt_ids
    ):
        raise ValueError("Teacher completion changed its generation prefix or was empty")
    return ids, len(prompt_ids), full[len(prompt):]


def _score_turn(sample, pool, cache):
    tokens, length, mask = trajectory_arrays(sample)
    selected, = pool.select(sample.metadata or {})
    try:
        record = sample.metadata["native_chat"]
        student = _tokenizer(pool.student_tokenizer)
        teacher = _tokenizer(selected.tokenizer)
        teacher_ids, prompt_length, teacher_text = _render_turn(teacher, record, selected.reasoning_effort)
        pairs = [
            (i, j) for i, j in align_turn(
                student, teacher, tokens[-length:], teacher_ids[prompt_length:], teacher_text
            ) if mask[i]
        ]
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise TeacherError(f"cannot align native chat sample {sample.index} ({error})") from error
    active = sum(mask)
    rate = len(pairs) / active
    if not pairs or rate < pool.min_alignment_rate:
        raise TeacherError(
            f"sample {sample.index} aligned {len(pairs)}/{active} tokens ({rate:.1%}); "
            f"requires at least one and coverage of {pool.min_alignment_rate:.1%}"
        )

    teacher_mask = [False] * (len(teacher_ids) - prompt_length)
    for _, position in pairs:
        teacher_mask[position] = True
    values = _score_one(selected, teacher_ids, len(teacher_mask), teacher_mask, cache, timeout=300)
    scores, score_mask = [0.0] * length, [False] * length
    for student_position, teacher_position in pairs:
        scores[student_position] = values[teacher_position]
        score_mask[student_position] = True
    return {
        "agentic_opd": True,
        "teacher_log_probs": scores,
        "teacher_revisions": {selected.name: selected.revision},
        "response_token_ids": tokens[-length:],
        "score_mask": score_mask,
        "alignment": {"aligned_tokens": len(pairs), "trainable_tokens": active},
    }


async def score_native_chat(sample, pool, cache):
    return await asyncio.to_thread(_score_turn, sample, pool, cache)
