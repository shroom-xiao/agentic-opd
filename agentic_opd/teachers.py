from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class Teacher:
    name: str
    endpoint: str
    revision: str
    tokenizer: str | None = None
    reasoning_effort: str | None = None


class TeacherError(RuntimeError):
    """A scoring request failed or its response did not align to the trajectory."""


@dataclass(frozen=True)
class TeacherPool:
    teachers: dict[str, Teacher]
    policy: str
    default: str | None
    routes: dict[str, str]
    metadata_key: str
    student_tokenizer: str | None = None
    min_alignment_rate: float = 0.0

    @classmethod
    def load(cls, path: Path) -> TeacherPool:
        config = json.loads(path.read_text())
        teachers = {
            name: Teacher(name, row["endpoint"], row["revision"], row.get("tokenizer"), row.get("reasoning_effort"))
            for name, row in config["teachers"].items()
        }
        for name, teacher in teachers.items():
            url = urlsplit(teacher.endpoint)
            if not name or url.scheme not in {"http", "https"} or not url.hostname or not teacher.revision:
                raise ValueError(f"invalid endpoint or revision for Teacher {name!r}")
        policy = config["policy"]
        default = config.get("default_teacher")
        routes = config.get("category_routes", {})
        if not teachers or policy not in {"single", "hard_route", "uniform"}:
            raise ValueError("a nonempty Teacher registry and a supported policy are required")
        if default is not None and default not in teachers:
            raise ValueError(f"unknown default Teacher {default!r}")
        if any(teacher not in teachers for teacher in routes.values()):
            raise ValueError("category routes must reference registered Teachers")
        if policy == "single" and default is None:
            raise ValueError("single policy requires default_teacher")
        if policy == "hard_route" and not routes:
            raise ValueError("hard_route requires category_routes")
        student_tokenizer = config.get("student_tokenizer")
        min_rate = config.get("min_alignment_rate", 0.0)
        if not isinstance(min_rate, (int, float)) or not 0 <= min_rate <= 1:
            raise ValueError("min_alignment_rate must be between 0 and 1")
        if student_tokenizer is not None:
            if not isinstance(student_tokenizer, str) or not student_tokenizer.strip():
                raise ValueError("student_tokenizer must be a checkpoint path or model ID")
            if policy == "uniform" or any(
                not isinstance(teacher.tokenizer, str) or not teacher.tokenizer.strip()
                for teacher in teachers.values()
            ):
                raise ValueError("cross-tokenizer scoring requires one selected Teacher with a tokenizer")
        elif min_rate or any(teacher.tokenizer is not None for teacher in teachers.values()):
            raise ValueError("cross-tokenizer settings require student_tokenizer")
        return cls(teachers, policy, default, routes, config.get("metadata_key", "opd_task_category"),
                   student_tokenizer, min_rate)

    def select(self, metadata: dict) -> list[Teacher]:
        if self.policy == "uniform":
            return [self.teachers[name] for name in sorted(self.teachers)]
        selected = self.default
        if self.policy == "hard_route":
            category = metadata.get(self.metadata_key)
            selected = self.routes.get(category, self.default)
            if selected is None:
                raise ValueError(f"no Teacher route for {self.metadata_key}={category!r}")
        return [self.teachers[selected]]


def trajectory_arrays(sample, *, text_only: bool = True) -> tuple[list[int], int, list[bool]]:
    tokens = list(sample.tokens)
    length = sample.response_length
    if not 0 < length < len(tokens):
        raise ValueError("trajectory requires a prompt and a nonempty response")
    mask = [True] * length if sample.loss_mask is None else [bool(v) for v in sample.loss_mask]
    if len(mask) != length or not any(mask):
        raise ValueError("trajectory has no valid trainable response mask")
    if sample.rollout_log_probs is None or len(sample.rollout_log_probs) != length:
        raise ValueError("rollout logprobs must have one value per response token")
    if any(use and not math.isfinite(float(score)) for use, score in zip(mask, sample.rollout_log_probs)):
        raise ValueError("unmasked Student rollout logprobs must be finite")
    if text_only and getattr(sample, "multimodal_inputs", None):
        raise ValueError("multimodal scoring requires a modality-aware Teacher adapter")
    return tokens, length, mask


def aligned_scores(raw: dict, tokens: list[int], length: int, mask: list[bool]) -> list[float]:
    try:
        rows = raw["meta_info"]["input_token_logprobs"]
        if len(rows) != len(tokens):
            raise ValueError("incorrect response length")
        aligned = []
        for token, row, use in zip(tokens[-length:], rows[-length:], mask):
            if not isinstance(row, (list, tuple)) or len(row) < 2 or row[1] != token:
                raise ValueError("Teacher token IDs do not match the Student response")
            if use and (not isinstance(row[0], (int, float)) or not math.isfinite(row[0]) or row[0] > 0):
                raise ValueError("invalid sampled-token logprob")
            aligned.append(float(row[0]) if use else 0.0)
    except (KeyError, TypeError, ValueError) as error:
        raise TeacherError(f"invalid same-tokenizer SGLang scoring response ({error})") from error
    return aligned


def _cache_key(teacher: Teacher, tokens: list[int], length: int, mask: list[bool]) -> str:
    payload = ["sglang-sampled-token-v1", teacher.revision, tokens, length, mask]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def _score_digest(values: list[float]) -> str:
    return hashlib.sha256(json.dumps(values, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _write_scores(path: Path, key: str, values: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as output:
        temp = Path(output.name)
        try:
            json.dump({"key": key, "scores": values, "sha256": _score_digest(values)}, output, allow_nan=False)
            output.flush()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _score_one(
    teacher: Teacher, tokens: list[int], length: int, mask: list[bool], cache: Path | None, timeout: float
) -> list[float]:
    key = _cache_key(teacher, tokens, length, mask)
    path = cache / key[:2] / f"{key}.json" if cache is not None else None
    if path is not None and path.is_file():
        try:
            cached = json.loads(path.read_text())
            cached_scores = cached["scores"]
            if cached["key"] == key and len(cached_scores) == length and all(
                isinstance(score, (float, int)) and math.isfinite(score) and score <= 0
                for score in cached_scores
            ):
                digest = cached.get("sha256")
                if digest is None:
                    _write_scores(path, key, cached_scores)
                    return cached_scores
                if digest == _score_digest(cached_scores):
                    return cached_scores
        except (OSError, ValueError, TypeError, KeyError):
            pass
    request = Request(
        teacher.endpoint,
        data=json.dumps({
            "input_ids": tokens,
            "sampling_params": {"temperature": 0, "max_new_tokens": 0},
            "return_logprob": True,
            "logprob_start_len": 0,
        }).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            scores = aligned_scores(json.load(response), tokens, length, mask)
    except (HTTPError, URLError, TimeoutError, ValueError, TeacherError) as error:
        raise TeacherError(f"Teacher {teacher.name!r} scoring failed ({error})") from error
    if path is not None:
        _write_scores(path, key, scores)
    return scores


async def score_trajectory(sample, pool: TeacherPool, cache: Path | None, timeout: float = 60) -> dict:
    tokens, length, mask = trajectory_arrays(sample)
    teachers = pool.select(sample.metadata or {})
    scores = await asyncio.gather(*(
        asyncio.to_thread(_score_one, teacher, tokens, length, mask, cache, timeout)
        for teacher in teachers
    ))
    return {
        "agentic_opd": True,
        "teacher_log_probs": [math.fsum(row) / len(teachers) for row in zip(*scores)],
        "teacher_revisions": {teacher.name: teacher.revision for teacher in teachers},
        "response_token_ids": tokens[-length:],
    }


async def score_sample(sample, pool: TeacherPool, cache: Path | None, plugin: str | None = None) -> dict:
    if plugin:
        from importlib import import_module

        module, separator, name = plugin.rpartition(".")
        if not separator:
            raise ValueError("scoring plugin must be a dotted module function")
        score = getattr(import_module(module), name)
        result = await score(sample, pool, cache)
    elif pool.student_tokenizer:
        from .cross_vocab import score_native_chat

        result = await score_native_chat(sample, pool, cache)
    else:
        return await score_trajectory(sample, pool, cache)
    tokens, length, mask = trajectory_arrays(sample, text_only=False)
    if not isinstance(result, dict) or result.get("response_token_ids") != tokens[-length:]:
        raise TeacherError("scoring plugin returned mismatched response token IDs")
    scores = result.get("teacher_log_probs")
    if not isinstance(scores, list) or len(scores) != length:
        raise TeacherError("scoring plugin returned an invalid response length")
    score_mask = result.get("score_mask", mask)
    if (not isinstance(score_mask, list) or len(score_mask) != length
            or not all(type(use) is bool for use in score_mask) or not any(score_mask)
            or any(use and not original for use, original in zip(score_mask, mask))):
        raise TeacherError("score mask must be a nonempty subset of the rollout loss mask")
    if any(use and (not isinstance(value, (float, int)) or not math.isfinite(value) or value > 0)
           for use, value in zip(score_mask, scores)):
        raise TeacherError("scoring plugin returned an invalid active logprob")
    revisions = result.get("teacher_revisions")
    selected = {teacher.name: teacher.revision for teacher in pool.select(sample.metadata or {})}
    if revisions != selected:
        raise TeacherError("scoring plugin did not record the selected Teacher revisions")
    return {
        **result,
        "agentic_opd": True,
        "teacher_log_probs": [value if use else 0.0 for use, value in zip(score_mask, scores)],
    }


def apply_scores(sample, score):
    import torch

    sample.teacher_log_probs = torch.tensor(score["teacher_log_probs"], dtype=torch.float32)
    sample.metadata = {**(sample.metadata or {}), "opd_teacher_revisions": score["teacher_revisions"]}
    if "score_mask" in score:
        sample.loss_mask = [int(use) for use in score["score_mask"]]
    if "alignment" in score:
        sample.metadata["opd_teacher_alignment"] = score["alignment"]
