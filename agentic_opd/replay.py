from __future__ import annotations

import asyncio
import hashlib
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from .teachers import TeacherPool, score_sample


def _indexed_batches(directory: Path) -> dict[int, Path]:
    batches = {}
    for path in directory.glob("rollout_*.pt"):
        match = re.fullmatch(r"rollout_(\d+)\.pt", path.name)
        if match:
            index = int(match[1])
            if index in batches:
                raise ValueError(f"duplicate rollout index {index}")
            batches[index] = path
    if sorted(batches) != list(range(len(batches))) or not batches:
        raise ValueError(f"{directory} must contain consecutive batches starting at rollout_0.pt")
    return batches


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sample_paths(manifest: Path, blob: dict):
    base = manifest.resolve().parent
    if blob["format"] == "offline_opd_sample_manifest_v2":
        root = blob.get("sample_root")
        if not isinstance(root, str) or Path(root).is_absolute():
            raise ValueError(f"invalid sample root in {manifest}")
        base = (base / root).resolve()
    allow_external = blob.get("allow_external_sample_symlinks", False)
    if type(allow_external) is not bool:
        raise ValueError(f"invalid sample symlink policy in {manifest}")
    for name in blob["sample_files"]:
        if not isinstance(name, str) or Path(name).is_absolute():
            raise ValueError(f"invalid sample path in {manifest}: {name!r}")
        logical_path = Path(os.path.abspath(base / name))
        resolved = logical_path.resolve()
        if not logical_path.is_relative_to(base) or (not allow_external and not resolved.is_relative_to(base)):
            raise ValueError(f"sample escapes its declared root: {name!r} in {manifest}")
        yield resolved


def validate_manifests(directory: Path) -> int:
    import torch

    batches = _indexed_batches(directory)
    verified = {}
    for index, path in batches.items():
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(blob, dict):
            raise ValueError(f"invalid Phase 3 manifest: {path}")
        files = blob.get("sample_files", [])
        digests = blob.get("sample_sha256", [])
        indices = blob.get("sample_indices")
        if (
            blob.get("format") not in {"offline_opd_sample_manifest_v1", "offline_opd_sample_manifest_v2"}
            or blob.get("rollout_id") != index
            or not isinstance(files, list)
            or not files
            or not isinstance(indices, list)
            or len(indices) != len(files)
            or not isinstance(digests, list)
            or len(digests) != len(files)
            or any(not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest) for digest in digests)
        ):
            raise ValueError(f"invalid Phase 3 manifest or sample digest: {path}")
        for sample, expected in zip(_sample_paths(path, blob), digests):
            if sample not in verified:
                verified[sample] = _file_digest(sample)
            if verified[sample] != expected:
                raise ValueError(f"sample digest mismatch: {sample}")
    return len(batches)


async def _score_batches(
    source: Path, stage: Path, pool: TeacherPool, cache: Path | None, plugin: str | None
) -> int:
    import torch
    from slime.utils.types import Sample

    batches = _indexed_batches(source)
    sample_id = 0
    (stage / "samples").mkdir()
    for batch_id in range(len(batches)):
        blob = torch.load(batches[batch_id], map_location="cpu", weights_only=False)
        rows = blob.get("samples")
        if not rows or blob.get("rollout_id") != batch_id:
            raise ValueError(f"invalid Phase 1 batch {batches[batch_id]}")
        samples = [Sample.from_dict(row) for row in rows]
        paths, digests, indices = [], [], []
        for sample in samples:
            score = await score_sample(sample, pool, cache, plugin)
            sample.teacher_log_probs = torch.tensor(score["teacher_log_probs"], dtype=torch.float32)
            if not isinstance(sample.reward, (int, float)):
                sample.reward = float((sample.metadata or {}).get("environment_reward", 0.0))
            sample.metadata = {**(sample.metadata or {}), "opd_teacher_revisions": score["teacher_revisions"]}
            path = stage / "samples" / f"{sample_id:08d}.pt"
            torch.save({"format": "offline_opd_scored_sample_v1", "index": sample_id, "sample": sample.to_dict()}, path)
            paths.append(str(path.relative_to(stage)))
            digests.append(_file_digest(path))
            indices.append(sample_id)
            sample_id += 1
        torch.save({
            "format": "offline_opd_sample_manifest_v1", "rollout_id": batch_id,
            "sample_files": paths, "sample_indices": indices, "sample_sha256": digests,
            "trainable_tokens": sum(sample.effective_response_length for sample in samples),
        }, stage / f"rollout_{batch_id}.pt")
    return len(batches)


def prepare(
    source: Path, target: Path, slime_root: Path, config: Path, cache: Path | None, plugin: str | None = None
) -> int:
    sys.path.insert(0, str(slime_root.resolve()))
    pool = TeacherPool.load(config)
    if target.exists():
        raise FileExistsError(f"output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=target.parent, prefix=f".{target.name}."))
    try:
        batches = asyncio.run(_score_batches(source, stage, pool, cache, plugin))
        stage.rename(target)
        return batches
    finally:
        if stage.exists():
            shutil.rmtree(stage)
