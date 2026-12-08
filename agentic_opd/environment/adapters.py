from __future__ import annotations

import math
from pathlib import Path

from .task import Task


def swe_docker_record(row: dict, verifier: list[str], image: str | None = None) -> dict:
    """Translate the existing slime SWE metadata to the generic Docker schema."""
    metadata = row["metadata"]
    source = metadata.get("ds", {})
    task_id = metadata.get("instance_id") or source.get("instance_id")
    prompt = metadata.get("problem_statement") or source.get("problem_statement") or row.get("prompt")
    task_image = image or metadata.get("image") or source.get("image")
    workdir = metadata.get("workdir") or source.get("workdir")
    if not task_id or not isinstance(prompt, str) or not task_image or not workdir or not verifier:
        raise ValueError("SWE Docker conversion requires instance ID, instruction, image, workdir and verifier")
    return {
        "id": task_id, "family": "swe", "prompt": prompt,
        "environment": {"image": task_image, "workdir": workdir},
        "tools": {"terminal": ["@shell"]}, "verifier": verifier,
        "metadata": {key: value for key, value in metadata.items() if key != "ds"},
    }


def harbor_task(path: Path, image: str, docker_host: str | None = None) -> Task:
    """Map a single-container Harbor task to its original verifier."""
    path = path.resolve()
    import tomllib

    config = tomllib.loads((path / "task.toml").read_text())
    if not (path / "tests/test.sh").is_file():
        raise ValueError("Harbor compatibility requires tests/test.sh")
    if any((path / "environment" / name).is_file() for name in ("docker-compose.yaml", "docker-compose.yml", "compose.yaml")):
        raise ValueError("this Harbor adapter expects one prebuilt image")
    timeout = float(config.get("verifier", {}).get("timeout_sec", 300))
    return Task(
        id=path.name, prompt=(path / "instruction.md").read_text(), family="terminal_bench",
        image=image, tools={"terminal": ["@shell"]}, workdir="/app",
        verifier=("bash", "/tests/test.sh"), verifier_assets=path / "tests",
        host=docker_host, timeout=max(1, math.ceil(timeout)), metadata={"source": "harbor"},
    )
