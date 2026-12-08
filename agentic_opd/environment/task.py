from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Observation:
    text: str
    images: tuple[bytes, ...] = ()
    done: bool = False


@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    family: str
    image: str
    tools: dict[str, list[str]]
    workdir: str = "/workspace"
    startup: tuple[str, ...] = ("sh", "-c", "while :; do sleep 3600; done")
    verifier: tuple[str, ...] = ()
    verifier_assets: Path | None = None
    host: str | None = None
    network: str = "none"
    timeout: int = 60
    max_turns: int = 8
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_record(cls, row: dict, base: Path = Path(".")) -> Task:
        environment = row["environment"]
        startup = environment.get("startup", cls.startup)
        verifier = row.get("verifier", ())
        if (
            not isinstance(startup, (list, tuple)) or not startup
            or not isinstance(verifier, (list, tuple))
            or not all(isinstance(part, str) for part in (*startup, *verifier))
        ):
            raise ValueError("startup and verifier must be argument vectors")
        task = cls(
            id=row["id"], prompt=row["prompt"], family=row.get("family", "custom"),
            image=environment["image"], tools=row.get("tools", {}),
            workdir=environment.get("workdir", "/workspace"),
            startup=tuple(startup),
            verifier=tuple(verifier),
            verifier_assets=(base / row["verifier_assets"]).resolve() if row.get("verifier_assets") else None,
            host=environment.get("docker_host"), network=environment.get("network", "none"),
            timeout=environment.get("tool_timeout", 60),
            max_turns=row.get("max_turns", 8), metadata=row.get("metadata", {}),
        )
        if any(not isinstance(value, str) or not value.strip() for value in (task.id, task.prompt, task.image)):
            raise ValueError("task ID, prompt and Docker image must be nonempty strings")
        if task.image.startswith("-") or not task.workdir.startswith("/"):
            raise ValueError("invalid Docker image or container working directory")
        if not isinstance(task.network, str) or not task.network or task.network == "host" or ":" in task.network:
            raise ValueError("use an existing named Docker network or none")
        if type(task.timeout) is not int or task.timeout < 1 or type(task.max_turns) is not int or task.max_turns < 1:
            raise ValueError("tool_timeout and max_turns must be positive integers")
        for name, argv in task.tools.items():
            if not name or not isinstance(argv, list) or not argv or not all(isinstance(part, str) for part in argv):
                raise ValueError(f"invalid command for tool {name!r}")
        return task



class EnvironmentSession(Protocol):
    """Lifecycle and actions used by the rollout loop."""

    def __enter__(self) -> EnvironmentSession: ...

    def __exit__(self, exc_type, exc, traceback) -> None: ...

    def step(self, name: str, arguments: dict) -> Observation: ...

    def grade(self) -> float | None: ...
