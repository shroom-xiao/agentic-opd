from __future__ import annotations

import base64
import json
import math
import subprocess
import uuid

from .task import Observation, Task


class DockerSession:
    """Task-scoped Docker lifecycle, tool I/O and verification."""

    def __init__(self, task: Task):
        self.task = task
        self.name = f"agentic-opd-{uuid.uuid4().hex}"
        self.docker = ["docker"] if task.host is None else ["docker", "--host", task.host]

    def _run(self, *args: str, stdin: bytes | None = None, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(
            [*self.docker, *args], input=stdin, capture_output=True, check=check, timeout=self.task.timeout,
        )

    def __enter__(self) -> DockerSession:
        try:
            self._run(
                "run", "-d", "--name", self.name, "--pull=never", "--network", self.task.network, "--init",
                "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit", "256",
                "--memory", "2g", "--cpus", "2", "--workdir", self.task.workdir,
                "--entrypoint", self.task.startup[0], self.task.image, *self.task.startup[1:],
            )
        except BaseException:
            try:
                self._run("rm", "-f", self.name, check=False)
            except (OSError, subprocess.TimeoutExpired):
                pass
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        result = self._run("rm", "-f", self.name, check=False)
        if result.returncode and exc is None:
            raise RuntimeError(f"Docker cleanup failed for {self.name}: {result.stderr.decode(errors='replace')}")

    def _exec(self, argv: list[str], stdin: bytes | None = None, check: bool = True) -> subprocess.CompletedProcess:
        return self._run("exec", "-i", "--workdir", self.task.workdir, self.name, *argv, stdin=stdin, check=check)

    def step(self, name: str, arguments: dict) -> Observation:
        if name == "finish":
            return Observation("", done=True)
        argv = self.task.tools.get(name)
        if argv is None:
            return Observation(f"Unknown tool {name!r}")
        if argv == ["@shell"]:
            command = arguments.get("command")
            if not isinstance(command, str):
                return Observation("terminal expects a string command")
            execution = self._exec(["sh", "-lc", command], check=False)
            output = (execution.stdout + execution.stderr).decode(errors="replace")
            return Observation(f"exit={execution.returncode}\n{output[:20000]}")
        execution = self._exec(argv, stdin=json.dumps(arguments).encode(), check=False)
        if execution.returncode:
            message = execution.stderr.decode(errors="replace")
            return Observation(f"Tool failed with exit {execution.returncode}\n{message[:20000]}")
        result = json.loads(execution.stdout)
        return Observation(
            text=str(result.get("text", ""))[:20000],
            images=tuple(base64.b64decode(image, validate=True) for image in result.get("images", [])),
            done=result.get("done", False) is True,
        )

    def grade(self) -> float | None:
        if not self.task.verifier:
            return None
        if self.task.verifier_assets is not None:
            self._exec(["mkdir", "-p", "/tests"])
            self._run("cp", f"{self.task.verifier_assets}/.", f"{self.name}:/tests/")
        self._exec(list(self.task.verifier))
        for filename in ("reward.txt", "reward.json"):
            result = self._exec(["cat", f"/logs/verifier/{filename}"], check=False)
            if result.returncode == 0:
                value = json.loads(result.stdout)
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError("verifier must return a finite scalar reward")
                return float(value)
        raise ValueError("verifier did not produce a scalar reward")
