from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from .environment.adapters import harbor_task, swe_docker_record
from .environment.docker import DockerSession
from .environment.task import Task


def _read_jsonl(path: Path):
    with path.open() as input_file:
        for line in input_file:
            if line.strip():
                yield json.loads(line)


def dataset(args) -> None:
    from dataclasses import asdict

    if args.harbor:
        if not args.image:
            raise ValueError("--harbor requires --image")
        task = harbor_task(args.harbor, args.image, args.docker_host)
        row = asdict(task)
        row["verifier_assets"] = str(task.verifier_assets)
        row["environment"] = {
            "image": task.image, "workdir": task.workdir, "docker_host": task.host,
            "tool_timeout": task.timeout, "startup": task.startup, "network": task.network,
        }
        for name in ("image", "workdir", "host", "network", "timeout", "startup"):
            del row[name]
        rows = [row]
    elif args.swe:
        if not args.swe_verifier:
            raise ValueError("--swe requires --swe-verifier with the in-image verifier command")
        verifier = shlex.split(args.swe_verifier)
        rows = [swe_docker_record(row, verifier, args.image) for row in _read_jsonl(args.swe)]
    else:
        rows = list(_read_jsonl(args.input))
    records = []
    for row in rows:
        task = Task.from_record(row, args.input.parent if args.input else Path("."))
        if task.verifier_assets:
            row["verifier_assets"] = str(task.verifier_assets)
        records.append({
            "prompt": task.prompt, "label": "",
            "metadata": {
                **task.metadata, "instance_id": task.id, "agentic_task_family": task.family, "agentic_task": row,
            },
        })
    if not records:
        raise ValueError("dataset has no tasks")
    with args.output.open("x") as destination:
        for row in records:
            destination.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Prepared {len(records)} task(s) at {args.output}")


def probe(args) -> None:
    task = Task.from_record(json.loads(args.task.read_text()), args.task.parent)
    observed = []
    with DockerSession(task) as environment:
        for action in _read_jsonl(args.actions):
            result = environment.step(action["tool"], action.get("arguments", {}))
            observed.append({"text": result.text, "images": len(result.images), "done": result.done})
            if result.done:
                break
        reward = environment.grade()
    print(json.dumps({"task_id": task.id, "observations": observed, "reward": reward}, ensure_ascii=False))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="agentic-opd")
    commands = parser.add_subparsers(dest="command", required=True)

    trainer = commands.add_parser("train", help="Run live or replay OPD through the same slime trainer")
    trainer.add_argument("--slime-root", type=Path, required=True)
    trainer.add_argument("--mode", choices=("online", "offline"), required=True)
    trainer.add_argument("--teacher-config", type=Path)
    trainer.add_argument("--teacher-cache", type=Path)
    trainer.add_argument("--manifests", type=Path)
    trainer.add_argument("--generate-plugin")
    trainer.add_argument("--score-plugin")

    replay = commands.add_parser("prepare-replay", help="Score stored rollouts and publish replay manifests")
    replay.add_argument("--slime-root", type=Path, required=True)
    replay.add_argument("--source", type=Path, required=True)
    replay.add_argument("--output", type=Path, required=True)
    replay.add_argument("--teacher-config", type=Path, required=True)
    replay.add_argument("--teacher-cache", type=Path)
    replay.add_argument("--score-plugin")

    converter = commands.add_parser("dataset", help="Normalize a Docker task dataset for slime")
    origin = converter.add_mutually_exclusive_group(required=True)
    origin.add_argument("--input", type=Path)
    origin.add_argument("--harbor", type=Path)
    origin.add_argument("--swe", type=Path, help="SWE rows with existing slime metadata")
    converter.add_argument("--swe-verifier", help="in-image SWE verifier as a quoted argv string")
    converter.add_argument("--image")
    converter.add_argument("--docker-host")
    converter.add_argument("--output", type=Path, required=True)

    sandbox = commands.add_parser("probe", help="Run scripted actions in a real task container")
    sandbox.add_argument("--task", type=Path, required=True)
    sandbox.add_argument("--actions", type=Path, required=True)

    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        boundary = argv.index("--")
        runtime_args, argv = argv[boundary + 1:], argv[:boundary]
    else:
        runtime_args = []
    args = parser.parse_args(argv)
    if runtime_args and args.command != "train":
        parser.error("only train accepts backend flags after --")
    if args.command == "train":
        from .slime.trainer import train

        args.runtime_args = runtime_args
        train(args)
    elif args.command == "prepare-replay":
        from .replay import prepare

        count = prepare(
            args.source, args.output, args.slime_root, args.teacher_config, args.teacher_cache, args.score_plugin
        )
        print(f"Published {count} scored batch manifest(s) at {args.output}")
    elif args.command == "dataset":
        dataset(args)
    else:
        probe(args)


if __name__ == "__main__":
    main()
