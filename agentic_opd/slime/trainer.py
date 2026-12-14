from __future__ import annotations

import os
import sys

from ..teachers import TeacherPool


def _extra_args(parser):
    parser.add_argument("--agentic-teacher-config")
    parser.add_argument("--agentic-teacher-cache")
    parser.add_argument("--agentic-score-plugin")
    return parser


def train(entry_args) -> None:
    root = str(entry_args.slime_root.resolve())
    sys.path.insert(0, root)
    from slime.utils.arguments import parse_args
    from train import train as slime_train

    arguments = list(entry_args.runtime_args)
    if arguments and arguments[0] == "--":
        arguments.pop(0)
    managed = {
        "--opd-loss-type", "--loss-type", "--custom-loss-function-path",
        "--debug-train-only", "--load-debug-rollout-data", "--agentic-teacher-config",
        "--agentic-teacher-cache", "--agentic-score-plugin", "--custom-rm-path", "--custom-reward-post-process-path",
        "--custom-generate-function-path", "--opd-type", "--opd-id-topk", "--rm-url",
    }
    if any(argument.split("=", 1)[0] in managed for argument in arguments):
        raise ValueError("managed OPD options are selected by agentic-opd train")
    arguments += [
        "--opd-loss-type", "token_reverse_kl", "--opd-id-topk", "0",
        "--loss-type", "custom_loss",
        "--custom-loss-function-path", "agentic_opd.slime.loss.sampled_token_reverse_kl",
    ]
    if entry_args.mode == "online":
        if entry_args.teacher_config is None or entry_args.manifests is not None:
            raise ValueError("online mode requires --teacher-config")
        pool = TeacherPool.load(entry_args.teacher_config)
        if pool.student_tokenizer and not (entry_args.generate_plugin or entry_args.score_plugin):
            raise ValueError("online cross-tokenizer scoring requires a rollout plugin that records native chat turns")
        arguments += [
            "--opd-type", "sglang", "--agentic-teacher-config", str(entry_args.teacher_config.resolve()),
            "--rm-url", next(iter(pool.teachers.values())).endpoint,
            "--custom-rm-path", "agentic_opd.slime.reward.reward_func",
            "--custom-reward-post-process-path", "agentic_opd.slime.reward.post_process_rewards",
            "--custom-generate-function-path", entry_args.generate_plugin or "agentic_opd.slime.rollout.generate",
        ]
        if entry_args.teacher_cache:
            arguments += ["--agentic-teacher-cache", str(entry_args.teacher_cache.resolve())]
        if entry_args.score_plugin:
            arguments += ["--agentic-score-plugin", entry_args.score_plugin]
    else:
        if entry_args.manifests is None or entry_args.teacher_config or entry_args.generate_plugin or entry_args.score_plugin:
            raise ValueError("offline training requires --manifests from a scored run")
        from ..replay import validate_manifests

        count = validate_manifests(entry_args.manifests)
        if not any(argument.split("=", 1)[0] == "--num-rollout" for argument in arguments):
            arguments += ["--num-rollout", str(count)]
        if not any(argument.split("=", 1)[0] == "--start-rollout-id" for argument in arguments):
            arguments += ["--start-rollout-id", "0"]
        os.environ["OFFLINE_OPD_REQUIRE_SAMPLE_DIGEST"] = "1"
        arguments += [
            "--debug-train-only", "--load-debug-rollout-data",
            str(entry_args.manifests.resolve() / "rollout_{rollout_id}.pt"),
        ]
    sys.argv = [sys.argv[0], *arguments]
    slime_train(parse_args(add_custom_arguments=_extra_args))
