import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from agentic_opd import environments, slime_bridge
from agentic_opd.cli import main
from agentic_opd.environment.docker import DockerSession
from agentic_opd.environment.task import Observation, Task
from agentic_opd.slime import reward, rollout, trainer


class BoundaryTests(unittest.IsolatedAsyncioTestCase):
    def test_existing_import_paths_still_resolve(self):
        self.assertIs(environments.Task, Task)
        self.assertIs(environments.DockerSession, DockerSession)
        self.assertIs(slime_bridge.generate, rollout.generate)
        self.assertIs(slime_bridge.reward_func, reward.reward_func)
        self.assertIs(slime_bridge.post_process_rewards, reward.post_process_rewards)
        self.assertIs(slime_bridge.train, trainer.train)

    async def test_rollout_does_not_require_a_docker_session(self):
        task = Task("task-1", "Read the file", "tool_use", "unused-image", {"read": ["@shell"]})
        session = MagicMock()
        session.step.side_effect = [Observation("file contents"), Observation("", done=True)]
        session.grade.return_value = 1.0
        tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: [len(text)])
        modules = {
            "slime.rollout.sglang_rollout": SimpleNamespace(
                GenerateState=lambda args: SimpleNamespace(tokenizer=tokenizer)
            ),
            "slime.utils.http_utils": SimpleNamespace(post=AsyncMock(side_effect=[
                {"text": '{"tool":"read","arguments":{"command":"cat example"}}',
                 "meta_info": {"output_token_logprobs": [[-0.1, 10]]}},
                {"text": '{"tool":"finish"}', "meta_info": {"output_token_logprobs": [[-0.2, 11]]}},
            ])),
        }
        sample = SimpleNamespace(
            response_length=0, metadata={}, Status=SimpleNamespace(COMPLETED="completed"),
            append_response_tokens=Mock(),
        )
        args = SimpleNamespace(sglang_router_ip="localhost", sglang_router_port=8000)
        with patch.dict(sys.modules, modules):
            result = await rollout._run_episode(args, sample, {"max_new_tokens": 32}, task, session, True)

        self.assertEqual(result.reward, 1.0)
        self.assertEqual(result.status, "completed")
        self.assertEqual(
            [call.kwargs["trainable"] for call in sample.append_response_tokens.call_args_list],
            [True, False, True],
        )
        session.__enter__.assert_called_once()
        session.grade.assert_called_once()
        session.__exit__.assert_called_once()

    def test_online_entrypoint_wires_separate_hooks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / "teachers.json"
            config.write_text(json.dumps({
                "policy": "single", "default_teacher": "a",
                "teachers": {"a": {"endpoint": "http://localhost/generate", "revision": "rev"}},
            }))
            parse_args = Mock(side_effect=lambda **kwargs: list(sys.argv[1:]))
            run_train = Mock()
            modules = {
                "slime.utils.arguments": SimpleNamespace(parse_args=parse_args),
                "train": SimpleNamespace(train=run_train),
            }
            with patch.dict(sys.modules, modules), patch.object(sys, "argv", ["agentic-opd"]), patch.object(
                sys, "path", list(sys.path)
            ):
                main(["train", "--mode", "online", "--slime-root", str(root), "--teacher-config", str(config),
                      "--", "--num-rollout", "2"])
        run_train.assert_called_once()
        args = run_train.call_args.args[0]
        for flag, hook in {
            "--custom-generate-function-path": "agentic_opd.slime.rollout.generate",
            "--custom-rm-path": "agentic_opd.slime.reward.reward_func",
            "--custom-reward-post-process-path": "agentic_opd.slime.reward.post_process_rewards",
            "--custom-loss-function-path": "agentic_opd.slime.loss.sampled_token_reverse_kl",
        }.items():
            self.assertEqual(args[args.index(flag) + 1], hook)


    def test_replay_starts_at_first_manifest_unless_explicitly_resumed(self):
        for runtime, expected in (([], "0"), (["--start-rollout-id=2"], "2")):
            with self.subTest(runtime=runtime), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                run_train = Mock()
                modules = {
                    "slime.utils.arguments": SimpleNamespace(parse_args=lambda **kwargs: list(sys.argv[1:])),
                    "train": SimpleNamespace(train=run_train),
                }
                with patch.dict(sys.modules, modules), patch.object(sys, "argv", ["agentic-opd"]), patch.object(
                    sys, "path", list(sys.path)
                ), patch("agentic_opd.replay.validate_manifests", return_value=3), patch.dict("os.environ"):
                    main(["train", "--mode", "offline", "--slime-root", str(root), "--manifests", str(root),
                          "--", *runtime])
                args = run_train.call_args.args[0]
                start_flags = [arg for arg in args if arg.split("=", 1)[0] == "--start-rollout-id"]
                self.assertEqual(len(start_flags), 1)
                start = start_flags[0]
                self.assertEqual(start.split("=", 1)[1] if "=" in start else args[args.index(start) + 1], expected)
