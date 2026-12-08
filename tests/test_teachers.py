import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agentic_opd.teachers import TeacherError, TeacherPool, aligned_scores, score_trajectory


class ScoringTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_cache_supports_three_teachers_and_all_policies(self):
        calls = []

        def respond(request, timeout):
            name = request.full_url.rsplit("/", 1)[1]
            calls.append(name)
            tokens = json.loads(request.data)["input_ids"]
            score = {"a": -0.5, "b": -1.5, "c": -2.5}[name]
            rows = [[None, tokens[0]]] + [[score, token] for token in tokens[1:]]
            return io.BytesIO(json.dumps({"meta_info": {"input_token_logprobs": rows}}).encode())

        with tempfile.TemporaryDirectory() as directory, patch("agentic_opd.teachers.urlopen", respond):
            root = Path(directory)
            path = root / "teachers.json"
            sample = SimpleNamespace(
                tokens=[6, 7, 8, 9], response_length=3,
                rollout_log_probs=[-1, -1, 0], loss_mask=[1, 1, 0],
                metadata={"category": "feature"},
            )
            common = {
                "teachers": {name: {
                    "endpoint": f"http://127.0.0.1/{name}", "revision": name + "-revision",
                } for name in "abc"},
                "metadata_key": "category", "default_teacher": "a", "category_routes": {"feature": "c"},
            }
            for policy, expected in (("uniform", -1.5), ("single", -0.5), ("hard_route", -2.5)):
                path.write_text(json.dumps({**common, "policy": policy}))
                result = await score_trajectory(sample, TeacherPool.load(path), root / "cache")
                self.assertEqual(result["teacher_log_probs"], [expected, expected, 0])
            self.assertCountEqual(calls, ["a", "b", "c"])

    def test_active_token_mismatch_is_rejected(self):
        raw = {"meta_info": {"input_token_logprobs": [[None, 1], [-1, 20]]}}
        with self.assertRaisesRegex(TeacherError, "token IDs"):
            aligned_scores(raw, [1, 2], 1, [True])


if __name__ == "__main__":
    unittest.main()
