import asyncio
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agentic_opd.cross_vocab import align_turn
from agentic_opd.teachers import TeacherError, TeacherPool, score_sample


class Tokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.strings = {value: key for key, value in vocab.items()}

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping=False):
        tokens = []
        offsets = []
        stop = 0
        while stop < len(text):
            token = max((key for key in self.vocab if text.startswith(key, stop)), key=len)
            tokens.append(self.vocab[token])
            offsets.append((stop, stop + len(token)))
            stop += len(token)
        return {"input_ids": tokens, "offset_mapping": offsets}

    def decode(self, ids, *, skip_special_tokens):
        return "".join(self.strings[token_id] for token_id in ids)

    def convert_ids_to_tokens(self, token_id):
        return self.strings[token_id]

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        prefix = "P"
        return prefix if add_generation_prompt else prefix + messages[-1]["content"]


class CrossVocabTests(unittest.TestCase):
    def setUp(self):
        self.student = Tokenizer({"a": 1, "b": 2, "cd": 3, "e": 4})
        self.teacher = Tokenizer({"P": 10, "a": 11, "b": 12, "c": 13, "d": 14, "e": 15})
        self.sample = SimpleNamespace(
            index=5, tokens=[0, 1, 2, 3, 4], response_length=4, loss_mask=[1, 0, 1, 1],
            rollout_log_probs=[-3, -4, -2, -6],
            metadata={"native_chat": {
                "messages": [{"role": "user", "content": "task"}],
                "assistant": {"role": "assistant", "content": "abcde"},
                "finish_reason": "stop",
            }},
        )
        self.config = {
            "policy": "single", "default_teacher": "teacher", "student_tokenizer": "student",
            "teachers": {"teacher": {"endpoint": "http://localhost/generate", "revision": "v1", "tokenizer": "teacher"}},
        }

    def test_equal_spans_need_one_token_in_each_vocabulary(self):
        self.assertEqual(align_turn(self.student, self.teacher, [1, 2, 3, 4], [11, 12, 13, 14, 15], "abcde"),
                         [(0, 0), (1, 1), (3, 4)])

    def test_scores_teacher_ids_and_masks_unaligned_or_inactive_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "teachers.json"
            config.write_text(json.dumps(self.config))
            pool = TeacherPool.load(config)
            cache = root / "cache"
            with patch("agentic_opd.cross_vocab._tokenizer", side_effect=[self.student, self.teacher] * 2), \
                 patch("agentic_opd.teachers.urlopen") as request:
                request.return_value = nullcontext(SimpleNamespace(read=lambda: json.dumps({
                    "meta_info": {"input_token_logprobs": [[None, 10], [-1, 11], [None, 12],
                                                         [None, 13], [None, 14], [-6, 15]]}
                })))
                result = asyncio.run(score_sample(self.sample, pool, cache))
                self.assertEqual(asyncio.run(score_sample(self.sample, pool, cache)), result)
                request.assert_called_once()
                self.assertEqual(json.loads(request.call_args.args[0].data)["input_ids"], [10, 11, 12, 13, 14, 15])
            self.assertEqual(result["teacher_log_probs"], [-1, 0, 0, -6])
            self.assertEqual(result["score_mask"], [True, False, False, True])
            self.assertEqual(result["alignment"], {"aligned_tokens": 2, "trainable_tokens": 3})

    def test_insufficient_alignment_fails_before_requesting_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "teachers.json"
            config.write_text(json.dumps({**self.config, "min_alignment_rate": 0.75}))
            pool = TeacherPool.load(config)
            with patch("agentic_opd.cross_vocab._tokenizer", side_effect=[self.student, self.teacher]), \
                 patch("agentic_opd.teachers.urlopen") as request:
                with self.assertRaisesRegex(TeacherError, "aligned 2/3"):
                    asyncio.run(score_sample(self.sample, pool, None))
                request.assert_not_called()
