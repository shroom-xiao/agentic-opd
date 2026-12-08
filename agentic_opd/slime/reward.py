from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from ..teachers import TeacherPool, score_sample


@lru_cache(maxsize=16)
def _pool(path: str) -> TeacherPool:
    return TeacherPool.load(Path(path))


async def reward_func(args, sample, **kwargs):
    cache = Path(args.agentic_teacher_cache) if args.agentic_teacher_cache else None
    return await score_sample(sample, _pool(args.agentic_teacher_config), cache, args.agentic_score_plugin)


def post_process_rewards(args, samples):
    import torch

    for sample in samples:
        reward = sample.reward
        if not isinstance(reward, dict) or reward.get("agentic_opd") is not True:
            if sample.remove_sample or not sample.effective_response_length:
                sample.teacher_log_probs = torch.zeros(sample.response_length)
                continue
            raise ValueError(f"missing Teacher scores for sample {sample.index}")
        sample.teacher_log_probs = torch.tensor(reward["teacher_log_probs"], dtype=torch.float32)
        sample.metadata = {**(sample.metadata or {}), "opd_teacher_revisions": reward["teacher_revisions"]}
    rewards = [0.0] * len(samples)
    return rewards, rewards
