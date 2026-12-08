"""Stable import paths for Slime training, generation, and reward hooks."""

from .slime.reward import post_process_rewards, reward_func
from .slime.rollout import generate
from .slime.trainer import train

__all__ = ["generate", "post_process_rewards", "reward_func", "train"]
