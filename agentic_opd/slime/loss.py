"""Sampled-token reverse KL policy gradient for Slime Python backends."""

from __future__ import annotations

import math


def sampled_token_terms(student, teacher, rollout, max_ratio: float):
    """Return the per-action surrogate, log-prob gap and bounded importance weight."""
    log_ratio = student.detach() - rollout.detach()
    ratio = log_ratio.clamp(max=math.log(max_ratio)).exp()
    gap = student.detach() - teacher.detach()
    return ratio * gap * student, gap, ratio


def sampled_token_reverse_kl(args, batch, logits, sum_of_sample_mean):
    import torch
    from slime.backends.megatron_utils.loss import (
        get_log_probs_and_entropy,
        get_rollout_top_p_logprob_kwargs,
    )

    _, logprobs = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        with_entropy=False,
        **get_rollout_top_p_logprob_kwargs(args, batch),
    )
    student = torch.cat(logprobs["log_probs"]).float()

    def aligned_log_probs(field):
        values = batch.get(field)
        if not values:
            raise ValueError(f"sampled-token OPD requires {field}")
        scores = torch.cat(values).to(student)
        if scores.shape != student.shape:
            raise ValueError(f"{field} shape {scores.shape} does not match Student shape {student.shape}")
        return scores

    teacher = aligned_log_probs("teacher_log_probs")
    rollout = aligned_log_probs("rollout_log_probs")
    eps = args.eps_clip if args.eps_clip_high is None else args.eps_clip_high
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("sampled-token OPD requires a nonnegative finite clip range")
    terms, gap, ratio = sampled_token_terms(student, teacher, rollout, max_ratio=1 + eps)
    loss = sum_of_sample_mean(terms)
    if not student.numel():
        loss = loss + 0 * logits.sum()
    return loss, {
        "loss": loss.detach(),
        "opd_reverse_kl": sum_of_sample_mean(gap).detach(),
        "opd_importance_ratio": sum_of_sample_mean(ratio).detach(),
    }
