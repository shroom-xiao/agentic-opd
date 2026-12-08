from __future__ import annotations

import asyncio
import json
import sys

from ..environment.docker import DockerSession
from ..environment.task import EnvironmentSession, Observation, Task


async def generate(args, sample, sampling_params, evaluation=False):
    """Route SWE and generic Docker rollouts through the same slime entry point."""
    metadata = sample.metadata or {}
    row = metadata.get("agentic_task")
    if row is None and "ds" in metadata:
        from examples.coding_agent_opd.generate import generate as generate_swe

        return await generate_swe(args, sample, sampling_params, evaluation=evaluation)
    if row is None:
        from slime.rollout.sglang_rollout import generate as generate_text

        return await generate_text(args, sample, sampling_params)
    task = Task.from_record(row)
    return await _run_episode(args, sample, sampling_params, task, DockerSession(task), evaluation)


async def _run_episode(args, sample, sampling_params, task: Task, session: EnvironmentSession, evaluation):
    from slime.rollout.sglang_rollout import GenerateState
    from slime.utils.http_utils import post

    if sample.response_length:
        raise ValueError("generic Docker episodes do not support partial rollout resume")
    state = GenerateState(args)
    tool_names = ", ".join([*task.tools, "finish"])
    prompt = (
        f"{task.prompt}\nAvailable tools: {tool_names}. "
        'Return one JSON object like {"tool":"name","arguments":{}} per turn.\nAssistant: '
    )
    sample.tokens = state.tokenizer.encode(prompt, add_special_tokens=False)
    sample.metadata = {
        **task.metadata, **(sample.metadata or {}), "instance_id": task.id, "agentic_task_family": task.family,
    }
    sample.prompt = prompt
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    params = {**sampling_params, "stop": ["\n"], "skip_special_tokens": True}
    startup = asyncio.create_task(asyncio.to_thread(session.__enter__))
    try:
        await asyncio.shield(startup)
    except asyncio.CancelledError:
        try:
            await startup
        except Exception:
            pass  # DockerSession already cleared a failed startup.
        else:
            await asyncio.to_thread(session.__exit__, *sys.exc_info())
        raise
    try:
        for _ in range(task.max_turns):
            limit = getattr(args, "rollout_max_context_len", None)
            remaining = limit - len(sample.tokens) if limit else params["max_new_tokens"]
            if remaining <= 0:
                sample.status = sample.Status.TRUNCATED
                break
            result = await post(url, {
                "input_ids": sample.tokens, "return_logprob": True,
                "sampling_params": {**params, "max_new_tokens": min(remaining, params["max_new_tokens"])},
            })
            info = result["meta_info"]
            rows = info["output_token_logprobs"]
            if not rows:
                raise RuntimeError("Student returned no tokens for an active Docker episode")
            sample.append_response_tokens(
                args, tokens=[row[1] for row in rows], log_probs=[row[0] for row in rows],
                meta_info=info, text=result["text"], trainable=True,
            )
            try:
                action = json.loads(result["text"].strip())
                name = action["tool"]
                arguments = action.get("arguments", {})
                if not isinstance(name, str) or not isinstance(arguments, dict):
                    raise ValueError("invalid tool name or arguments")
            except (ValueError, TypeError, KeyError, AttributeError):
                observation = Observation("Return a JSON object with a tool name and arguments.")
            else:
                observation = await asyncio.to_thread(session.step, name, arguments)
            if observation.images:
                raise ValueError("use a multimodal rollout plugin for image observations")
            if observation.done:
                sample.status = sample.Status.COMPLETED
                break
            text = f"\nTool {json.dumps(observation.text, ensure_ascii=False)}\nAssistant: "
            observation_tokens = state.tokenizer.encode(text, add_special_tokens=False)
            if limit and len(sample.tokens) + len(observation_tokens) >= limit:
                sample.status = sample.Status.TRUNCATED
                break
            sample.append_response_tokens(
                args, tokens=observation_tokens, trainable=False, update_terminal_info=False,
            )
        else:
            sample.status = sample.Status.TRUNCATED
        reward = await asyncio.to_thread(session.grade)
        if reward is not None:
            sample.metadata["environment_reward"] = reward
        if evaluation:
            sample.reward = reward if reward is not None else 0.0
        return sample
    finally:
        await asyncio.to_thread(session.__exit__, *sys.exc_info())
