# Cross-tokenizer scoring for native chat turns

Install the scoring extra into the Slime environment with `pip install -e '.[cross-vocab]'`. Point the Teacher configuration at the Student and Teacher checkpoint tokenizers and an SGLang `/generate` endpoint that returns input token log probabilities. Set `revision` to the immutable checkpoint revision served by the endpoint before using a score cache. Set `reasoning_effort` on a Teacher if its chat template requires an explicit setting. Cross-tokenizer scoring supports a single Teacher or a category route that selects one Teacher per sample.

Each rollout sample contains one assistant turn. Under `metadata.native_chat`, include the OpenAI-format `messages`, `assistant`, `finish_reason`, and optional `tools`. Keep the exact Student token IDs and sampled log probabilities in the normal Slime sample fields. The scorer renders the history and sampled assistant action with the Teacher template, then scores the resulting Teacher token IDs. A pair must share the same vocabulary entry and occupy the same span within an equal-text region. The loss mask keeps only aligned Student positions that were already trainable. The scored sample records both the number aligned and the number originally trainable.

A turn with no aligned tokens or coverage below the configured `min_alignment_rate` fails preparation with the sample index and coverage. The threshold is optional. Online use requires a rollout plugin that produces the same native chat records.

## DeepSWE replay

Use [Datacurve DeepSWE](https://github.com/datacurve-ai/deep-swe) tasks and run fresh Student episodes under the native task runner. The SWE-OPD native recorder supports a Qwen3.8-27B OpenAI-compatible vLLM endpoint when launched with `native_chat_replay.py relay --model Qwen3.8-27B`. Export completed episodes with `native_chat_replay.py export` into the Slime rollout format. Prepare a contiguous source of `rollout_0.pt`, `rollout_1.pt` and subsequent files. Results on any DeepSWE tasks used for training are training-set results.

Copy [the example Teacher configuration](../examples/teachers-cross-vocab.json) and update its paths, endpoint and checkpoint revision. Then score the sampled Qwen3.8-27B turns with DeepSeek-V4.1-Flash and train through Agentic OPD.

```bash
agentic-opd prepare-replay --slime-root "$SLIME_DIR" \
  --source "$RUN/phase1" --output "$RUN/scored" \
  --teacher-config "$RUN/teachers.json" --teacher-cache "$RUN/teacher-cache"

agentic-opd train --mode offline --slime-root "$SLIME_DIR" \
  --manifests "$RUN/scored" -- \
  --hf-checkpoint "$QWEN_HF" --load "$QWEN_MEGATRON" \
  --save "$RUN/checkpoints" --use-wandb --use-tensorboard "${SLIME_ARGS[@]}"
```

Supply the model architecture, optimizer, distributed placement, batch size, and monitoring paths in `SLIME_ARGS` for your Slime and Megatron version. The offline trainer uses the fixed Student trajectories from this collection. Run a fresh collection from the updated Student for each subsequent distillation round.

The sampled-token reverse-KL gradient uses the detached difference between Student and Teacher
log probabilities to weight the Student log-probability gradient on aligned actions. For replay
the detached importance weight is the current Student probability divided by the recorded
rollout probability, capped at one plus Slime's upper clip range. TensorBoard logs the surrogate
loss, the sampled log-probability gap, and the importance ratio separately.
