# Architecture and extension points

Agentic OPD separates task formats, environment execution, teacher scoring, and training. The environment layer imports neither Ray nor Megatron.

## Module map

| Module | Responsibility |
| --- | --- |
| `agentic_opd/cli.py` | Validate CLI options and dispatch dataset import, environment probes, training, and replay preparation |
| `agentic_opd/environment/task.py` | Define task records, observations, and the environment session protocol |
| `agentic_opd/environment/adapters.py` | Convert SWE metadata and single-container Harbor tasks |
| `agentic_opd/environment/docker.py` | Start the task container, dispatch tools, read verifier results, and remove the container |
| `agentic_opd/slime/rollout.py` | Generate student actions, append observations, and keep response tokens, log probabilities, and masks aligned |
| `agentic_opd/slime/reward.py` | Attach scored teacher log probabilities to live Slime samples |
| `agentic_opd/slime/trainer.py` | Configure online and offline entry points on the same backend |
| `agentic_opd/teachers.py` | Resolve routes, score tokens, check alignment, and cache teacher results |
| `agentic_opd/replay.py` | Materialize and validate offline replay manifests |

## Task and tool contracts

A JSONL task record contains `id`, `prompt`, `environment.image`, and optionally `family`, `tools`, `verifier`, and `metadata`. The dataset command nests the record under `metadata.agentic_task`, with task ID and family indexed separately. Use `metadata` for teacher-routing categories.

Per-task environment settings include `workdir`, `startup` as an argument vector, `docker_host`, `network`, and `tool_timeout`. The Docker adapter expects an existing image and has a task-scoped container lifecycle. It uses no network by default, drops Linux capabilities, and applies CPU, memory, and process limits. Task definitions and verifier paths are operator-controlled inputs.

`["@shell"]` registers a terminal tool. Its action accepts `{"command":"..."}`. A structured tool runs its configured command vector with JSON on stdin. It returns an object such as:

```json
{"text":"The window is open", "images":[], "done":false}
```

Images are base64 values in the tool response and bytes in the Python observation. A verifier runs after the episode. It writes a scalar to `/logs/verifier/reward.txt` or `/logs/verifier/reward.json`. A Harbor task can supply a verifier asset directory, copied into the container at verification time. Compose and multi-stage Harbor orchestration use the native harness.

To add an environment implementation, implement the context-manager lifecycle and `step(name, arguments)` / `grade()` operations in `EnvironmentSession`. A custom rollout function can choose the session it needs. Test the session without a model before connecting it to live generation.

See [Harbor task docs](https://docs.harborframework.com/tasks/overview) for dataset and verifier conventions.

## Generation and scoring plugins

A generation plugin is an async function with the Slime signature:

```python
async def generate(args, sample, sampling_params, evaluation=False):
    ...
```

Register it with `agentic-opd train --generate-plugin package.module.generate`. It returns a Slime sample containing the token sequence, response length, sampled log probabilities, and loss mask. Use the installed backend's multimodal sample fields when carrying image observations.

The teacher configuration supports `single`, `hard_route`, and `uniform`. `hard_route` uses a task metadata field and an optional default teacher. `uniform` averages the selected teachers' log probabilities for each sampled token. The built-in SGLang scorer requires matching student and teacher token vocabularies. Response token ID checks validate alignment within that contract.

For multimodal or cross-tokenizer work, register `--score-plugin package.module.score` with online training or replay preparation. The signature is:

```python
async def score(sample, pool, cache):
    ...
```

Return `response_token_ids`, `teacher_log_probs`, and `teacher_revisions`. Active log probabilities must be finite and nonpositive. The result must cover the complete student response and describe the teachers selected by the configured policy.

## Backend contract

Training uses the Slime OPD custom loss, rollout and reward hooks, replay manifest loader, and optional external SGLang weight synchronization. Use a Slime checkout that exposes these interfaces. The Slime tree in [ERNIE Research SWE-OPD](https://github.com/ernie-research/SWE-OPD/tree/ea92616fab15f56a25c652ba3c4ff1eaae52b44d/offline_opd/slime) is a source reference for the required interfaces. Set `--slime-root` to your checkout and install the Megatron and SGLang dependencies for that backend separately.

Offline batches use one manifest per rollout and SHA-256 per scored sample. Training checks each distinct artifact before starting and supplies manifests to Slime. Keep the manifest and referenced artifact paths accessible to the Ray workers. Use new output directories for distinct runs.
