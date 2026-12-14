# Agentic OPD

On-policy distillation for tool-using language models, with online and offline training through the same Slime/Megatron backend. Agentic OPD connects task environments to SGLang rollouts and teacher scoring. It provides task adapters, sampled-token supervision, and replay manifests.

[中文说明](docs/README.zh-CN.md) · [Architecture](docs/architecture.md) · [Contributing](CONTRIBUTING.md)

| Component | What it supports |
| --- | --- |
| Environments | Docker-backed shell and structured tools, SWE metadata, single-container Harbor tasks, and custom task records |
| Teachers | Single teacher, category routing, or uniform averaging of sampled-token log probabilities across configured teachers |
| Online training | Fresh rollouts, teacher scoring, student updates, and weight synchronization for the next rollout |
| Offline training | Score saved rollouts, generate checksummed replay manifests, and train without a live teacher |
| Extension points | Custom rollout functions and scoring plugins, including adapters for image observations or different tokenizers |

## Quickstart

Run a task, invoke a tool, and verify its output without a GPU. You need Python and a reachable Docker daemon.

```bash
git clone https://github.com/shroom-xiao/agentic-opd.git
cd agentic-opd
python -m pip install -e .
docker pull python:3.11-slim-bookworm

agentic-opd probe \
  --task examples/minimal/task.json \
  --actions examples/minimal/actions.jsonl

agentic-opd dataset \
  --input examples/minimal/tasks.jsonl \
  --output tasks.jsonl
```

The probe writes the result of a small calculation inside a fresh container. The verifier returns `reward: 1.0` when the file is correct. The second command converts the same task into the Slime input format.

The package requires Python 3.9 or later. Harbor import requires Python 3.11 or later. GPU training additionally requires a compatible Slime/Ray/Megatron environment, SGLang for live generation or scoring, and model checkpoints.

## How it works

```mermaid
flowchart LR
    Task[Task records or dataset adapters] --> Env[Environment session]
    Env --> Rollout[Live SGLang student rollout]
    Replay[Saved student rollouts] --> Scoring
    Rollout --> Scoring[Teacher selection and token scoring]
    Scoring <--> Cache[Per-teacher score cache]
    Scoring --> Train[Slime / Megatron sampled-token OPD]
    Train --> Checkpoint[Student checkpoint]
    Train -. Online weight synchronization .-> Rollout
```

A task record describes the instruction, container image, named tools, and verifier. Each rollout gets its own environment session. Model-generated response tokens retain their sampled log probabilities. Tool observations are appended as context with a zero loss mask. The verifier produces a task reward. The teacher supplies the separate distillation signal.

The built-in rollout loop handles text observations. The Docker adapter can also return image bytes. Use a multimodal rollout plugin and a compatible scoring plugin to train on those observations. The included GUI test exercises X11 screenshot and keyboard transport.

## Training

Run the following commands inside the Slime training environment. Set `SLIME_DIR` to the Slime source tree and ensure the package and teacher configuration are visible to Ray workers. The arguments after `--` are passed to Slime.

### Online

```bash
agentic-opd train --mode online --slime-root "$SLIME_DIR" \
  --teacher-config examples/teachers.json --teacher-cache score-cache -- \
  --prompt-data tasks.jsonl --input-key prompt --label-key label \
  --start-rollout-id 0 --num-rollout 2 \
  --actor-num-nodes 1 --actor-num-gpus-per-node 1 \
  --hf-checkpoint "$HF_MODEL" --load "$MEGATRON_CHECKPOINT" \
  --save "$OUTPUT_CHECKPOINT"
```

The example shows how the project wires training. Supply the Slime model architecture, rollout placement, batch size, optimizer, and distributed parameters for your model. For external SGLang students, configure `--rollout-external-engine-addrs` and the weight synchronization transport. Disk synchronization uses a directory shared by trainer and rollout workers.

### Offline

```bash
agentic-opd prepare-replay --slime-root "$SLIME_DIR" \
  --source rollouts --output manifests \
  --teacher-config examples/teachers.json --teacher-cache score-cache

agentic-opd train --mode offline --slime-root "$SLIME_DIR" \
  --manifests manifests -- \
  --actor-num-nodes 1 --actor-num-gpus-per-node 1 \
  --hf-checkpoint "$HF_MODEL" --load "$MEGATRON_CHECKPOINT" \
  --save "$OUTPUT_CHECKPOINT"
```

Prepare replay from trusted Slime `rollout_0.pt`, `rollout_1.pt`, and subsequent files. Only load replay files you trust, as Slime uses Python object serialization. Teacher cache keys include the model revision, token sequence, and loss mask. Cached scores can be reused across routing strategies.

For different Student and Teacher tokenizers, see the [native chat scoring guide](docs/cross-vocab.md), which includes a DeepSWE replay configuration for Qwen3.8-27B and DeepSeek-V4.1-Flash.

## Develop

```bash
python -m pip install -e .
python -m unittest discover -s tests -v

docker pull python:3.11-slim-bookworm
python tests/docker_smoke.py
docker build -t agentic-opd-gui-smoke:local tests/gui
python tests/docker_gui_smoke.py
```

Start with the [module map and extension contracts](docs/architecture.md) to add an environment, a teacher scorer, or a dataset adapter. See the [contribution guide](CONTRIBUTING.md) for testing expectations.

## License

[MIT](LICENSE)
