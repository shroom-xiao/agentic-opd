# Agentic OPD

面向工具调用任务的 on-policy distillation 框架。SGLang 负责 Student 采样和 Teacher 前向，slime/Ray 编排，Megatron 执行参数更新。

## 快速开始

在项目根目录执行：

```bash
python -m pip install -e .
docker pull python:3.11-slim-bookworm
agentic-opd probe --task examples/minimal/task.json --actions examples/minimal/actions.jsonl
agentic-opd dataset --input examples/minimal/tasks.jsonl --output tasks.jsonl
```

`probe` 在独立 Docker 容器中执行工具和 verifier，无需 GPU。示例完成时，reward 为 `1.0`。

## 接入方式

| 入口 | 用法 |
| --- | --- |
| 自定义任务 | 使用 JSONL 声明镜像、工作目录、工具和判分方式 |
| SWE | 用 `dataset --swe` 转换 SWE 元数据，并提供容器里的 verifier |
| Terminal-Bench | 用 `dataset --harbor` 导入单容器任务，提供预构建镜像 |
| Computer use | Docker 工具返回截图和动作结果，训练时通过 VLM rollout 和 Teacher 打分插件接入 |

SGLang 生成动作，环境返回观察。模型生成 token 保存采样 logprob 并参与训练，工具观察作为上下文，loss mask 为 0。Online 使用更新后的 Student 采下一批，Offline 使用已保存的轨迹和打分清单。二者共用 Teacher 路由、缓存和训练后端。

[训练命令](../README.md#training) · [架构与扩展接口](architecture.md) · [贡献指南](../CONTRIBUTING.md)
