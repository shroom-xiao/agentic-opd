# Contributing

Contributions to task adapters, environment sessions, teacher scorers, tests, and documentation are welcome.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

Use the [module map](docs/architecture.md) to pick the interface to extend. Keep task and environment code usable without Ray, Megatron, or GPU packages. For scoring changes, cover alignment and mask handling. For replay changes, use small fixtures and verify corrupt artifacts are rejected.

## Before opening a pull request

- Include the command and minimal inputs that reproduce the behavior.
- Add a focused regression test for behavior you change. Use the Docker smoke tests for changes to container lifecycle or tool I/O.
- For training changes, include the backend revision and the outcome of a short run. For changes to weight synchronization, verify that the next rollout used the updated student.
- Keep experiments reproducible with small examples. Keep model weights, large datasets, secrets, logs, and generated checkpoints out of Git.
- Update the command examples or extension contract when a user-facing interface changes.
