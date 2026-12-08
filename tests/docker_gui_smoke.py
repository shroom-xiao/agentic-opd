import os
import shlex
import time
from pathlib import Path

from agentic_opd.environments import DockerSession, Task


def main():
    window = (Path(__file__).parent / "gui/window.py").read_text()
    desktop = "Xvfb :99 -screen 0 640x480x24 & sleep 1; exec python -c " + shlex.quote(window)
    task = Task.from_record({
        "id": "desktop-keyboard", "prompt": "Type hello in the GUI terminal", "family": "computer_use",
        "environment": {
            "image": os.environ.get("AGENTIC_OPD_GUI_SMOKE_IMAGE", "agentic-opd-gui-smoke:local"),
            "startup": ["sh", "-c", desktop],
        },
        "tools": {"computer": ["python", "/usr/local/bin/gui_tool.py"]},
        "verifier": ["sh", "-c", 'mkdir -p /logs/verifier; for n in 1 2 3; do test -f gui-result && break; sleep 1; done; test "$(cat gui-result)" = hello && echo 1 > /logs/verifier/reward.txt'],
    })
    with DockerSession(task) as sandbox:
        deadline = time.monotonic() + 20
        while True:
            screen = sandbox.step("computer", {"action": "screenshot"})
            if screen.images:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(screen.text)
            time.sleep(0.5)
        assert screen.images[0].startswith(b"\x89PNG\r\n\x1a\n") and len(screen.images[0]) > 100
        while True:
            typed = sandbox.step("computer", {"action": "type", "text": "hello"})
            if typed.text == "sent keyboard input":
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(typed.text)
            time.sleep(0.5)
        assert sandbox.grade() == 1.0
        print(f"PASS real desktop screenshot ({len(screen.images[0])} bytes), keyboard input, Docker verifier")


if __name__ == "__main__":
    main()
