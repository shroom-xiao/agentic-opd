import json
import tempfile
from pathlib import Path

from agentic_opd.environments import DockerSession, Task, harbor_task, swe_docker_record


def main():
    image = "python:3.11-slim-bookworm"
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        (path / "tests").mkdir()
        (path / "instruction.md").write_text("Write the sum of 2 and 3 into /app/answer.\n")
        (path / "task.toml").write_text("[verifier]\ntimeout_sec = 25\n")
        (path / "tests/test.sh").write_text(
            'set -eu\nmkdir -p /logs/verifier\ntest "$(cat /app/answer)" = 5\n'
            "echo 1 > /logs/verifier/reward.txt\n"
        )
        harbor = harbor_task(path, image)
        with DockerSession(harbor) as sandbox:
            assert sandbox.step("terminal", {"command": "echo 5 > answer"}).text.startswith("exit=0")
            assert sandbox.grade() == 1.0
        print("PASS Terminal-Bench Harbor-format fixture, Docker command and native verifier")

    driver = (
        "import base64,json,struct,sys,zlib; "
        "a=json.load(sys.stdin); "
        "chunk=lambda t,d: struct.pack('!I',len(d))+t+d+struct.pack('!I',zlib.crc32(t+d)); "
        "rgb=bytes(a.get('rgb',[0,0,0])); "
        "png=b'\\x89PNG\\r\\n\\x1a\\n'+chunk(b'IHDR',struct.pack('!2I5B',1,1,8,2,0,0,0))"
        "+chunk(b'IDAT',zlib.compress(b'\\x00'+rgb))+chunk(b'IEND',b''); "
        "print(json.dumps({'text':'tool payload accepted','images':[base64.b64encode(png).decode()]}))"
    )
    task = Task.from_record({
        "id": "tool-and-image", "prompt": "Run a JSON tool", "family": "custom",
        "environment": {"image": image}, "tools": {"computer": ["python", "-c", driver]},
    })
    with DockerSession(task) as sandbox:
        result = sandbox.step("computer", {"rgb": [255, 0, 0]})
        assert result.text == "tool payload accepted" and result.images[0].startswith(b"\x89PNG")
        assert sandbox.step("finish", {}).done
    print("PASS custom JSON tool invocation and binary PNG observation through the Docker bridge")

    legacy_row = {
        "prompt": "Fix a Python function",
        "metadata": {"workdir": "/workspace", "opd_task_category": "bug",
                     "ds": {"instance_id": "swe-shape", "image": image}},
    }
    verifier = ["sh", "-c", "mkdir -p /logs/verifier; python smoke_test.py && echo 1 > /logs/verifier/reward.txt"]
    task = Task.from_record(swe_docker_record(legacy_row, verifier))
    assert task.metadata["opd_task_category"] == "bug"
    with DockerSession(task) as sandbox:
        assert sandbox.step("terminal", {"command": "printf 'def add(a,b): return a-b\n' > sum.py"}).text.startswith("exit=0")
        assert sandbox.step("terminal", {"command": "sed -i 's/a-b/a+b/' sum.py; printf 'from sum import add\nassert add(2,3) == 5\n' > smoke_test.py"}).text.startswith("exit=0")
        assert sandbox.grade() == 1.0
    print("PASS SWE-shaped code-edit-and-test fixture through the same Docker runtime")


if __name__ == "__main__":
    main()
