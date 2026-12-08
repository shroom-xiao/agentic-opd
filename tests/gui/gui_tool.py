import base64
import json
import subprocess
import sys


def main():
    action = json.load(sys.stdin)
    kind = action["action"]
    if kind == "screenshot":
        data = subprocess.check_output(["import", "-window", "root", "png:-"])
        print(json.dumps({"images": [base64.b64encode(data).decode()]}))
    elif kind == "type":
        window = subprocess.check_output(["xdotool", "search", "--name", "AgenticOPD"], text=True).splitlines()[0]
        subprocess.run(["xdotool", "windowfocus", window], check=True)
        subprocess.run(["xdotool", "type", "--clearmodifiers", "--", action["text"]], check=True)
        subprocess.run(["xdotool", "key", "Return"], check=True)
        print(json.dumps({"text": "sent keyboard input"}))
    else:
        raise ValueError(f"unsupported GUI action {kind!r}")


if __name__ == "__main__":
    main()
