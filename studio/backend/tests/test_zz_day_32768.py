# Throwaway: the scripted day and the page tests on a CI machine.
import glob
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

pytestmark = [pytest.mark.timeout(1400), pytest.mark.allow_network]

HERE = Path(__file__).resolve()
BACKEND = HERE.parents[1]
PAGES = BACKEND.parent / "frontend"


def run(cmd, cwd, env, keep, timeout = 2400):
    done = subprocess.run(cmd, cwd = cwd, env = env, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, timeout = timeout)
    text = done.stdout.decode("utf-8", "replace")
    print("\n".join(line[:400] for line in text.splitlines() if re.search(keep, line)))
    return done.returncode, text


@pytest.mark.parametrize("ctx", [32768])
def test_day(ctx, tmp_path):
    tok = tmp_path / "tok"
    tok.mkdir()
    for name in ("tokenizer.json", "chat_template.jinja"):
        urllib.request.urlretrieve(f"https://huggingface.co/Qwen/Qwen3.5-4B/resolve/main/{name}", tok / name)
    env = {**os.environ, "CLAW_TMP": str(tmp_path), "M_DISTINCT": "1", "PYTHONUNBUFFERED": "1"}
    env = {k: v for k, v in env.items() if not k.startswith("PYTEST")}
    cmd = [sys.executable, str(HERE.parent / "_day.py"), "--backend", str(BACKEND), "--tok", str(tok), "--ctx", str(ctx), "--fill", "0", "--work", "14"]
    code, text = run(cmd, str(BACKEND), env, r"^SUMMARY|^RES|^Traceback|Error")
    right = [tuple(map(int, m)) for m in re.findall(r"right (\d+)/(\d+)", text)]
    assert code == 0 and sum(b for _, b in right) == 13, text[-3000:]
    assert all(a == b for a, b in right), right
    print("DAY", right)
