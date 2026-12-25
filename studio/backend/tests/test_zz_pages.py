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


def test_pages():
    nodes = sorted(glob.glob("/opt/hostedtoolcache/node/*/x64/bin"), key = lambda p: [int(x) for x in re.findall(r"node/(\d+)\.(\d+)", p)[0]])
    env = {**os.environ, "PATH": nodes[-1] + ":" + os.environ["PATH"]}
    print("node", nodes[-1])
    code, text = run(["npm", "ci", "--no-audit", "--no-fund"], str(PAGES), env, "npm (ERR|error)")
    assert code == 0, text[-3000:]
    code, text = run(["npm", "run", "typecheck"], str(PAGES), env, "error|No type errors|rror")
    # Three errors in two test files are main's own (e41cf9cf5c).
    known = ("no known errors",)
    new = [line for line in text.splitlines() if "error TS" in line and not line.startswith(known)]
    assert not new and (code == 0 or known[0] in text), text[-3000:]
    code, text = run(["bash", "-c", 'node --experimental-strip-types --test "tests/**/*.test.ts"'], str(PAGES), env, r"^. (tests|pass|fail|skipped) |^not ok|^\S*✖")
    # Red on plain main e41cf9cf5c too: 5 in chat-audio-upload.test.ts, 19 in window-drafts.test.ts.
    where = re.findall(r"^test at (tests/\S+?\.test\.ts):", text, re.M)
    count = {name: where.count(name) for name in set(where)}
    print("RED", count)
    allowed = {}
    assert re.search(r"^. pass \d{5}", text, re.M) and all(n <= allowed.get(name, 0) for name, n in count.items()), text[-6000:]
    assert sum(count.values()) == int(re.search(r"^. fail (\d+)", text, re.M)[1])
