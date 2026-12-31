"""macab.py ROOT WORK : macOS, three late test files with the installed files of 2026.12.18 and of the candidate, each with its own tests: what is red only in the candidate?"""
import os, re, shutil, subprocess, sys, tarfile, tempfile, time
from pathlib import Path
ROOT, W = Path(sys.argv[1]), Path(sys.argv[2]); W.mkdir(parents=True, exist_ok=True); K = Path(__file__).resolve().parent; out = {}; FA = {}; SRC = {}
F = "tests/test_chat_load_during_training.py"
def run(a, name, cmd, B, E, t=900):
    r = subprocess.run(cmd, cwd=B, env=E, capture_output=True, text=True, errors="replace", timeout=t); o = r.stdout + r.stderr; (W / f"{a}_{name}.log").write_text(o); last = next((l for l in reversed(o.splitlines()) if re.search(r"\d+ (passed|failed|error)", l)), ""); i = o.find("Fatal Python error"); out[a, name] = (r.returncode, last)
    print("NEW MLX", a, name, "code", r.returncode, "SIGNAL %d" % -r.returncode if r.returncode < 0 else "", last.strip("= "), flush=True)
    if i >= 0: [print("NEW      ", l[-230:]) for l in o[max(0, i - 700):].splitlines()[:34]]
    elif r.returncode: [print("NEW      ", l[:230]) for l in o.splitlines() if re.match(r"(FAILED|ERROR|libc|Critical|nanobind)", l)][:8]
for a, tg in (("v18", "prt_tests18.tgz"), ("new", "prt_testsnew.tgz")):
    py = str(ROOT / a / "studio/unsloth_studio/bin/python"); sp = Path(subprocess.run([py, "-c", "import importlib.util as u; print(u.find_spec('unsloth').submodule_search_locations[0])"], capture_output=True, text=True, cwd=W).stdout.strip()).parent; B = sp / "studio/backend"; tmp = Path(tempfile.mkdtemp(dir=W))
    with tarfile.open(K / tg) as t: t.extractall(tmp, filter="data")
    shutil.move(tmp / "studio/backend/tests", B / "tests"); (sp / "tests").mkdir(exist_ok=True); shutil.move(tmp / "tests/_shared", sp / "tests/_shared"); (sp / "studio/frontend").mkdir(parents=True, exist_ok=True); (sp / "studio/frontend/src").exists() or shutil.move(tmp / "studio/frontend/src", sp / "studio/frontend/src"); shutil.move(tmp / ".github", sp / ".github")
    E = {k: v for k, v in os.environ.items() if k not in ("UNSLOTH_HOME", "UNSLOTH_NO_TORCH", "UV_FIND_LINKS", "UV_CONSTRAINT")} | {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONFAULTHANDLER": "1"}; (B / "prt.ini").write_text("[pytest]\nmarkers =\n    gpu: x\n    slow: x\n    server: x\n    native_mxc: x\n    reads_real_pip_config: x\n")
    T = lambda *x: [py, "-m", "pytest", "-q", "-rf", "-p", "no:cacheprovider", "-c", str(B / "prt.ini"), "--rootdir", str(B), "--confcutdir", str(B), "--timeout", "600", *x]
    p = shutil.which("python3"); subprocess.run([p, "-m", "pip", "install", "-q", "uv"]); ins = lambda *x: subprocess.run([p, "-m", "uv", "pip", "install", "-q", "--python", py, *x], capture_output=True, text=True); r = ins("pytest<9.2", "pytest-asyncio", "pytest-timeout", "pytest-xdist", "httpx"); r.returncode and print("NEW NOTE", r.stderr[-300:])
    r = ins("torch>=2.4,<2.15", "torchvision", "transformers", "accelerate", "peft", "datasets", "sentence-transformers", "diffusers"); r.returncode and print("NEW NOTE", r.stderr[-300:])
    for f, x in (("test_chat_load_during_training.py", ["-p", "torch", "-p", "mlx.core"]), ("test_moe_cache_pageable.py", []), ("test_sandbox_files_and_storage_roots.py", [])):
        run(a, f[:-3], T(*x, "tests/" + f), B, E); o = (W / f"{a}_{f[:-3]}.log").read_text(); FA[a, f] = {re.split(r" - ", l[7:])[0].split("::", 1)[1] for l in o.splitlines() if l.startswith("FAILED")}; SRC[a, f] = (B / "tests" / f).read_text()
bad = []
for f in ("test_chat_load_during_training.py", "test_moe_cache_pageable.py", "test_sandbox_files_and_storage_roots.py"):
    n, o = FA["new", f], FA["v18", f]; more = sorted(n - o); old = [t for t in more if t.split("::")[-1].split("[")[0] in SRC["v18", f]]; print("NEW AB", f, "red in .18", len(o), "in the candidate", len(n), "in both", len(n & o), "| only in the candidate, test is in .18 too:", old, "| test is new:", [t for t in more if t not in old], flush=True); bad += old
print("NEW RESULT", "FAIL %s" % bad if bad else "PASS", flush=True); sys.exit(bool(bad))
