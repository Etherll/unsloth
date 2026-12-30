# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
import concurrent.futures as cf, os, sys, tempfile
from pathlib import Path
import pytest
HERE = Path(__file__).resolve().parent; PART = Path(__file__).stem.rsplit("_", 1)[1]
os.environ["MX_ROOT"] = str(HERE.parent); os.environ["MX_OUT"] = tempfile.mkdtemp(); os.environ.setdefault("MX_LIMIT", "300"); os.environ["UNSLOTH_IS_PRESENT"] = "1"
L = HERE / "_mx" / "layers.txt"; os.environ["MX_LAYERS"] = L.read_text().strip() if L.exists() else "4"
sys.path.insert(0, str(HERE / "_mx")); import mx_run  # noqa: E402
LINES = mx_run.cells((HERE / "_mx" / f"cells_{PART}.txt").read_text())
class Now:
    def __init__(self, fn, *a): self.v = fn(*a)
    def result(self): return self.v
@pytest.mark.parametrize("i", range(len(LINES)))
def test_cell(i, record_property):
    line = LINES[i]; made = mx_run.models({line.split()[0]})
    c, lay, world, rows, _ = mx_run.parse(line)
    if "NOT MADE" in made: record_property("cell", f"runner-fault | {line} | model: " + made[-400:].replace("\n", " ")); record_property("log", made); return
    try: r = mx_run.judge(line, i, mx_run.reference_for(c, rows, Now))
    except Exception as e: r = f"runner-fault | {line} | {type(e).__name__}: {e} {made[-300:]}"
    record_property("cell", r)
    if r.startswith(("wrong", "crash", "hang", "no-ref", "runner")):
        logs = sorted(Path(os.environ["MX_OUT"]).glob(("ref*" if r.startswith("no-ref") else f"{i}_*") + ".log"), key=os.path.getmtime)[-1:]
        text = "\n".join(p.read_text(errors="replace") for p in logs); at = text.find("Traceback"); ranks = "".join(f"\n== process {p.name.split('.')[-2]}\n" + p.read_text(errors="replace")[-3500:] for p in sorted(Path(os.environ["MX_OUT"]).glob(f"{i}_*.trace")))
        record_property("log", (ranks or text[max(at, 0):][:5000]) + "\n...\n" + text[-1500:])
