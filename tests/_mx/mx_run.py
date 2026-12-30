"""The matrix runner of the second multi-GPU round (temp/FAM/MX/BRIEF_1229.md).
    MX_ROOT=<unsloth tree> python mx_run.py OUT CELLS [-j N]
CELLS: a file (or - for stdin) with one cell per line: family trainer format layout [key=value ...], for example
    qwen3 sft 4bit cp=2
    gemma4_moe grpo 4bit pp=2 force=1                     # force=1: go on where only the test is missing ("no test"); force=all: past a rule too
    qwen3 sft 4bit fsdp=2 args={"optim":"adamw_8bit"} load={"offload_layers":1} peft={"use_dora":true} env={"UNSLOTH_X":"1"} route=cpu tag=dora
layout: one | dp=2 | fsdp=2 (both = plain torchrun, fsdp sets UNSLOTH_PARALLEL="fsdp=1") | tp=2 | pp=2 | cp=2 | ep=2 | ep=2,pp=2 ... (anything UNSLOTH_PARALLEL takes; processes are counted from it, np=4 overrides)
Every cell is compared with one process on the same rows (gradient accumulation = number of data parallel rows). One line per cell in OUT/results.txt:
    right | wrong | crash | refused | hang, family, trainer, format, layout, then numbers or the message."""
import concurrent.futures as cf, glob, json, os, signal, socket, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.abspath(sys.argv[1] if __name__ == "__main__" else os.environ["MX_OUT"]); ROOT = os.environ["MX_ROOT"]
os.makedirs(OUT + "/models", exist_ok=True)
def parse(line):
    f, t, fmt, lay, *kv = line.split(" ", 4) if line.count(" ") >= 4 else line.split(); c = dict(family=f, trainer=t, fmt=fmt)
    if kv:
        s, dec = kv[0].strip(), json.JSONDecoder()
        while s:
            k, _, s = s.partition("=")
            try: v, n = dec.raw_decode(s)
            except ValueError: n = len(s.split(" ")[0]); v = s[:n]
            c[k.strip()] = v; s = s[n:].strip()
    sizes = {k: int(v) for k, v in (p.split("=") for p in lay.split(",") if "=" in p)}
    fs = "fsdp" in sizes; rows = 1; world = 1
    for a in ("tp", "pp", "cp"): world *= sizes.get(a, 1)
    data = max(sizes.get("dp", 1), sizes.get("ep", 1), sizes["fsdp"] if fs and sizes["fsdp"] > 1 else 1)
    world = int(c.pop("np", world * data)); others = 1
    for a in ("tp", "pp", "cp"): others *= sizes.get(a, 1)
    rows = world // others
    parts = [f"{k}={v}" for k, v in sizes.items() if k != "fsdp"] + (["fsdp=1"] if fs else [])
    if fs and rows > 1 and "dp" not in sizes and "ep" not in sizes and others > 1: parts.insert(0, f"dp={rows}")
    return c, lay, world, rows, None if lay in ("one", "dp=2", "dp=4") else ",".join(parts)
def port():
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); return s.getsockname()[1]
def launch(c, name, world, layout, limit):
    for _ in range(3):  # another job on the machine may take the port between the choice and the start
        how = launch_once(c, name, world, layout, limit)
        if world == 1 or "EADDRINUSE" not in open(f"{OUT}/{name}.log", errors="replace").read(): break
    return how
def launch_once(c, name, world, layout, limit):
    c = dict(c, name=name, layout=layout or ""); env = {k: v for k, v in os.environ.items() if not k.startswith(("UNSLOTH_", "RANK", "WORLD_SIZE", "LOCAL_", "MASTER_")) or k in ("UNSLOTH_IS_PRESENT",)}
    env.update(MX_ROOT=ROOT, OMP_NUM_THREADS="1", UNSLOTH_COMPILE_LOCATION=f"{OUT}/cc_{name}", UNSLOTH_DISABLE_STATISTICS="1", TOKENIZERS_PARALLELISM="false", PYTHONPATH=os.pathsep.join([ROOT, env.get("PYTHONPATH", "")]))
    if "MX_GPU" not in os.environ: env["CUDA_VISIBLE_DEVICES"] = ""
    elif world == 1: env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]  # one process, one card
    if layout: env["UNSLOTH_PARALLEL"] = layout
    cmd = [sys.executable] + (["-m", "torch.distributed.run", "--nproc-per-node", str(world), "--master-port", str(port())] if world > 1 else []) + [HERE + "/mx_cell.py", OUT, json.dumps(c)]
    with open(f"{OUT}/{name}.log", "w") as log:
        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=OUT, start_new_session=True)
        try: p.wait(limit)
        except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait(); return "hang"
    return "exit"
def load(name, world):
    r = []
    for k in range(world):
        try: r.append(json.load(open(f"{OUT}/{name}.{k}.json")))
        except Exception: r.append(None)
    return r
def tensors(name, part="saved"):
    from safetensors.torch import load_file
    t = {}
    for f in sorted(glob.glob(f"{OUT}/{name}_{part}/*.safetensors")): t.update(load_file(f))
    return {k: v.nan_to_num(nan=float('nan'), posinf=1.0, neginf=-1.0) if v.is_floating_point() and v.isinf().any() else v for k, v in t.items()}  # Gemma 4's audio limits are +-inf: inf - inf is no difference
refs = {}
def plain(c):  # plain_ref=1: the reference is one process without offload_layers
    if not c.get("plain_ref"): return c
    c = {k: v for k, v in c.items() if k not in ("plain_ref", "free_mb", "must_copy")}; c["load"] = {k: v for k, v in c.get("load", {}).items() if k not in ("offload_layers", "prefetch_depth", "device_map_planner_kwargs")}; return c
def key(c, rows): return json.dumps([{k: v for k, v in plain(c).items() if k not in ("force", "tag", "resume")}, rows], sort_keys=True)
def slug(*a): return "".join(ch if ch.isalnum() or ch in "=.-" else "_" for ch in "_".join(map(str, a)))[:110]
LIMIT = int(os.environ.get("MX_LIMIT", "480"))
def reference(c, rows, name):
    c = {k: v for k, v in plain(c).items() if k not in ("force", "tag", "resume")}; c["ga"] = int(c.get("ga", 1)) * rows
    if "steps_per_generation" in c.get("args", {}): c["args"] = dict(c["args"], steps_per_generation=c["args"]["steps_per_generation"] * rows)
    how = launch(c, name, 1, None, LIMIT); return name, how, load(name, 1)[0]
def show(l): return "[" + " ".join(f"{x:.4f}" for x in l) + "]"
def judge(line, i, ref):
    c, lay, world, rows, layout = parse(line); name = slug(i, c["family"], c["trainer"], c["fmt"], lay, c.get("tag", "")); head = f"{c['family']} {c['trainer']} {c['fmt']} {lay}" + (f" [{c['tag']}]" if c.get("tag") else "")
    rn, how, one = ref.result()
    if lay == "one": return f"{'right' if one and one['kind'] == 'ok' else (one or {}).get('kind', how)} | {head} | " + (f"loss {show(one['loss'])} ran {one.get('ran')} loaded {json.dumps(one.get('loaded'))}" if one and one["kind"] == "ok" else f"{(one or {}).get('stage')} {(one or {}).get('message', 'no result, see ' + rn + '.log')}")
    how = launch(c, name, world, layout, LIMIT); R = load(name, world)
    if c.get("resume") and all(r and r["kind"] == "ok" for r in R): how = launch(dict(c, resume=2), name, world, layout, LIMIT); R = load(name, world)
    got = [r for r in R if r]
    answers = [k["answer"] + ("/" + k["status"] if k.get("status") else "") for r in got[:1] for k in r["checks"]]; asked = got[0]["checks"][-1]["query"] if got and got[0]["checks"] else {}
    tail = f" | check {'no test' if any(x.startswith('no test') for x in answers) else answers[-1] if answers else 'not asked'}"  # any "no test" stops a user, also when a later question passes
    bad = [r for r in got if r["kind"] != "ok"]
    if bad or len(got) < world:
        k = "hang" if how == "hang" else "crash" if any(r["kind"] == "crash" for r in bad) or not bad else "refused"
        r = next((r for r in bad if r["kind"] == k), bad[0] if bad else None)
        return f"{k} | {head} | at {r and r['stage']}: {(r or {}).get('message') or 'no result, see ' + name + '.log'} {(r or {}).get('where', '')}{tail}".replace("\n", " ")
    if not one or one["kind"] != "ok": return f"no-reference | {head} | one process: {(one or {}).get('stage')} {(one or {}).get('message', how)}{tail}".replace("\n", " ")
    import collections as co
    ga = int(c.get("ga", 1)); A = c.get("args", {}); spg = A.get("steps_per_generation", ga); win = max(spg // ga, 1) * A.get("num_iterations", 1)
    def drawn(rs, share):
        t = co.defaultdict(co.Counter)
        for x in rs:
            for step, keys in x["rows"]: t[step // win].update(keys if isinstance(keys, list) else [keys])
        return t
    w, g = drawn([one], 1), drawn(got, 1); steps = sorted(set(w) | set(g)); m = {round(sum(g[s].values()) / max(sum(w[s].values()), 1), 3) for s in steps}
    f = next(iter(m)) if len(m) == 1 else 0; ok = f >= 1 and all(g[s] == co.Counter({k: v * f for k, v in w[s].items()}) for s in steps) and not any(isinstance(k, str) or k < 0 for s in steps for k in w[s])
    sets = lambda t: " ".join("{" + ",".join(map(str, sorted(t[s], key=str))) + "}" for s in steps)
    l = max((abs(x - y) for x, y in zip(got[0]["loss"], one["loss"])), default=float("nan"))
    return f"{'right' if ok else 'wrong'} | {head} | rows per window of {win} step(s), layout: {sets(g)} | one process: {sets(w)} | copies {sorted(m)} loss {show(got[0]['loss'])} one {show(one['loss'])} max diff {l:.1e}{tail}".replace("\n", " ")
def cells(text): return [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith("#")]
def models(fams):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "UNSLOTH_IS_PRESENT": "1", "UNSLOTH_FORCE_CPU": "1", "UNSLOTH_DISABLE_CPU_FALLBACK": "0"}
    r = subprocess.run([sys.executable, HERE + "/mx_models.py", OUT, *sorted(fams)], env=env, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 and "FAILED" not in r.stdout else f"MODEL NOT MADE {r.stdout[-300:]} {r.stderr[-2500:]}"
def reference_for(c, rows, submit):
    k = key(c, rows)
    if k not in refs: refs[k] = submit(reference, c, rows, slug("ref", len(refs), c["family"], c["trainer"], c["fmt"], rows))
    return refs[k]
def main():
    J = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 2
    lines = cells(sys.stdin.read() if sys.argv[2] == "-" else open(sys.argv[2]).read())
    print(models({l.split()[0] for l in lines}), flush=True); out = open(OUT + "/results.txt", "a")
    with cf.ThreadPoolExecutor(J) as ex, cf.ThreadPoolExecutor(J) as ex1:
        todo = []
        for i, l in enumerate(lines):
            c, lay, world, rows, _ = parse(l); todo.append(ex.submit(judge, l, i, reference_for(c, rows, ex1.submit)))
        for f, l in zip(todo, lines):
            try: r = f.result()
            except Exception as e: r = f"runner-fault | {l} | {type(e).__name__}: {e}"
            print("CELL " + r, flush=True); out.write(r + "\n"); out.flush()
if __name__ == "__main__": main()
