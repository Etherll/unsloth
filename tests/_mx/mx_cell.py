"""One user script per trainer for every layout: `UNSLOTH_PARALLEL="cp=2" torchrun --nproc-per-node 2 mx_cell.py OUT '{"family": "qwen3", "trainer": "sft"}'`.
On a machine without a GPU the loaders of the GPU route run on CPU tensors (route = "gpu", tests/version_compat shim) or Unsloth's CPU backend (route = "cpu")."""
import faulthandler, inspect, json, os, sys, time, traceback
faulthandler.dump_traceback_later(int(os.environ.get("MX_STACKS_AFTER", "420")), exit=True)
OUT, C = sys.argv[1], json.loads(sys.argv[2])
C = {**dict(family="qwen3", trainer="sft", fmt="4bit", route="gpu", steps=3, bs=2, gc="unsloth", force=False, args={}, load={}, peft={}, env={}), **C}
ROOT = os.environ["MX_ROOT"]; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), ROOT, ROOT + "/tests", ROOT + "/tests/version_compat"]
rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
name = C["name"]; res = dict(rank=rank, checks=[], stage="import"); T0 = time.time()
def done(kind, **kw):
    res.update(kind=kind, sec=round(time.time() - T0, 1), **kw)
    json.dump(res, open(f"{OUT}/{name}.{rank}.json", "w"), default=str); sys.stdout.flush(); sys.stderr.flush(); os._exit(0 if kind == "ok" else 1)
try:
    os.environ.update({k: str(v) for k, v in C["env"].items()})
    if C["fmt"] == "4bit": os.environ.setdefault("UNSLOTH_CPU_LOAD_IN_4BIT", "1"); os.environ.setdefault("UNSLOTH_NF4_HYBRID_EXPERTS_ONLY", "1")  # what a card that has room picks for Qwen3.5 / Qwen4 MoE
    import torch
    REAL_COMPILE = torch.compile; torch.set_num_threads(1); GPU = torch.cuda.is_available()
    if not GPU and C["route"] == "gpu":
        import test_trl_fake_train_cpu as cpu, pytest
        _is = cpu._is_cuda_dev; cpu._is_cuda_dev = lambda d: type(d) is int or (isinstance(d, (str, torch.device)) and _is(d))
        cpu._fake_cpu_gpu(pytest.MonkeyPatch())
        def under_meta(f):  # the shim's factories pass device = None on, which misses the meta context of a load
            def g(*a, **k):
                if k.get("device") is None and not isinstance(k.get("out"), torch.Tensor): k["device"] = torch.arange(1).device
                return f(*a, **k)
            return g
        for n in ("zeros", "ones", "empty", "full", "randn", "rand"): setattr(torch, n, under_meta(getattr(torch, n)))
        import torch.distributed as _d, torch.distributed.device_mesh as _dm; _mesh = _dm.init_device_mesh  # every mesh on the CPU, or FSDP2 and TP disagree
        _d.init_device_mesh = _dm.init_device_mesh = lambda device_type, *a, **k: _mesh("cpu" if device_type == "cuda" else device_type, *a, **k)
    elif not GPU:
        os.environ["UNSLOTH_FORCE_CPU"] = "1"
    import unsloth, transformers, trl, datasets, torch.distributed as dist
    from unsloth import FastLanguageModel, FastModel
    assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(ROOT)), unsloth.__file__
    if not GPU:
        if C["route"] == "gpu": torch.compile = cpu._eager_compile
        import torch.amp.autocast_mode as _am; _ac = _am.autocast.__init__  # float32 everywhere: with Transformers 4.57.6 one process turned bf16 autocast on by itself, the layouts did not
        def _off(self, *x, **k): _ac(self, *x, **k); self._enabled = False
        _am.autocast.__init__ = _off
        for n in ("wait_event", "record_event"):  # block swap (offload_layers) orders its copies with these
            if not hasattr(torch.cuda.Stream, n): setattr(torch.cuda.Stream, n, lambda self, e=None: e)
        if C.get("compile"):  # real graphs: aot_eager stands in for inductor
            os.environ.update(UNSLOTH_COMPILE_DISABLE="0", TORCHDYNAMO_DISABLE="0", TORCH_COMPILE_DISABLE="0")  # a CPU import turned them off
            from torch._dynamo.backends.debugging import aot_eager as aot; res["graphs"] = 0
            def counted(gm, inputs, **k): res["graphs"] += 1; return aot(gm, inputs)
            def compiled(fn=None, **k):
                k.pop("options", None); k.pop("mode", None); k["backend"] = counted
                return REAL_COMPILE(fn, **k) if fn is not None else (lambda f: REAL_COMPILE(f, **k))
            torch.compile = compiled; torch._dynamo.config.suppress_errors = False
        torch._dynamo.config.disable = not C.get("compile")
        if world > 1 and not dist.is_initialized(): 
            import datetime; dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=150))
        r = sys.modules.get("unsloth._cpu_init")
        if r is not None and hasattr(r, "_refuse_cpu_cp"): r._refuse_cpu_cp = lambda *a, **k: None  # these ranks stand in for GPUs
        import unsloth.context_parallel as _cp; _cp.DEVICE_TYPE_TORCH = "cpu"
        for m in list(sys.modules.values()):  # bitsandbytes without its CUDA kernels turns 4-bit off; its CPU ones are enough here
            if getattr(m, "__name__", "").startswith("unsloth") and getattr(m, "ALLOW_BITSANDBYTES", None) is False: m.ALLOW_BITSANDBYTES = True
        import unsloth.kernels.swiglu as sw  # this Triton kernel has no CPU path of its own
        fg = sw.swiglu_DWf_DW_dfg_kernel
        for m in list(sys.modules.values()):
            for n in [n for n, v in list(getattr(m, "__dict__", {}).items()) if v is fg]: setattr(m, n, lambda DW, e, g: sw._DWf_DW_dfg_traced(DW, e, g))
        import unsloth_zoo.temporary_patches.moe_utils as mu  # Gemma 4's experts compute in bf16 even for float32 rows: keep float32, or that rounding hides the layout
        real = getattr(mu, "moe_compute_dtype", None)
        for m in list(sys.modules.values()):
            if real is not None and getattr(m, "moe_compute_dtype", None) is real: m.moe_compute_dtype = lambda h: h.dtype if h.dtype == torch.float32 else real(h)
    # what the capability table is asked, and what it answers
    from unsloth import parallel_capabilities as pc
    _check = pc.check
    def check(query, *a, **k):
        import dataclasses
        entry = dict(query={f.name: getattr(query, f.name) for f in dataclasses.fields(query) if getattr(query, f.name) != f.default}); res["checks"].append(entry)
        try: _check(query, *a, **k); entry["answer"] = "runs"; entry["status"] = pc.cell_status(query)[0]
        except NotImplementedError as e:
            entry["answer"] = "no test" if "no numeric parity" in str(e) else "rule"; entry["message"] = str(e)[:600]
            if not (C["force"] and (entry["answer"] == "no test" or C["force"] == "all")): raise
    pc.check = check
    for m in list(sys.modules.values()):
        if getattr(m, "__name__", "").startswith("unsloth.") and getattr(m, "check", None) is _check: m.check = check
    if C.get("free_mb"):  # offload_layers = "auto" on a tiny model: the planner reads this much free memory
        import unsloth_zoo.memory_budget as MB; _usable = MB.cuda_reusable_bytes; MB.cuda_reusable_bytes = lambda *a, **k: (min(_usable(*a, **k)[0], int(C["free_mb"] * 2**20)), _usable(*a, **k)[1])
    res["stage"] = "load"; torch.manual_seed(0)
    F = FastLanguageModel if C["family"] in ("qwen3", "llama", "qwen3_moe") else FastModel
    F = dict(FLM=FastLanguageModel, FM=FastModel, FVM=unsloth.FastVisionModel).get(C.get("loader"), F)
    full = C["fmt"] == "full"
    model, tok = F.from_pretrained(f"{OUT}/models/{C['family']}", max_seq_length=64, dtype=None if C.get("dtype") == "auto" else torch.float32, load_in_4bit=C["fmt"] == "4bit", full_finetuning=full, **({"device_map": {"": "cpu"}} if world == 1 and not GPU else {}), **C["load"])
    if not full:
        lora = dict(r=8, lora_alpha=16, use_gradient_checkpointing=C["gc"], random_state=3407)
        if F is FastLanguageModel: lora["target_modules"] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        else: lora["finetune_vision_layers"] = False
        model = F.get_peft_model(model, **{**lora, **C["peft"]})
    res["model"] = type(model).__name__; tok = getattr(tok, "tokenizer", tok)
    if tok("w100 w200")["input_ids"][-2:] != [100, 200]:  # transformers rebuilds the tiny word tokenizer as the family's own class
        tok = transformers.PreTrainedTokenizerFast.from_pretrained(f"{OUT}/models/{C['family']}"); assert tok("w100 w200")["input_ids"][-2:] == [100, 200]
    common = dict(output_dir=f"{OUT}/{name}_run", per_device_train_batch_size=C["bs"], gradient_accumulation_steps=C.get("ga", 1), max_steps=C["steps"], learning_rate=1e-3, warmup_steps=0, weight_decay=0.0, lr_scheduler_type="constant",
        optim=C.get("optim", "adamw_torch"), report_to="none", save_strategy="no", logging_steps=1, seed=3407, disable_tqdm=True, **({"adam_epsilon": 1e-3} if C.get("optim", "adamw_torch") == "adamw_torch" else {}))
    if not GPU: common.update(use_cpu=True, bf16=False, fp16=False)
    if C.get("resume"): common.update(save_strategy="steps", save_steps=2)  # phase 1 trains and saves step 2, phase 2 is a new process that goes on from there; the reference never stops
    common.update(C["args"]); W = lambda a, n: " ".join(f"w{a + j}" for j in range(n))
    Seq = lambda self, *a, **k: torch.utils.data.SequentialSampler(self.train_dataset)
    if C["trainer"] in ("orpo", "kto") and not hasattr(trl, C["trainer"].upper() + "Trainer"):  # TRL 1.x keeps them in trl.experimental
        import importlib; _x = importlib.import_module("trl.experimental." + C["trainer"]); N = C["trainer"].upper()
        for n in (N + "Trainer", N + "Config"): setattr(trl, n, getattr(_x, n))
    res["stage"] = "trainer"; kind = C["trainer"]; D = datasets.Dataset.from_list
    if kind == "sft":
        T, A = trl.SFTTrainer, trl.SFTConfig(**common, max_length=64) if "max_length" in trl.SFTConfig.__dataclass_fields__ else trl.SFTConfig(**common, max_seq_length=64)
        kw = dict(train_dataset=D([dict(prompt=W(100 + 7 * k, 3 + k % 4), completion=" " + W(200 + 5 * k, 4 + k % 5)) for k in range(32)]))
        if C.get("text"): kw = dict(train_dataset=D([dict(text=W(100 + 7 * k, 7 + k % 9)) for k in range(32)])); A.dataset_text_field = "text"
    elif kind in ("dpo", "orpo"):
        T, A = (trl.DPOTrainer, trl.DPOConfig(**common, max_length=64)) if kind == "dpo" else (trl.ORPOTrainer, trl.ORPOConfig(**common, max_length=64))
        kw = dict(train_dataset=D([dict(prompt=W(100 + 7 * k, 3 + k % 4), chosen=" " + W(200 + 5 * k, 4 + k % 5), rejected=" " + W(300 + 3 * k, 6 - k % 3)) for k in range(32)]))
    elif kind == "kto":
        T, A = trl.KTOTrainer, trl.KTOConfig(**common, max_length=64)
        kw = dict(train_dataset=D([dict(prompt=W(100 + 7 * k, 3 + k % 4), completion=" " + W(200 + 5 * k, 4 + k % 5), label=k % 2 == 0) for k in range(32)]))
    elif kind != "grpo":
        import importlib
        def find(n, *mods):
            for m in mods:
                try: v = getattr(importlib.import_module(m), n, None)
                except ImportError: v = None
                if v is not None: return v
            raise NotImplementedError(f"this TRL has no {n}")
        N, mods = dict(rloo=("RLOO", ["trl"]), distillation=("Distillation", ["trl", "trl.experimental.distillation"]), sdft=("SDFT", ["trl.experimental.sdft"]), sdpo=("SDPO", ["trl.experimental.sdpo"]), gold=("GOLD", ["trl.experimental.gold"]), gkd=("GKD", ["trl", "trl.experimental.gkd"]), online_dpo=("OnlineDPO", ["trl", "trl.experimental.online_dpo"]))[kind]
        T, Conf = find(N + "Trainer", *mods), find(N + "Config", *mods); fields = Conf.__dataclass_fields__
        g = dict(common, num_generations=2, max_completion_length=8, max_new_tokens=8, max_prompt_length=16, max_length=64); g.update(C["args"])
        A = Conf(**{k: v for k, v in g.items() if k in fields})
        P = lambda k: W(100 + 5 * k, 3); chat = lambda k: [dict(role="user", content=P(k))]; ans = lambda k: [dict(role="assistant", content=W(200 + 3 * k, 4))]
        rows = [dict(prompt=P(k)) for k in range(C.get("data", 64))]
        if kind in ("gkd", "gold"): rows = [dict(messages=chat(k) + ans(k)) for k in range(C.get("data", 64))]
        if kind == "distillation": rows = [dict(prompt=chat(k)) for k in range(C.get("data", 64))]
        if kind in ("sdft", "sdpo"): rows = [dict(prompt=P(k), privileged_context=W(50, 2), solution="w5") for k in range(C.get("data", 64))]
        kw = dict(train_dataset=D(rows))
        if kind in ("rloo", "sdpo", "online_dpo"): kw["reward_funcs"] = lambda prompts, completions, **k: [float(len(str(x)) % 7) for x in completions]
        if kind in ("gkd", "distillation", "gold"):
            kw["teacher_model"] = transformers.AutoModelForCausalLM.from_pretrained(f"{OUT}/models/{C['family']}", dtype=torch.float32)
        if kind == "gold":  # it aligns bytes: a byte level BPE without merges
            from tokenizers import Tokenizer, models, pre_tokenizers, decoders
            v = {x: i for i, x in enumerate(["<pad>", "<s>", "</s>", "<unk>", *sorted(pre_tokenizers.ByteLevel.alphabet())])}
            b = Tokenizer(models.BPE(v, [], unk_token="<unk>")); b.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); b.decoder = decoders.ByteLevel()
            tok = transformers.PreTrainedTokenizerFast(tokenizer_object=b, pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>", model_input_names=["input_ids", "attention_mask"])
        if tok.chat_template is None: tok.chat_template = "{% for m in messages %}{{ m['content'] }} {% if m['role'] == 'assistant' %}{{ '</s>' }}{% endif %}{% endfor %}"
    else:
        T, g = trl.GRPOTrainer, dict(common, beta=0.0, num_generations=2, max_completion_length=8, scale_rewards="group")
        if "max_prompt_length" in trl.GRPOConfig.__dataclass_fields__: g["max_prompt_length"] = 16
        g = {k: v for k, v in g.items() if k in trl.GRPOConfig.__dataclass_fields__}; g.update(C["args"]); A = trl.GRPOConfig(**g)
        kw = dict(train_dataset=D([dict(prompt=W(100 + 5 * k, 3)) for k in range(C.get("data", 64))]), reward_funcs=lambda prompts, completions, completion_ids, **k: [float(sum(map(int, ids)) % 17) / 17 for ids in completion_ids])
    if C.get("rollout"):
        def rollout(prompts, trainer):
            n, rows, texts = {}, [], []
            for p in map(str, prompts):
                n[p] = n.get(p, -1) + 1; s = sum(map(ord, p)) * 10 + n[p] + (10**6 * int(os.environ.get("RANK", 0)) if C["rollout"] == 2 else 0); rows.append(torch.randint(4, 500, (4 + s % 5,), generator=torch.Generator().manual_seed(s)).tolist()); texts.append(tok(p)["input_ids"])
            return dict(prompt_ids=texts, completion_ids=rows, logprobs=[[0.0] * len(r) for r in rows])
        kw["rollout_func"] = rollout
    U = type("User" + T.__name__, (T,), {"_get_train_sampler": Seq}) if kind in ("sft", "dpo", "orpo", "kto") else T
    tr = U(model=model, args=A, processing_class=tok, **kw)
    if not GPU or C.get("exact"):  # Unsloth turns bf16 autocast on by itself; the layouts are compared in float32
        tr.args.bf16 = tr.args.fp16 = False; tr._autocast_enabled = False; tr._autocast_dtype = torch.float32; tr._autocast_force_float32 = False; tr.accelerator.native_amp = False; tr.accelerator.state._mixed_precision = "no"
    if kind in ("grpo", "rloo") and hasattr(tr, "_generate_single_turn"):  # samples depend on the split over processes: generation runs, then the same answers go to every layout
        single = tr._generate_single_turn; place = 0 if "prompt_ids" in inspect.signature(single).parameters else 1; res["generated"] = []
        def answer(prompt, nth):
            s = sum(map(ord, prompt)) * 10 + nth; return torch.randint(4, 500, (4 + s % 5,), generator=torch.Generator().manual_seed(s)).tolist()
        def turn(prompts, *a, **k):
            if C.get("fakevllm"): tr.vllm_generation.generate(); out = [[0]] * len(prompts); out = out if kind == "rloo" else (out, "zeros", None)
            else: out = single(prompts, *a, **k)
            bare = isinstance(out, list); out = [out] if bare else list(out); at = 0 if bare else place; new = []; n = {}  # RLOO returns the completions alone
            res["generated"].append([len(prompts), [len(c) for c in out[at]]])
            for i in range(len(out[at])):
                p = str(prompts[i * len(prompts) // len(out[at])]); n[p] = n.get(p, -1) + 1; row = answer(p, n[p])
                new.append(torch.tensor(row) if isinstance(out[at][i], torch.Tensor) else row)
            out[at] = new; out = [[[0.0] * len(r) for r in new] if isinstance(x, str) else x for x in out]
            return new if bare else tuple(out)
        if C.get("fakevllm"):  # the paths of a shared vLLM engine, with the answers above in its place
            import types; tr.use_vllm = True; tr.vllm_generation = types.SimpleNamespace(generate=lambda: ("engine",), mode="colocate")
        if not C.get("own_answers"): tr._generate_single_turn = turn
    if os.environ.get("MX_DBG"):
        L0 = next(m for n, m in tr.model.named_modules() if n.endswith("q_proj") and hasattr(m, "lora_A")); L0.register_forward_hook(lambda m, i, o: res.update(dbg=[str(i[0].dtype), str(o.dtype), torch.is_autocast_enabled("cpu"), torch.is_autocast_enabled("cuda"), str(torch.get_autocast_dtype("cpu"))]) if "dbg" not in res else None)
    res["rows"] = []; prep = tr._prepare_inputs
    def prepared(inputs, *a, **k):
        out = prep(inputs, *a, **k)
        if tr.model.training and hasattr(out, "keys"):
            key = next((n for n in ("prompt_ids", "prompt_input_ids", "prompts", "input_ids") if torch.is_tensor(out.get(n))), None)
            if key is None: res["rows"].append([tr.state.global_step, "keys " + str(sorted(out.keys()))]); return out
            if C.get("dump"): res.setdefault("dump", []).append({k: (v.tolist() if torch.is_tensor(v) else repr(v)[:80]) for k, v in out.items()})
            t = out[key].tolist()
            if kind == "gold": import re; t = [[int(x) for x in re.findall(r"w(\d+)", tok.decode(r))] for r in t]
            flat = [x for r in t for x in r]
            if len(t) == 1 and "position_ids" in out: heads = [r for r in [flat]]  # packed
            res["rows"].append([tr.state.global_step, sorted((next((x for x in r if x >= 100), -1) - 100) // 5 for r in t)])
        return out
    tr._prepare_inputs = prepared
    if kind == "online_dpo":  # its training_step tokenizes by itself
        step = tr.training_step
        def stepped(model, inputs, *a, **k):
            res["rows"].append([tr.state.global_step, sorted((int(str(p).split("w")[1].split()[0]) - 100) // 5 for p in inputs["prompt"])]); return step(model, inputs, *a, **k)
        tr.training_step = stepped
    seen = set(); tr.model.get_input_embeddings().register_forward_pre_hook(lambda m, a: seen.add(tuple(a[0].shape)) if torch.is_grad_enabled() else None)
    res["stage"] = "train"; t0 = time.time(); tr.train(**({"resume_from_checkpoint": f"{OUT}/{name}_run/checkpoint-2"} if C.get("resume") == 2 else {})); res["train_sec"] = round(time.time() - t0, 2)
    H = tr.state.log_history
    res.update(loss=[float(h["loss"]) for h in H if "loss" in h], norm=[float(h["grad_norm"]) for h in H if h.get("grad_norm") is not None], seen=sorted(seen)[:6], wrapped=type(tr.model_wrapped).__name__,
        four_bit=[sum(type(m).__name__ == "Linear4bit" for m in tr.model.modules()), sum(type(p).__name__ == "Params4bit" for p in tr.model.parameters())])
    res["four_ok"] = True
    done("ok")
except NotImplementedError as e:
    print(traceback.format_exc()); open(f"{OUT}/{name}.{rank}.trace", "w").write(traceback.format_exc()); done("refused", message=str(e)[:900])
except BaseException as e:
    print(traceback.format_exc()); open(f"{OUT}/{name}.{rank}.trace", "w").write(traceback.format_exc()); s = str(e); done("refused" if s.startswith("Unsloth: ") and isinstance(e, (ValueError, RuntimeError)) else "crash", message=f"{type(e).__name__}: {s}"[:900], where=[l.strip() for l in traceback.format_exc().splitlines() if 'File "' in l and "unsloth" in l][-3:])
