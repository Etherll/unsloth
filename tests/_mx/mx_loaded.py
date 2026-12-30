"""What a cell really loaded and ran, and whether that is what its line asks for. census(...) -> (facts, [differences])"""
import collections
def census(torch, model, trainer, C, layout, world):
    kinds = collections.Counter(); modules = collections.Counter(); base = getattr(trainer, "model", model)
    for n, p in base.named_parameters():
        if "lora_" in n or "embed" in n or "norm" in n: continue
        if n.endswith("_unsloth_absmax"): modules["packed4bit"] += 1  # FSDP2 keeps an NF4 expert stack as float32 words plus its scales
        t = type(p).__name__; kinds[t if t not in ("Parameter", "DTensor") else str(p.dtype).replace("torch.", "")] += 1
    for m in base.modules():
        t = type(m).__name__
        if any(k in t.lower() for k in ("4bit", "8bit", "int8", "fp8", "float8", "gguf", "nvfp4", "mxfp4")): modules[t] += 1
    text = " ".join([*kinds, *modules]).lower(); has = lambda *k: any(x in text for x in k)
    from unsloth.models import tp_native, ep_native, pp_native, fsdp2_native
    from unsloth.context_parallel import get_cp_manager
    def ask(f):
        try: return bool(f())
        except Exception: return False
    wrapped = trainer.model_wrapped; any_ = lambda f: ask(lambda: f(base)) or ask(lambda: f(wrapped)) or any(ask(lambda: f(m)) for m in list(base.modules())[:6])
    pipe = getattr(trainer, "_unsloth_pipeline_parallel", None); cp = getattr(trainer, "_context_parallel_manager", None) or getattr(pipe, "cp", None) or ask(lambda: get_cp_manager()) and get_cp_manager()
    ran = dict(tp=any_(tp_native.is_tensor_parallel), pp=pipe is not None or any_(pp_native.is_pipeline_parallel), cp=int(getattr(cp, "size", 1) or 1) > 1, ep=any_(ep_native.is_expert_parallel), fsdp=any_(fsdp2_native.is_native_fsdp2) or "FSDP" in type(wrapped).__name__)
    moved = max([len(getattr(m.__dict__.get("_unsloth_block_swap"), "indices", None) or ()) for m in base.modules()] or [0])
    lora = sum("lora_" in n for n, _ in base.named_parameters())
    facts = dict(weights=dict(kinds), modules=dict(modules), layout={k: v for k, v in ran.items() if v}, wrapped=type(wrapped).__name__, trainer=next((c.__name__ for c in type(trainer).__mro__ if not c.__name__.startswith("User")), "?"), lora=lora, moved=moved)
    if moved:  # moved = layers handed to the swapper; copies = fetches from host memory
        from unsloth_zoo.block_swap_layer_major import swap_totals
        S = {id(w): w for m in base.modules() if (w := m.__dict__.get("_unsloth_block_swap")) is not None}.values(); D = [{k: (swap_totals(w) or {}).get(k, 0) for k in ("copies", "copy_bytes")} for w in S]
        facts.update(copies=int(sum(d["copies"] for d in D)), copy_mb=round(sum(d["copy_bytes"] for d in D) / 2**20, 2), layers=max(getattr(w, "total", 0) or 0 for w in S))
    bad = []; fmt = C["fmt"]; load = C["load"]
    want = "fp8" if load.get("load_in_fp8") or fmt == "fp8" else "int8" if load.get("load_in_8bit") or fmt == "int8" else "gguf" if load.get("gguf_file") or fmt == "gguf" else fmt
    if want == "4bit" and not has("4bit", "mxfp4") and not ran["fsdp"]:  # FSDP2 holds 4-bit weights as plain shards; mx_cell checks the mode
         bad.append("asked 4-bit, no 4-bit weight")
    if want in ("16bit", "full") and has("4bit", "8bit", "int8", "fp8", "gguf", "nvfp4", "mxfp4") and C["family"] != "nemochonk": bad.append(f"asked {want}, found quantized weights")
    if want == "fp8" and not has("fp8", "float8"): bad.append("asked FP8, none found")
    if want == "nvfp4" and not has("nvfp4"): bad.append("asked NVFP4, none found")
    if want == "int8" and not has("int8", "8bit"): bad.append("asked int8, none found")
    if want == "gguf" and not has("gguf"): bad.append("asked packed GGUF, none found")
    if (fmt == "full") != (lora == 0): bad.append(f"asked {fmt}, {lora} LoRA tensors")
    sizes = {k: int(v) for k, v in (x.split("=") for x in (layout or "").split(",") if "=" in x)}
    for k in ("tp", "pp", "cp", "ep"):
        if (sizes.get(k, 1) > 1) != ran[k]: bad.append(f"layout {k}: asked {sizes.get(k, 1)}, ran {ran[k]}")
    if bool(sizes.get("fsdp")) != ran["fsdp"]: bad.append(f"layout FSDP2: asked {bool(sizes.get('fsdp'))}, ran {ran['fsdp']}")
    n = load.get("offload_layers")
    total = moved
    if n and world > 1:  # under pp the N layers of one process are spread: a stage may own none
        t = torch.tensor([moved], device="cuda" if torch.cuda.is_available() else "cpu"); torch.distributed.all_reduce(t); total = int(t)
        facts["moved_all"] = total
    if n and (C.get("must_copy") or isinstance(n, int) and torch.cuda.is_available()):  # up to prefetch depth + 1 swapped layers of one size stay on the card: 0 copies
        c = torch.tensor([facts.get("copies", 0)], device="cuda" if torch.cuda.is_available() else "cpu")
        if world > 1: torch.distributed.all_reduce(c)
        if not int(c): bad.append(f"offload_layers = {n}: {total} layers with the swapper, none copied from host memory")
    if isinstance(n, int) and n > 0 and not total: bad.append(f"offload_layers = {n}, no layer moved")
    if C["trainer"].upper() not in facts["trainer"].upper(): bad.append(f"asked {C['trainer']}, trainer {facts['trainer']}")
    if C["args"].get("use_vllm") and type(getattr(trainer, "llm", None)).__name__ == "NoneType" and getattr(trainer, "vllm_client", None) is None: bad.append("asked vLLM, no engine")
    return facts, bad
