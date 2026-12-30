"""mx_models.py OUT family ... : tiny random checkpoints (vocab 512, widths that bitsandbytes 4-bit can be cut over two and four processes)"""
import os, sys
ROOT = os.environ["MX_ROOT"]; sys.path[:0] = [ROOT, ROOT + "/tests"]
OUT, fams = sys.argv[1], sys.argv[2:]
import torch, transformers
from tokenizers import Tokenizer, models, pre_tokenizers
V = 512; L = int(os.environ.get("MX_LAYERS", "4"))  # 8 for offload_layers: up to 3 swapped layers simply stay in the swapper's slots on the card
back = Tokenizer(models.WordLevel({"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, V)}}, unk_token="<unk>")); back.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
words = transformers.PreTrainedTokenizerFast(tokenizer_object=back, pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>", model_input_names=["input_ids", "attention_mask"])
MM = dict(gemma4_e2b="gemma4_e2b", gemma4="gemma4", gemma4_moe="gemma4_moe", gemma4_unified="gemma4_unified", muse_glimmer="muse_glimmer", qwen4_moe="qwen4_moe", qwen4_exp="qwen4_exp", qwen3_5="qwen3_5", qwen3_5_moe="qwen3_5_moe")
for f in fams:
    d = f"{OUT}/models/{f}"
    if os.path.exists(d + "/tokenizer.json"): continue
    os.makedirs(d, exist_ok=True); torch.manual_seed(0)
    try:
        if f in ("qwen3", "llama", "qwen3_moe"):
            arch = dict(qwen3="Qwen3", llama="Llama", qwen3_moe="Qwen3Moe")[f]
            kw = dict(vocab_size=V, hidden_size=256, num_hidden_layers=L, num_attention_heads=4, num_key_value_heads=4, head_dim=64, intermediate_size=512, max_position_embeddings=128, bos_token_id=1, eos_token_id=2, pad_token_id=0, tie_word_embeddings=False)
            if f == "qwen3_moe": kw.update(moe_intermediate_size=256, num_experts=8, num_experts_per_tok=2, router_aux_loss_coef=0.1)
            m = getattr(transformers, arch + "ForCausalLM")(getattr(transformers, arch + "Config")(**kw)); m.save_pretrained(d)
        elif f in ("nemochonk", "deepseek_v41"):
            import unsloth, _tiny_own_layers
            if f == "deepseek_v41":
                import functools, test_parallel_deepseek_v41_gloo as ds; ds._config = functools.partial(ds._config, moe_intermediate_size=128, q_lora_rank=128, o_lora_rank=64)
            _tiny_own_layers.save(f, d, words, V); m = None
        else:
            import _tiny_mm; _tiny_mm.VOCAB = V
            def wide(make):
                def f_(arch, layers=L):
                    # 4-bit blocks are 64 numbers: every expert row and every Linear cut over 2 or 4 processes must hold whole blocks
                    if arch == "qwen3_5_moe":
                        t = make("qwen3_5", layers).to_dict(); t.pop("model_type", None); t.pop("architectures", None); x = t["text_config"]; x.pop("model_type", None); t["vision_config"].pop("model_type", None)
                        x.pop("intermediate_size", None); x.update(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32, router_aux_loss_coef=0.0)
                        c = transformers.Qwen3_5MoeConfig(**t)
                    else: c = make(arch, layers)
                    t = c.get_text_config(); k = 256 // t.hidden_size
                    for n in ("hidden_size", "intermediate_size", "moe_intermediate_size", "shared_expert_intermediate_size", "num_attention_heads", "num_key_value_heads", "linear_num_key_heads", "linear_num_value_heads"):
                        v = getattr(t, n, None)
                        if isinstance(v, int) and v > 1: setattr(t, n, v * k)
                    if getattr(t, "num_experts", None): t.num_experts = 8  # at least 2 per process with ep=2,tp=2
                    if hasattr(t, "router_aux_loss_coef"): t.router_aux_loss_coef = 0.1  # the releases have 0.001 and TRL >= 1.x then trains with it; larger here so that a lost part shows
                    if hasattr(getattr(c, "vision_config", None), "out_hidden_size"): c.vision_config.out_hidden_size = t.hidden_size
                    if getattr(t, "ple_embed_dim", None): t.ple_embed_dim = t.hidden_size
                    return c
                return f_
            if not hasattr(_tiny_mm, "narrow"): _tiny_mm.narrow = _tiny_mm.config_for; _tiny_mm.config_for = wide(_tiny_mm.narrow)
            m = _tiny_mm.build(MM[f], layers=L, lora=False)
            def shift(c):
                for k, v in list(vars(c).items()):
                    if k.endswith(("_token_id", "_token_index")) and isinstance(v, int) and 120 <= v < 128: setattr(c, k, v + 380)
            shift(m.config); m.save_pretrained(d)
        words.save_pretrained(d); print("MODEL", f, "ok", type(m).__name__, flush=True)
    except BaseException as e:
        import traceback; traceback.print_exc(); print("MODEL", f, "FAILED", type(e).__name__, str(e)[:300], flush=True)
