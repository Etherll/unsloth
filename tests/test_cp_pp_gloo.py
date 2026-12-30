# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Context parallel shards inside pipeline stages (stage.cp): SFT through the schedule (models/pp_env.py) and DPO, KTO,
ORPO and GRPO through the driver (models/pp_driver.py). Losses, logged metrics, every gradient and the weights equal one
process, and a resumed run equals an uninterrupted one. CPU gloo, fp32, tiny checkpoints."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pp_gloo_train import MOE, checkpoint, close, same_training, train  # noqa: E402
from test_pp_driver_gloo import _same_logs  # noqa: E402


def _pipelines(ranks):
    """The ranks of each context parallel peer's pipeline."""
    half = len(ranks) // 2
    return [ranks[peer::half] for peer in range(half)]


def _engaged(ranks, layers = 2):
    for rank, res in enumerate(ranks):
        assert f"stage {rank // (len(ranks) // 2)}" in res["stage"], res["stage"]
        assert res["exchanges"] >= layers, res["exchanges"]


@pytest.mark.parametrize("family", ["llama", "qwen3", "gemma3_text"])
@pytest.mark.parametrize(
    "kind",
    [
        {},
        {"four": True},
        {"full": True},
        {"gc": "unsloth"},
        {"args": {"packing": True}},
        {"args": {"padding_free": True}},
    ],
    ids = ["lora", "qlora", "full", "unsloth_gc", "packed", "padding_free"],
)
def test_cp_x_pp_sft_matches_one_process(kind, family, tmp_path):
    pytest.importorskip("trl")
    wide = {"hidden_size": 128, "head_dim": 32} if kind.get("four") else {}
    if family == "llama":
        wide.pop("head_dim", None)
    checkpoint(family, str(tmp_path / "model"), **wide)
    path = str(tmp_path / "model")
    kw = dict(trainer = "sft", eval = True, save = True, **kind)
    [one] = train(str(tmp_path), "one", path, **kw)
    four = train(str(tmp_path), "four", path, "pp=2,cp=2", 4, **kw)
    _engaged(four)
    for ranks in _pipelines(four):
        same_training(ranks, one)
    from safetensors.torch import load_file

    name = "model.safetensors" if kind.get("full") else "adapter_model.safetensors"
    close(
        load_file(str(tmp_path / "four_saved" / name)),
        load_file(str(tmp_path / "one_saved" / name)),
        2e-5,
        "the saved model",
    )


_HYBRID_MOE = ("qwen3_5_moe", "qwen4_exp", "qwen4_moe")  # linear attention, n-gram tables


@pytest.mark.parametrize("trainer", ["sft", "dpo"])
@pytest.mark.parametrize(
    "family, coef",
    [
        *((family, 0.5) for family in (*MOE, *_HYBRID_MOE) if family != "ernie4_5_moe"),
        ("ernie4_5_moe", 0.0),  # context parallel forms no router loss for it
        ("qwen4_moe", 0.0),
    ],
)
def test_cp_x_pp_moe_matches_one_process(family, coef, trainer, tmp_path):
    """The router auxiliary loss is a product of whole-batch means: over the shards, stages and micro-batches."""
    pytest.importorskip("trl")
    path = str(tmp_path / "model")
    if family in _HYBRID_MOE:
        pytest.importorskip(f"transformers.models.{family}")
        from test_pp_moe_families_gloo import _save

        _save(family, path)
        open(os.path.join(path, "words"), "w").close()
    else:
        checkpoint(family, path)
    kw = dict(trainer = trainer, eval = trainer == "sft", args = dict(router_aux_loss_coef = coef))
    [one] = train(str(tmp_path), "one", path, **kw)
    four = train(str(tmp_path), "four", path, "pp=2,cp=2", 4, **kw)
    _engaged(four)
    for ranks in _pipelines(four):
        same_training(ranks, one)


@pytest.mark.parametrize("trainer", ["sft", "dpo"])
def test_cp_x_pp_resumes_a_checkpoint(trainer, tmp_path):
    pytest.importorskip("trl")
    checkpoint("llama", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    args = dict(save_strategy = "steps", save_steps = 2)
    whole = train(str(tmp_path), "whole", path, "pp=2,cp=2", 4, trainer = trainer, args = args)
    checkpoint_dir = str(tmp_path / "whole_run" / "checkpoint-2")
    rest = train(
        str(tmp_path),
        "rest",
        path,
        "pp=2,cp=2",
        4,
        trainer = trainer,
        args = args,
        resume = checkpoint_dir,
    )
    for got, want in zip(rest, whole):
        assert got["loss"][-1] == want["loss"][-1]
        close(got["weights"], want["weights"], 1e-7, "weights after the resume")


@pytest.mark.parametrize("family", ["llama", "qwen3"])
@pytest.mark.parametrize("trainer", ["dpo", "kto", "orpo"])
def test_cp_x_pp_preference_trainers_match_one_process(trainer, family, tmp_path):
    pytest.importorskip("trl")
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    kw = dict(trainer = trainer, eval = True, args = dict(gradient_accumulation_steps = 2, beta = 0.3))
    [one] = train(str(tmp_path), "one", path, **kw)
    # ORPO logs the mean logit with the padding, whose tokens attend real ones here: a number, not the training.
    for logged in (one["evals"], *one["log"]):
        for key in [k for k in logged if "logits" in k]:
            del logged[key]
    four = train(str(tmp_path), "four", path, "pp=2,cp=2", 4, **kw)
    _engaged(four)
    for ranks in _pipelines(four):
        same_training(ranks, one)
    _same_logs(four, one)


@pytest.mark.parametrize("family", ["llama", "qwen3"])
def test_cp_x_pp_grpo_matches_one_process(family, tmp_path):
    # Every context parallel peer generates over its own pipeline; the first one's completions train them all.
    pytest.importorskip("trl")
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    args = dict(
        num_generations = 4,
        max_completion_length = 12,
        max_prompt_length = 64,
        temperature = 1.0,
        learning_rate = 1e-2,
        beta = 0.1,
    )
    [one] = train(str(tmp_path), "one", path, trainer = "grpo", args = args)
    four = train(str(tmp_path), "four", path, "pp=2,cp=2", 4, trainer = "grpo", args = args)
    _engaged(four)
    assert four[-1]["driver"]["decode_steps"] > 0, four[-1]["driver"]
    for ranks in _pipelines(four):
        same_training(ranks, one, limit = 2e-4, loss = 1e-4)
    _same_logs(four, one)


_MODES = {
    "lora-block": dict(compile = True, gc = "unsloth"),
    "qlora-block": dict(four = True, compile = True, gc = "unsloth"),
    "qlora-eager": dict(four = True),
    "full-block": dict(full = True, compile = True),
}


@pytest.mark.parametrize("mode", list(_MODES))
@pytest.mark.parametrize("trainer", ["sft", "dpo", "grpo"])
def test_cp_x_pp_training_modes_match_one_process(trainer, mode, tmp_path):
    """What FastLanguageModel leaves on: block compile and Unsloth's checkpointing, on 4-bit, LoRA and full models."""
    pytest.importorskip("trl")
    kw, wide = dict(_MODES[mode]), {}
    if kw.get("four"):
        pytest.importorskip("bitsandbytes")
        wide = {"hidden_size": 128, "head_dim": 32}
    checkpoint("qwen3", str(tmp_path / "model"), **wide)
    path = str(tmp_path / "model")
    limits = {}
    if trainer == "grpo":
        limits = dict(limit = 2e-4, loss = 1e-4)
        kw["args"] = dict(
            num_generations = 4,
            max_completion_length = 12,
            max_prompt_length = 64,
            temperature = 1.0,
            learning_rate = 1e-2,
            beta = 0.1,
        )
    [one] = train(str(tmp_path), "one", path, trainer = trainer, **{**kw, "compile": False})
    env = {"UNSLOTH_COMPILE_DISABLE": "0"} if kw.get("compile") else None
    four = train(str(tmp_path), "four", path, "pp=2,cp=2", 4, env = env, trainer = trainer, **kw)
    for rank, res in enumerate(four):
        assert f"stage {rank // 2}" in res["stage"], res["stage"]
        assert bool(res["compiled"]) == bool(kw.get("compile")), res["compiled"]
    for ranks in _pipelines(four):
        same_training(ranks, one, **limits)


@pytest.mark.parametrize("trainer", ["sft", "dpo"])
def test_cp_x_tp_x_pp_matches_one_process(trainer, tmp_path):
    pytest.importorskip("trl")
    checkpoint("qwen3", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    [one] = train(str(tmp_path), "one", path, trainer = trainer)
    ranks = train(str(tmp_path), "eight", path, "pp=2,tp=2,cp=2", 8, trainer = trainer)
    for rank, res in enumerate(ranks):
        assert f"stage {rank // 4}" in res["stage"], res["stage"]
        assert res["exchanges"] >= 2, res["exchanges"]
    for peer in range(4):
        same_training(ranks[peer::4], one)
