# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth AI Inc. team. All rights reserved.

"""The compressed-tensors export takes the llm-compressor release that runs with the active transformers, and where there
is none it says which exports work."""

import importlib.metadata
import subprocess
import sys

import pytest
import transformers

from unsloth import save


@pytest.mark.parametrize(
    "version, spec",
    [
        ("4.57.6", "llmcompressor>=0.6.0,<=0.11.0"),
        ("5.8.1", None),
        ("5.10.1", "llmcompressor==0.13.0"),
        ("5.17.0", "llmcompressor==0.15.0"),
        ("5.22.0", None),
        ("5.27.1", "llmcompressor==0.16.0"),
        ("5.27.1+abc", "llmcompressor==0.16.0"),
        ("5.28.0", None),
        ("not a version", save._LLM_COMPRESSOR_SPEC),
    ],
)
def test_release_for_a_transformers(version, spec):
    assert save._llm_compressor_spec(version)[0] == spec
    assert save._transformers_exceeds_llm_compressor_ceiling(version) == (spec is None, version)


def test_the_refusal_names_the_exports_that_work(monkeypatch):
    monkeypatch.setattr(transformers, "__version__", "5.22.0")
    monkeypatch.delenv("UNSLOTH_COMPRESSED_QUANTIZE_PYTHONPATH", raising = False)
    monkeypatch.setattr(save, "install_llm_compressor", lambda **kwargs: pytest.fail("installed"))
    with pytest.raises(RuntimeError) as error:
        save._unsloth_save_compressed_tensors(None, None, "model", "MXFP8", False, "mxfp8")
    message = str(error.value)
    for text in ("5.22.0", 'save_method = "merged_16bit"', '"torchao_fp8"', "save_pretrained_gguf"):
        assert text in message, message
    assert save._normalize_torchao_method("torchao_fp8") is not None
    assert "torchao_fp8" not in save.COMPRESSED_EXPORT_SCHEMES


@pytest.mark.parametrize(
    "active, pins, fits",
    [
        ("5.27.1", "transformers<=5.27.1,>=5.24.0", True),
        ("5.27.1", "transformers<=5.10.1,>=5.9.0", False),
        (
            "4.57.6",
            "transformers<=4.55.2,>=4.53.0",
            True,
        ),  # installed without its pins on purpose, and works
    ],
)
def test_an_installed_release_with_other_pins(monkeypatch, active, pins, fits):
    monkeypatch.setattr(transformers, "__version__", active)
    monkeypatch.setattr(importlib.metadata, "requires", lambda name: ["torch>=2.0", pins])
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.12.0")
    misfit = save._llm_compressor_misfit()
    assert (misfit is None) is fits
    if not fits:
        assert "llmcompressor==0.16.0" in misfit and "merged_16bit" in misfit
        with pytest.raises(RuntimeError, match = "llmcompressor==0.16.0"):
            save.install_llm_compressor()


def test_the_runner_does_not_take_unsloths_folders_for_packages(tmp_path):
    """Run by path, Python puts unsloth/ first on sys.path: `import kernels` then found unsloth/kernels."""
    runner = save.__file__.replace("save.py", "_compressed_quantize.py")
    code = (
        "import runpy, sys; sys.path.insert(0, sys.argv[1]); runpy.run_path(sys.argv[2]); "
        "print(sys.argv[1] in sys.path)"
    )
    folder = runner.replace("_compressed_quantize.py", "").rstrip("/\\")
    result = subprocess.run(
        [sys.executable, "-c", code, folder, runner], capture_output = True, text = True, cwd = tmp_path
    )
    assert result.stdout.strip() == "False", result.stderr


def test_weights_stay_unpacked_until_the_lora_was_rounded(monkeypatch):
    """llm-compressor 0.16 packs every layer during the run, before `_keep_lora` could round it."""
    import types

    from unsloth import _compressed_quantize as runner

    class New:
        __dataclass_fields__ = {"layerwise_compression": None}

    class Old:
        __dataclass_fields__ = {}

    for options, want in ((New, {"layerwise_compression": False}), (Old, {})):
        args = types.ModuleType("llmcompressor.args")
        args.DatasetArguments = options
        package = types.ModuleType("llmcompressor")
        package.args = args
        monkeypatch.setitem(sys.modules, "llmcompressor", package)
        monkeypatch.setitem(sys.modules, "llmcompressor.args", args)
        assert runner._pack_when_saving() == want
