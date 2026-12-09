"""Unit test for lora_merge.py on tiny synthetic checkpoints: merge = W + (alpha/r) B@A with the model./backbone.
renaming, sharded base, untouched non-LoRA tensors; blend = w*A + (1-w)*B against a single-file base."""
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lora_merge  # noqa: E402

Q, N = "backbone.layers.0.mixer.q_proj.weight", "backbone.layers.0.norm.weight"


def _load(d):
    return {k: v for f in Path(d).glob("*.safetensors") for k, v in load_file(f).items()}


def test_merge_and_blend():
    torch.manual_seed(0)
    os.chdir(tempfile.mkdtemp())
    W = {Q: torch.randn(8, 6).bfloat16(), N: torch.randn(6).bfloat16()}
    for d in ("base", "ad", "hf"):
        os.makedirs(d)
    save_file({Q: W[Q]}, "base/model-00001.safetensors")
    save_file({N: W[N]}, "base/model-00002.safetensors")
    json.dump({"weight_map": {Q: "model-00001.safetensors", N: "model-00002.safetensors"}},
              open("base/model.safetensors.index.json", "w"))
    Path("base/config.json").write_text("{}")
    A, B = torch.randn(2, 6), torch.randn(8, 2)
    save_file({"base_model.model.model.layers.0.mixer.q_proj.lora_A.weight": A,
               "base_model.model.model.layers.0.mixer.q_proj.lora_B.weight": B}, "ad/adapter_model.safetensors")
    json.dump({"r": 2, "lora_alpha": 4}, open("ad/adapter_config.json", "w"))
    save_file(dict(W), "hf/model.safetensors")
    Path("hf/config.json").write_text("{}")

    assert lora_merge.merge("base", "ad", "m")["merged_weights"] == 1
    m = _load("m")
    exp = (W[Q].float() + 2 * (B @ A)).bfloat16()
    assert torch.equal(m[Q], exp) and torch.equal(m[N], W[N])
    assert {"config.json", "model.safetensors.index.json", "lora_merge.json"} <= set(os.listdir("m"))

    lora_merge.blend("m", "hf", 0.9, "bl")
    b = _load("bl")
    assert torch.equal(b[Q], (0.9 * exp.float() + 0.1 * W[Q].float()).bfloat16())
    assert torch.equal(b[N], (0.9 * W[N].float() + 0.1 * W[N].float()).bfloat16())
    assert "blend.json" in os.listdir("bl")


if __name__ == "__main__":
    test_merge_and_blend()
    print("OK")
