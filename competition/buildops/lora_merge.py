"""Merge a LoRA adapter into full weights, or blend two checkpoints, directly on the safetensors tensors.

Why not Halo's merge-peft-adapters for every step: it builds the base model to read its module names. That works on
the HF base (we use it for the SFT merge), but a merged Nemotron-H checkpoint ships NVIDIA's modeling_nemotron_h.py,
which hard-imports mamba-ssm, and Halo's image does not have it. So the second merge (SMPO adapter onto the merged
SFT model) and the blend with the base are done here, on the tensors, with no model code.

    # adapter -> full weights: W' = W + (lora_alpha / r) * B @ A, in float32, stored in the base's dtype
    python3 lora_merge.py merge --base <merged SFT dir> --adapter <SMPO checkpoint dir> --out <dir>
    # linear blend: w * A + (1 - w) * B, tensor by tensor; config and tokenizer from A
    python3 lora_merge.py blend --a <dir> --b <base model dir> --w 0.9 --out <dir>

Needs torch and safetensors (both in Halo's images). CPU only; ~8 GB of RAM per 4B checkpoint pair.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _weight_map(d: str) -> dict:
    """Tensor name -> shard file, for sharded (index.json) and single-file checkpoints."""
    from safetensors import safe_open

    idx = Path(d) / "model.safetensors.index.json"
    if idx.exists():
        return json.load(open(idx))["weight_map"]
    with safe_open(f"{d}/model.safetensors", "pt") as f:
        return {k: "model.safetensors" for k in f.keys()}


def _copy_non_weights(src: str, out: Path) -> None:
    for p in Path(src).iterdir():
        if p.is_file() and not p.name.endswith(".safetensors"):  # config, tokenizer, index.json, modeling code
            shutil.copy(p, out / p.name)


def merge(base: str, adapter: str, out: str) -> dict:
    import torch  # noqa: F401  (tensor ops below)
    from safetensors import safe_open
    from safetensors.torch import save_file

    cfg = json.load(open(f"{adapter}/adapter_config.json"))
    assert not cfg.get("use_rslora") and not cfg.get("use_dora") and not cfg.get("fan_in_fan_out")
    assert not cfg.get("modules_to_save"), cfg.get("modules_to_save")
    scale = cfg["lora_alpha"] / cfg["r"]
    with safe_open(f"{adapter}/adapter_model.safetensors", "pt") as f:
        lora = {k: f.get_tensor(k) for k in f.keys()}
    wmap = _weight_map(base)
    deltas = {}
    for k in lora:
        if ".lora_A." in k:
            name = k.replace("base_model.model.", "", 1).replace(".lora_A.weight", ".weight")
            if name not in wmap and name.startswith("model."):  # PEFT/transformers spelling vs the checkpoint's
                name = "backbone." + name[len("model."):]
            assert name in wmap, (k, name)
            A, B = lora[k].float(), lora[k.replace(".lora_A.", ".lora_B.")].float()
            deltas[name] = scale * (B @ A)
    assert len(deltas) * 2 == len(lora), (len(deltas), len(lora))
    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    done, max_rel = set(), 0.0
    for sh in sorted(set(wmap.values())):
        tensors = {}
        with safe_open(f"{base}/{sh}", "pt") as f:
            meta = f.metadata()
            for k in f.keys():
                t = f.get_tensor(k)
                if k in deltas:
                    d = deltas[k]
                    assert d.shape == t.shape, (k, d.shape, t.shape)
                    max_rel = max(max_rel, float(d.norm() / t.float().norm()))
                    t = (t.float() + d).to(t.dtype)
                    done.add(k)
                tensors[k] = t.contiguous()
        save_file(tensors, str(outp / sh), metadata=meta or {"format": "pt"})
    missing = set(deltas) - done
    assert not missing, sorted(missing)[:5]
    _copy_non_weights(base, outp)
    res = {"base": base, "adapter": adapter, "scale": scale, "merged_weights": len(done),
           "max_rel_delta": round(max_rel, 4)}
    (outp / "lora_merge.json").write_text(json.dumps(res, indent=1))  # written last: marks a complete merge
    return res


def blend(a: str, b: str, w: float, out: str) -> dict:
    from safetensors import safe_open
    from safetensors.torch import save_file

    ia, ib = _weight_map(a), _weight_map(b)
    assert set(ia) == set(ib), (len(set(ia) ^ set(ib)), sorted(set(ia) ^ set(ib))[:5])
    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    fb = {sh: safe_open(f"{b}/{sh}", "pt") for sh in set(ib.values())}
    for sh in sorted(set(ia.values())):
        tensors = {}
        with safe_open(f"{a}/{sh}", "pt") as f:
            meta = f.metadata()
            for k in f.keys():
                ta, tb = f.get_tensor(k), fb[ib[k]].get_tensor(k)
                assert ta.shape == tb.shape, k
                tensors[k] = (w * ta.float() + (1 - w) * tb.float()).to(ta.dtype).contiguous() \
                    if ta.is_floating_point() else ta
        save_file(tensors, str(outp / sh), metadata=meta or {"format": "pt"})
    _copy_non_weights(a, outp)
    res = {"a": a, "b": b, "w_a": w, "tensors": len(ia)}
    (outp / "blend.json").write_text(json.dumps(res, indent=1))  # written last: marks a complete blend
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--base", required=True)
    m.add_argument("--adapter", required=True)
    m.add_argument("--out", required=True)
    bl = sub.add_parser("blend")
    bl.add_argument("--a", required=True)
    bl.add_argument("--b", required=True)
    bl.add_argument("--w", type=float, default=0.9)
    bl.add_argument("--out", required=True)
    args = ap.parse_args()
    res = merge(args.base, args.adapter, args.out) if args.cmd == "merge" else blend(args.a, args.b, args.w, args.out)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
