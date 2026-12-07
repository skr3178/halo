# Build test copies of a PEFT adapter: lora_B scaled x20, with Mamba-only / attention-only / all modules kept.
import json, os, shutil, sys
import torch
from safetensors.torch import load_file, save_file
src, out = sys.argv[1], sys.argv[2]
w = load_file(os.path.join(src, "adapter_model.safetensors"))
mamba = lambda k: ".in_proj." in k or ".out_proj." in k
for name, keep in {"full_x20": lambda k: True, "mamba_x20": mamba, "attn_x20": lambda k: not mamba(k)}.items():
    d = os.path.join(out, name); os.makedirs(d, exist_ok=True)
    nw = {k: (v * 20 if "lora_B" in k else v) if keep(k) else (torch.zeros_like(v) if "lora_B" in k else v) for k, v in w.items()}
    save_file(nw, os.path.join(d, "adapter_model.safetensors"))
    shutil.copy(os.path.join(src, "adapter_config.json"), d)
    kept = sum(1 for k in w if "lora_B" in k and keep(k))
    print(name, "lora_B tensors kept:", kept, "of", sum(1 for k in w if "lora_B" in k))
print("example keys:", [k for k in w if "lora_B" in k][:2], [k for k in w if "lora_B" in k and mamba(k)][:2])
