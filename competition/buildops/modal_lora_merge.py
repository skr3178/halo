"""Modal wrapper for lora_merge.py (merge / blend on a CPU container, on the buildops-halo volume). 8 Dec 2026.

The tensor code lives in lora_merge.py (also runs anywhere with torch + safetensors; see tests/test_lora_merge.py).

Halo's merge-peft-adapters builds the base model to read its module names, and a merged checkpoint (e.g.
buildops-v7m-merged) ships NVIDIA's modeling_nemotron_h.py, which hard-imports mamba-ssm (not in Halo's image).
This does the merge directly on the tensors: W' = W + (lora_alpha / r) * B @ A for every adapted weight (no rsLoRA,
no DoRA, fan_in_fan_out false: checked), computed in float32 and stored in the base's dtype. Every non-weight file is
copied from the base, so the result loads exactly like the base.

    modal run buildops/modal_lora_merge.py --base /mnt/halo/checkpoints/buildops-v7m-merged \
        --adapter /mnt/halo/checkpoints/buildops-smpo-v2/checkpoint-278 --out /mnt/halo/checkpoints/buildops-smpo2-merged
"""
import modal

app = modal.App("buildops-lora-merge")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.5.1", "safetensors==0.4.5", "numpy<2.1", extra_index_url="https://download.pytorch.org/whl/cpu")
         .add_local_file(__file__.replace("modal_lora_merge.py", "lora_merge.py"), "/root/lora_merge.py")
         .add_local_dir(__file__.replace("modal_lora_merge.py", "tests"), "/root/tests"))
volume = modal.Volume.from_name("buildops-halo", version=2)


@app.function(image=image, cpu=8, memory=49152, volumes={"/mnt/halo": volume}, timeout=3600)
def merge(base: str, adapter: str, out: str) -> dict:
    import lora_merge
    res = lora_merge.merge(base, adapter, out)
    volume.commit()
    return res


@app.function(image=image, cpu=8, memory=49152, volumes={"/mnt/halo": volume}, timeout=3600)
def blend(a: str, b: str, w: float, out: str) -> dict:
    import lora_merge
    res = lora_merge.blend(a, b, w, out)
    volume.commit()
    return res


@app.function(image=image, cpu=2, memory=4096, timeout=600)
def selftest() -> str:
    import subprocess
    r = subprocess.run(["python", "/root/tests/test_lora_merge.py"], capture_output=True, text=True, cwd="/root")
    return r.stdout + r.stderr


@app.local_entrypoint()
def main(base: str = "", adapter: str = "", out: str = "", blend_a: str = "", blend_b: str = "", w: float = 0.9,
         test: bool = False):
    if test:
        print(selftest.remote())
    elif blend_a:
        print(blend.remote(blend_a, blend_b, w, out))
    else:
        print(merge.remote(base, adapter, out))
