"""Brev VM, after training: pick the v3 epoch by the rule fixed before the run, then upload it to a PRIVATE Hugging Face
repo (made public later, by hand, on the owner's go).

    python3 pick_upload.py HF_REPO

Rule: lowest mean validation band-gap MAE (eV) over the 3 eval runs (training template, greedy); unparseable = 0 eV.
On a tie (within 0.001 eV) the later epoch. Writes /mnt/halo/out/choice.json.
"""
import json
import re
import sys
from pathlib import Path

W = Path("/mnt/halo")
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def gap(s):
    m = NUM.findall(s or "")
    return max(0.0, float(m[-1])) if m else 0.0


def main(repo):
    tgt = {json.loads(line)["id"]: json.loads(line)["target"] for line in open(W / "prompts/sft_v3/val_expt_gap.jsonl")}
    cks = sorted((W / "checkpoints/matbench-gptoss-sft-v3").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    # eval tag v3e{k} -> checkpoint, as the run log names it (the run's own loop order can differ from step order)
    tag = {m.group(2): m.group(1) for m in re.finditer(r"== 6 epoch (\d+) \((checkpoint-\d+)\) mt", (W / "logs/run.log").read_text())}
    res = []
    for i, ck in enumerate(cks, 1):  # i = true epoch (step order)
        k = tag[ck.name]
        maes = []
        for d in [f"v3e{k}", f"v3e{k}_r2", f"v3e{k}_r3"]:
            f = W / "out/sft_eval" / d / "val_expt_gap.jsonl"
            if f.exists():
                rows = [json.loads(line) for line in open(f) if line.strip()]
                maes.append(sum(abs(gap(r.get("content")) - tgt[r["id"]]) for r in rows) / len(rows))
        if maes:
            res.append({"epoch": i, "checkpoint": str(ck), "eval_tag": f"v3e{k}", "val_gap_mae_runs": [round(m, 4) for m in maes],
                        "val_gap_mae_mean": round(sum(maes) / len(maes), 4)})
    if not res:
        raise SystemExit("no scored epoch")
    best = min(res, key=lambda r: (r["val_gap_mae_mean"], -r["epoch"]))
    for r in res:  # later epoch wins a tie within 0.001 eV
        if r["epoch"] > best["epoch"] and r["val_gap_mae_mean"] <= best["val_gap_mae_mean"] + 0.001:
            best = r
    choice = {"rule": "lowest mean val band-gap MAE over 3 runs; tie within 0.001 eV -> later epoch",
              "epochs": res, "chosen": best, "hf_repo": repo}
    (W / "out/choice.json").write_text(json.dumps(choice, indent=1))
    print(json.dumps(choice))
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    info = api.repo_info(repo)
    if not info.private:
        raise SystemExit("repo exists and is public: not uploading")
    api.upload_folder(folder_path=best["checkpoint"], repo_id=repo,
                      commit_message=f"v3 epoch {best['epoch']} ({Path(best['checkpoint']).name}), Brev H100 run")
    choice["uploaded"] = True
    (W / "out/choice.json").write_text(json.dumps(choice, indent=1))
    print("uploaded", best["checkpoint"], "->", repo, "(private)")


if __name__ == "__main__":
    main(sys.argv[1])
