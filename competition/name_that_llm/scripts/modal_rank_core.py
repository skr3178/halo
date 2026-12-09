"""Scoring functions copied verbatim from modal_rank.py (no Modal import), for brev_rank.py."""

from pathlib import Path



def _adapter_dir(run):
    ck = Path("/mnt/halo/checkpoints") / run
    if (ck / "adapter_config.json").exists():
        return ck
    cks = sorted(ck.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    cks = [c for c in cks if (c / "adapter_config.json").exists()]
    return cks[-1] if cks else None



def _score_all(model, tok, items, labels):
    import torch

    out = []
    dev = next(model.parameters()).device
    for it in items:
        prompt = tok.apply_chat_template(it["messages"], add_generation_prompt=True, tokenize=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        conts = []
        for lab in labels:
            full = tok.apply_chat_template(it["messages"] + [{"role": "assistant", "content": lab}], tokenize=False)
            cont = full[len(prompt):] if full.startswith(prompt) else lab + (tok.eos_token or "")
            conts.append(tok(cont, add_special_tokens=False)["input_ids"])
        k = max(len(c) for c in conts)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        ids = torch.full((len(labels), len(p_ids) + k), pad, dtype=torch.long)
        att = torch.zeros_like(ids)
        for i, c in enumerate(conts):
            seq = p_ids + c
            ids[i, :len(seq)] = torch.tensor(seq)
            att[i, :len(seq)] = 1
        with torch.no_grad():
            logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
            lp = torch.log_softmax(logits[:, len(p_ids) - 1:len(p_ids) - 1 + k].float(), -1)
        scores = []
        for i, c in enumerate(conts):
            t = torch.tensor(c, device=dev)
            scores.append(float(lp[i, torch.arange(len(c), device=dev), t].sum()))
        out.append({"id": it["id"], "prompt_id": it["prompt_id"], "label": it["label"], "scores": scores})
    return out
