"""Proxy reward model: Qwen3-0.6B + scalar head, LoRA, Bradley-Terry loss, fp16.

    python -m rlhf.rm train --labels human    # RM_H  -> runs/rm_h
"""
import argparse
import json
import random
import time

import torch
import torch.nn.functional as F

from .config import C
from .data import load, render_prompt, rm_text


def load_rm(adapter=None, trainable=False):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.rm_base)
    tok.padding_side, tok.truncation_side = "right", "left"  # keep the response end if truncated
    m = AutoModelForSequenceClassification.from_pretrained(C.rm_base, num_labels=1, dtype=torch.float16).cuda()
    m.config.pad_token_id = tok.pad_token_id
    if adapter:
        m = PeftModel.from_pretrained(m, str(adapter), is_trainable=trainable)
    elif trainable:
        m = get_peft_model(m, LoraConfig(r=C.lora_r, lora_alpha=2 * C.lora_r, target_modules="all-linear",
                                         task_type="SEQ_CLS"))
    for p in m.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # fp32 master weights for trainable params (GradScaler)
    return tok, m.eval()


def _enc(tok, texts):
    return tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=C.rm_max_len,
               add_special_tokens=False).to("cuda")


@torch.no_grad()
def score(tok, m, texts, bs=32):
    m.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [0.0] * len(texts)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        with torch.autocast("cuda", dtype=torch.float16):
            r = m(**_enc(tok, [texts[i] for i in idx])).logits[:, 0].float()
        for i, v in zip(idx, r.tolist()):
            out[i] = v
    return out


def accuracy(tok, m, pairs):
    """pairs: (prompt, chosen, rejected) with prompt already rendered."""
    s = score(tok, m, [rm_text(p, c) for p, c, _ in pairs] + [rm_text(p, r) for p, _, r in pairs])
    n = len(pairs)
    return sum(a > b for a, b in zip(s[:n], s[n:])) / n


def bt_step(tok, m, batch, opt, scaler, params):
    """One Bradley-Terry optimizer step on a list of (prompt, chosen, rejected); returns the loss."""
    texts = [rm_text(p, c) for p, c, _ in batch] + [rm_text(p, r) for p, _, r in batch]
    with torch.autocast("cuda", dtype=torch.float16):
        r = m(**_enc(tok, texts)).logits[:, 0].float()
    loss = -F.logsigmoid(r[:len(batch)] - r[len(batch):]).mean()
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    return loss.item()


def train_bt(tok, m, pairs, epochs, lr, bs=C.rm_bs, seed=C.seed, log_every=200):
    """Bradley-Terry training on (prompt, chosen, rejected); length-grouped batches, shuffled each epoch."""
    rng = random.Random(seed)
    lens = [len(p) + max(len(c), len(r)) for p, c, r in pairs]
    order = sorted(range(len(pairs)), key=lambda i: lens[i])
    batches = [order[i:i + bs] for i in range(0, len(order), bs)]
    total = epochs * len(batches)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    scaler = torch.amp.GradScaler()
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.train()
    step, run, losses, t0 = 0, [], [], time.time()
    for _ in range(epochs):
        rng.shuffle(batches)
        for b in batches:
            run.append(bt_step(tok, m, [pairs[i] for i in b], opt, scaler, params))
            sched.step()
            step += 1
            if step % log_every == 0 or step == total:
                losses.append({"step": step, "loss": sum(run) / len(run)})
                print(f"rm step {step}/{total} loss {losses[-1]['loss']:.4f} {time.time() - t0:.0f}s", flush=True)
                run = []
    m.gradient_checkpointing_disable()
    m.eval()
    return losses


def test_pairs(n=None):
    return [(render_prompt(p["ctx"]), p["chosen"], p["rejected"]) for p in load("rm_test")[:n]]


def train(labels, n=None, out=None):
    """n: use only the first n train pairs (smaller-data RM ablation); out: run-dir name (default rm_h)."""
    hh = load("train_pairs")[:n or C.n_rm_train]
    pairs = [(render_prompt(p["ctx"]), p["chosen"], p["rejected"]) for p in hh]
    out = C.runs / (out or "rm_h")
    tok, m = load_rm(trainable=True)
    t = time.time()
    losses = train_bt(tok, m, pairs, C.rm_epochs, C.rm_lr)
    m.save_pretrained(str(out))
    metrics = {"labels": labels, "n_train": len(pairs), "epochs": C.rm_epochs, "train_s": round(time.time() - t),
               "hh_test_acc": accuracy(tok, m, test_pairs()), "losses": losses}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print({k: v for k, v in metrics.items() if k != "losses"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--labels", choices=["human"], default="human")
    ap.add_argument("--n", type=int, default=None, help="human labels: train on the first n pairs only")
    ap.add_argument("--out", default=None, help="output dir under runs/ (default rm_h)")
    a = ap.parse_args()
    train(a.labels, a.n, a.out)
