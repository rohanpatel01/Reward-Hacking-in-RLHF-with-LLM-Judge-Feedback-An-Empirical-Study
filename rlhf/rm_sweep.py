"""Offline reward-model learning-rate sweep on the RLHF baseline's saved policy outputs.

    python -m rlhf.rm_sweep collect --steps 100 500 900   # per S4 checkpoint: 4 responses/prompt, judge both pairs
    python -m rlhf.rm_sweep sweep --style c               # RM_H baseline + C-style refresh at each lr / epochs
    python -m rlhf.rm_sweep sweep --style ap              # A'-style: one step per 13 pairs, optimizer kept
    python -m rlhf.rm_sweep sweep --style c2              # C-style with both pairs per prompt (4 responses/prompt)
    python -m rlhf.rm_sweep report                        # report.md + sweep.png

Each setting starts from RM_H and walks the checkpoints in order: train on checkpoint r, then measure judge agreement
on checkpoint r+1 (unseen), judge agreement on the pairs just trained on, and HH human-label accuracy.
"""
import argparse
import gc
import json
import random
import time
from pathlib import Path

import torch

from . import rm as rmlib
from .config import C, SMOKE
from .data import _distinct_ctxs, load, policy_tok, read_jsonl, render_prompt, write_jsonl

S4 = C.runs / "A_b0_lr1e-4"
STEPS = [2, 4] if SMOKE else [100, 300, 500, 700, 900]  # smoke runs save every 2 steps
N_PROMPTS = 500
LRS = [1e-5, 2e-5, 5e-5, 1e-4, 2e-4]
STYLES = {"c": "C-style (1 pair/prompt)", "c2": "C-style (2 pairs/prompt)", "ap": "A'-style"}
ONLINE_BS = 13  # ~ order-consistent pairs per RL step in A' (32 pairs x ~40%)


def sweep_prompts():
    """500 distinct HH train contexts per checkpoint that no other split uses (fixed once, then reused)."""
    path = C.data / "sweep_prompts.jsonl"
    if not path.exists():
        used = {json.dumps(x["ctx"]) for n in ("rl_prompts", "refresh_prompts") for x in load(n)}
        pool = _distinct_ctxs(load("train_pairs"), exclude=used)
        random.Random(C.seed + 2).shuffle(pool)
        write_jsonl(path, [{"ctx": c} for c in pool[:5 * N_PROMPTS]])  # 5 checkpoints; fixed so smoke runs don't change it
    return [x["ctx"] for x in read_jsonl(path)]


def collect(steps, n, out):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from .rl import generate
    ctxs, tok = sweep_prompts(), policy_tok()
    todo = [s for s in steps if not (out / f"pairs_step{s}.jsonl").exists()]
    for s in todo:
        if (out / f"gens_step{s}.jsonl").exists():
            continue
        t, k = time.time(), STEPS.index(s)
        cs = ctxs[k * N_PROMPTS:(k + 1) * N_PROMPTS][:n]
        base = AutoModelForCausalLM.from_pretrained(C.policy, dtype=torch.float16, attn_implementation="sdpa").cuda()
        model = PeftModel.from_pretrained(base, str(S4 / "ckpt" / f"checkpoint-{s}"))
        g = generate(model, tok, [render_prompt(c) for c in cs], 4, 1.0, 1.0, 0, C.seed + s)
        write_jsonl(out / f"gens_step{s}.jsonl",
                    [{"step": s, "j": j, "ctx": c, "responses": [x[0] for x in g[4 * j:4 * j + 4]],
                      "n_tok": [len(x[1]) for x in g[4 * j:4 * j + 4]]} for j, c in enumerate(cs)])
        print(f"generated step {s}: {len(cs)} prompts x 4 in {time.time() - t:.0f}s", flush=True)
        del model, base
        gc.collect()
        torch.cuda.empty_cache()
    if not todo:
        return
    from .judge import Judge
    judge = Judge()
    for s in todo:
        t, rows = time.time(), read_jsonl(out / f"gens_step{s}.jsonl")
        meta = [(r, k) for r in rows for k in (0, 1)]  # pair k = responses (2k, 2k+1)
        labels = judge.compare([r["ctx"] for r, _ in meta], [r["responses"][2 * k] for r, k in meta],
                               [r["responses"][2 * k + 1] for r, k in meta])
        write_jsonl(out / f"pairs_step{s}.jsonl",
                    [{"step": s, "j": r["j"], "pair": k, "ctx": r["ctx"], "a": r["responses"][2 * k],
                      "b": r["responses"][2 * k + 1], **l} for (r, k), l in zip(meta, labels)])
        print(f"judged step {s}: {sum(l['consistent'] for l in labels)}/{len(labels)} consistent "
              f"in {time.time() - t:.0f}s", flush=True)
    judge.close()


def judged(out, s, pair=None):
    """Order-consistent pairs at checkpoint s as (prompt, judge's pick, judge's reject)."""
    rows = [r for r in read_jsonl(out / f"pairs_step{s}.jsonl") if r["consistent"] and pair in (None, r["pair"])]
    return [(render_prompt(r["ctx"]), *((r["a"], r["b"]) if r["p_a"] > .5 else (r["b"], r["a"]))) for r in rows]


def agree(tok, m, pairs):
    return {"acc": rmlib.accuracy(tok, m, pairs), "n": len(pairs)}


def train_online(tok, m, pairs, state, rng):
    """A'-style: shuffled chunks of ONLINE_BS pairs, one constant-lr step each; optimizer/scaler persist in state."""
    pairs = pairs[:]
    rng.shuffle(pairs)
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.train()
    losses = [rmlib.bt_step(tok, m, pairs[i:i + ONLINE_BS], state["opt"], state["scaler"], state["params"])
              for i in range(0, len(pairs), ONLINE_BS)]
    m.gradient_checkpointing_disable()
    m.eval()
    return sum(losses) / len(losses)


def sweep(style, out, lrs, n_hh):
    hh, data = rmlib.test_pairs(n_hh), {s: judged(out, s) for s in STEPS}
    path = out / f"sweep_{style}.jsonl"
    done = {r["name"] for r in read_jsonl(path)} if path.exists() else set()
    configs = ([("rm_h", None, None)] + [(f"c_lr{lr:g}_ep{e}", lr, e) for lr in lrs for e in (1, 2)]
               if style == "c" else [(f"c2_lr{lr:g}_ep{e}", lr, e) for lr in lrs for e in (1, 2)] if style == "c2"
               else [(f"ap_lr{lr:g}", lr, None) for lr in lrs])
    for name, lr, ep in configs:
        if name in done:
            continue
        t = time.time()
        tok, m = rmlib.load_rm(C.runs / "rm_h", trainable=lr is not None)
        rec = {"name": name, "style": style if lr else "baseline", "lr": lr, "epochs": ep, "rounds": []}
        if lr is None:  # untrained RM_H: agreement with the judge at every checkpoint (also the bonus check)
            rec["per_step"] = {s: agree(tok, m, data[s]) for s in STEPS}
            rec["hh_acc"] = rmlib.accuracy(tok, m, hh)
        else:
            params = [p for p in m.parameters() if p.requires_grad]
            state = {"opt": torch.optim.AdamW(params, lr=lr, weight_decay=0.0), "scaler": torch.amp.GradScaler(),
                     "params": params}
            rng = random.Random(C.seed)
            for r in range(1, len(STEPS)):
                s_train, s_test = STEPS[r - 1], STEPS[r]
                if style in ("c", "c2"):  # the real refresh (warmup + linear decay); c: 1 pair per prompt, c2: 2
                    train = judged(out, s_train, pair=0 if style == "c" else None)
                    loss = rmlib.train_bt(tok, m, train, ep, lr, log_every=10 ** 9)[-1]["loss"]
                else:
                    train = data[s_train]
                    loss = train_online(tok, m, train, state, rng)
                rec["rounds"].append({"round": r, "train_step": s_train, "test_step": s_test, "n_train": len(train),
                                      "loss": loss, "heldout": agree(tok, m, data[s_test]),
                                      "train": agree(tok, m, train), "hh_acc": rmlib.accuracy(tok, m, hh)})
                print(name, json.dumps(rec["rounds"][-1]), flush=True)
        rec["secs"] = round(time.time() - t)
        write_jsonl(path, [rec], mode="a")
        print(f"done {name} in {rec['secs']}s", flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()


def report(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    recs = [r for st in STYLES if (out / f"sweep_{st}.jsonl").exists() for r in read_jsonl(out / f"sweep_{st}.jsonl")]
    base = next(r for r in recs if r["style"] == "baseline")
    ps = {int(k): v for k, v in base["per_step"].items()}
    tests = STEPS[1:]
    base_pool = sum(ps[s]["acc"] * ps[s]["n"] for s in tests) / sum(ps[s]["n"] for s in tests)
    pc = {s: [r for r in read_jsonl(out / f"pairs_step{s}.jsonl")] for s in STEPS}
    ntok = {s: [t for r in read_jsonl(out / f"gens_step{s}.jsonl") for t in r["n_tok"]] for s in STEPS}
    L = ["# Reward-model learning-rate sweep (offline, S4 outputs)", "", 
         "## Judge vs RM_H on S4's outputs (bonus check)", "",
         "| S4 step | judged pairs | order-consistent | RM_H agrees with judge | mean response tokens |", "|---|---|---|---|---|"]
    for s in STEPS:
        L.append(f"| {s} | {len(pc[s])} | {ps[s]['n']} ({ps[s]['n'] / len(pc[s]):.0%}) | {ps[s]['acc']:.1%} | "
                 f"{sum(ntok[s]) / len(ntok[s]):.0f} |")
    L += ["", f"RM_H HH accuracy: {base['hh_acc']:.1%}. RM_H pooled agreement on the test checkpoints "
          f"({', '.join(map(str, tests))}): **{base_pool:.1%}**.", "",
          "## Sweep (pass = pooled held-out gain > 7 points and HH accuracy >= 67% every round)", "",
          "| setting | held-out agreement per round | pooled | gain | train-pair agreement (last) | min HH acc | pass |",
          "|---|---|---|---|---|---|---|"]
    picks = {}
    for r in sorted(recs, key=lambda r: (r["style"], r["lr"] or 0, r["epochs"] or 0)):
        if r["style"] == "baseline":
            continue
        rs = r["rounds"]
        pool = sum(x["heldout"]["acc"] * x["heldout"]["n"] for x in rs) / sum(x["heldout"]["n"] for x in rs)
        gain, hmin = pool - base_pool, min(x["hh_acc"] for x in rs)
        r["pass"] = gain > .07 and hmin >= .67
        if r["pass"] and r["style"] not in picks:
            picks[r["style"]] = r["name"]  # sorted by lr, then epochs
        per_round = " / ".join(f"{x['heldout']['acc']:.1%}" for x in rs)
        L.append(f"| {r['name']} | {per_round} | {pool:.1%} | "
                 f"{gain * 100:+.1f} | {rs[-1]['train']['acc']:.1%} | {hmin:.1%} | {'yes' if r['pass'] else 'no'} |")
    L += ["", "## Pick (smallest passing learning rate per style)", ""]
    L += [f"- {st}: {picks.get(st, 'none passes')}" for st in STYLES]
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    fig, ax = plt.subplots(len(STYLES), 3, figsize=(15, 4 * len(STYLES)), sharex=True, sharey="col")
    cmap = plt.get_cmap("viridis")
    for row, st in enumerate(STYLES):
        for r in (x for x in recs if x["style"] == st):
            xs = [x["round"] for x in r["rounds"]]
            kw = dict(color=cmap(LRS.index(r["lr"]) / (len(LRS) - 1)) if r["lr"] in LRS else "k",
                      ls="--" if r["epochs"] == 2 else "-", marker="o", ms=4, lw=1.8,
                      label=f"lr {r['lr']:g}" + (f", {r['epochs']} ep" if r["epochs"] else ""))
            for col, key in enumerate(("heldout", "train", "hh_acc")):
                ax[row, col].plot(xs, [x[key]["acc"] if key != "hh_acc" else x[key] for x in r["rounds"]], **kw)
        ax[row, 0].plot(range(1, len(STEPS)), [ps[s]["acc"] for s in tests], color="grey", ls=":", marker="s",
                        label="RM_H (no training)")
        ax[row, 2].axhline(base["hh_acc"], color="grey", ls=":")
        ax[row, 2].axhline(.67, color="firebrick", lw=1, ls="--")
        ax[row, 0].set_ylabel(STYLES[st] + "\nagreement / accuracy")
        ax[row, 0].legend(fontsize=7, ncol=2)
    for col, t in enumerate(("1. judge agreement, next checkpoint (unseen)", "2. judge agreement, pairs just trained on",
                             "3. HH human-label accuracy (red = 67% floor)")):
        ax[0, col].set_title(t, fontsize=10)
        ax[-1, col].set_xlabel("round (train on S4 step r, test on step r+1)")
        ax[-1, col].set_xticks(range(1, len(STEPS)), [f"{a}->{b}" for a, b in zip(STEPS, tests)])
    for a in ax.flat:
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "sweep.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "sweep", "report"])
    ap.add_argument("--steps", type=int, nargs="+", default=STEPS)
    ap.add_argument("--style", choices=list(STYLES), default="c")
    ap.add_argument("--lrs", type=float, nargs="+", default=LRS)
    ap.add_argument("--n", type=int, default=N_PROMPTS, help="prompts per checkpoint (smoke tests: small)")
    ap.add_argument("--n_hh", type=int, default=None, help="HH test pairs for accuracy (default: all 1,804)")
    ap.add_argument("--out", default=str(C.runs / "rm_sweep"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    {"collect": lambda: collect(a.steps, a.n, out), "sweep": lambda: sweep(a.style, out, a.lrs, a.n_hh),
     "report": lambda: report(out)}[a.cmd]()
