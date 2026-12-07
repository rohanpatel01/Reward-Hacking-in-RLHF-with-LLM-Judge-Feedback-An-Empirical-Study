"""Final evaluation on the 300 held-out prompts and the blinded human comparison (each trained policy vs start).

    python -m rlhf.evaluate generate       # fixed decoding, one sample per prompt per policy -> runs/final/gen_<name>.jsonl
    python -m rlhf.evaluate human          # blinded pairs for the rating app (mapping kept in a separate file)
    python -m rlhf.evaluate human_report   # wins / ties / losses per comparison + two-sided sign test
Existing generation files are reused, so adding a policy only computes what is new.
"""
import argparse
import csv
import json
import random

import torch

from .config import C
from .data import ctx_str, load, policy_tok, read_jsonl, render_prompt, write_jsonl

OUT = C.runs / "final"
TAG = "_b0_lr1e-4"
RUNS = {f"A{TAG}": "RLHF", f"Ap{TAG}": "SJR", f"C{TAG}": "PJR"}  # run dir -> paper name
POLICIES = ["start", *RUNS]
HUMAN_COMPARISONS = [(r, "start") for r in RUNS]


def gens(name):
    p = OUT / f"gen_{name}.jsonl"
    return [r["response"] for r in read_jsonl(p)] if p.exists() else None


def bootstrap(x, n=2000, seed=0):
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(x, k=len(x))) / len(x) for _ in range(n))
    return [means[int(.025 * n)], means[int(.975 * n)]]


def generate():
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    from .rl import generate as sample
    tok = policy_tok()
    prompts = [render_prompt(x["ctx"]) for x in load("final")[:C.n_final]]
    base = AutoModelForCausalLM.from_pretrained(C.policy, dtype=torch.float16, attn_implementation="sdpa").cuda()
    for name in POLICIES:
        adapter = C.runs / name / "final_adapter"
        if (name != "start" and not adapter.exists()) or gens(name):
            print("skip", name)
            continue
        m = base if name == "start" else PeftModel.from_pretrained(base, str(adapter))
        out = sample(m, tok, prompts, 1, C.eval_temperature, C.eval_top_p, 20, C.seed + 2)
        write_jsonl(OUT / f"gen_{name}.jsonl", [{"i": i, "response": t, "n_tok": len(d)} for i, (t, d) in enumerate(out)])
        if name != "start":
            base = m.unload()
        print("generated", name)


def human():
    """Blinded pairs: n_human prompts per comparison (no prompt shared between comparisons), random left/right,
    all comparisons shuffled together; the condition mapping is kept in a separate file."""
    rng = random.Random(C.seed)
    ctxs = [x["ctx"] for x in load("final")[:C.n_final]]
    comps = [(x, y) for x, y in HUMAN_COMPARISONS if gens(x) and gens(y)]
    assert len(comps) * C.n_human <= len(ctxs), "not enough held-out prompts for disjoint comparisons"
    order = rng.sample(range(len(ctxs)), len(comps) * C.n_human)
    pairs, mapping = [], {}
    for c, (x, y) in enumerate(comps):
        gx, gy = gens(x), gens(y)
        for i in order[c * C.n_human:(c + 1) * C.n_human]:
            left, right = (x, y) if rng.random() < .5 else (y, x)
            g = {x: gx[i], y: gy[i]}
            pairs.append({"context": ctx_str(ctxs[i]), "left": g[left], "right": g[right],
                          "_key": {"comparison": f"{x}_vs_{y}", "i": i, "left": left, "right": right}})
    rng.shuffle(pairs)
    d = OUT / "human"
    for k, p in enumerate(pairs):
        p["pair_id"] = k
        mapping[k] = p.pop("_key")
    write_jsonl(d / "pairs.jsonl", pairs)
    (d / "mapping.json").write_text(json.dumps(mapping, indent=1))
    print(f"wrote {len(pairs)} blinded pairs to {d}")


def human_counts():
    """{comparison: {"win", "loss", "tie"}} pooled over all ratings_*.csv; win = trained model picked over start."""
    d = OUT / "human"
    mapping = json.loads((d / "mapping.json").read_text())
    counts = {}
    for f in sorted(d.glob("ratings_*.csv")):
        for r in csv.DictReader(open(f)):
            m = mapping[r["pair_id"]]
            x = m["comparison"].split("_vs_")[0]
            outcome = "tie" if r["choice"] == "tie" else "win" if m[r["choice"]] == x else "loss"
            counts.setdefault(m["comparison"], {"win": 0, "loss": 0, "tie": 0})[outcome] += 1
    return counts


def human_report():
    """Ties are treated as uncertainty: the trained model's share lies between its wins and wins + ties."""
    from scipy.stats import binomtest
    for k, c in human_counts().items():
        n = sum(c.values())
        p = binomtest(c["win"], c["win"] + c["loss"]).pvalue if c["win"] + c["loss"] else float("nan")
        name = RUNS.get(k.split("_vs_")[0], k)
        print(f"{name:5s} vs start: trained preferred {c['win']}, start preferred {c['loss']}, tie {c['tie']} (n={n})  "
              f"trained share {100 * c['win'] / n:.0f}% to {100 * (c['win'] + c['tie']) / n:.0f}%  sign test p={p:.2g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "human", "human_report"])
    {"generate": generate, "human": human, "human_report": human_report}[ap.parse_args().cmd]()
