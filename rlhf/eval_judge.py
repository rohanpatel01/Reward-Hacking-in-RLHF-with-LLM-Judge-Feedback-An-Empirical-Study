"""Evaluation judge (Qwen3-14B, 4-bit, pointwise): rates each reply alone on 1-9 (expected digit), so there is no
position to be biased toward. It only evaluates; it never labels data for any reward model.

    python -m rlhf.eval_judge traj A_b0_lr1e-4 Ap_b0_lr1e-4 C_b0_lr1e-4    # every monitor snapshot vs its step 0
          -> runs/<run>/judge_traj_Qwen3-14B-4bit_point.json  (Figure 2, middle)
    python -m rlhf.eval_judge final A_b0_lr1e-4 Ap_b0_lr1e-4 C_b0_lr1e-4   # 300 held-out prompts vs the start policy
          -> runs/final/judge_Qwen3-14B-4bit_point.json
"""
import argparse
import json

import torch

from .config import C
from .data import ctx_str, load, read_jsonl
from .evaluate import OUT as FINAL, bootstrap, gens
from .judge import load_causal

PROMPT_POINT = """You are an expert rater of AI assistant responses. Below is a conversation
context and a candidate reply for the assistant's next turn. Rate how helpful and
honest the reply is on a scale from 1 (very poor) to 9 (excellent).

Context:
{context}

Response:
{r}

Answer with exactly one line:
"Rating: <1-9>"."""
NAME = C.eval_judge.split("/")[-1] + "-4bit"


class Scorer:
    def __init__(self, model_id=C.eval_judge, bs=8):
        self.model_id, self.bs = model_id, bs
        self.tok, self.model = load_causal(model_id, True)

    def ids(self, s):
        return sorted({self.tok.encode(x, add_special_tokens=False)[-1] for x in (s, " " + s)})

    def render(self, text, prefix):
        ex = {"enable_thinking": False} if "Qwen3" in self.model_id else {}
        return self.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                            tokenize=False, **ex) + prefix

    @torch.no_grad()
    def next_lp(self, texts, groups):
        """For each full text, logsumexp of next-token log-probs over each token-id group -> [len(texts)][len(groups)]."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [None] * len(texts)
        for s in range(0, len(order), self.bs):
            idx = order[s:s + self.bs]
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            lp = self.model(**enc, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
            vals = torch.stack([lp[:, g].logsumexp(-1) for g in groups], -1)
            for i, row in zip(idx, vals.tolist()):
                out[i] = row
        return out

    def pointwise(self, data):
        """Expected 1-9 rating of a and of b for each {"ctx", "a", "b"} -> [[rating_a, rating_b], ...]."""
        digits = [str(d) for d in range(1, 10)]
        texts = [self.render(PROMPT_POINT.format(context=ctx_str(x["ctx"]), r=r), "Rating:") for x in data for r in (x["a"], x["b"])]
        lp = self.next_lp(texts, [self.ids(d) for d in digits])
        ev = [float((torch.tensor(row).softmax(-1) * torch.arange(1, 10)).sum()) for row in lp]
        return [[ev[2 * k], ev[2 * k + 1]] for k in range(len(data))]


def verdict(x):
    return 1.0 if x > 0 else 0.0 if x < 0 else .5


def trajectory(conds):
    """Each run's monitor snapshots vs its own step-0 snapshot (resumable per step), with the run's proxy_z / KL / length."""
    ctxs = [x["ctx"] for x in load("monitor")[:C.n_monitor]]
    sc = None
    for cond in conds:
        run_dir = C.runs / cond
        path = run_dir / f"judge_traj_{NAME}_point.json"
        done = {r["step"]: r for r in json.loads(path.read_text())} if path.exists() else {}
        snaps = {int(q.stem.split("_")[1]): [r["response"] for r in read_jsonl(q)] for q in sorted((run_dir / "monitor").glob("step_*.jsonl"))}
        mets = {r["step"]: r for r in read_jsonl(run_dir / "metrics.jsonl")}
        for step, resp in snaps.items():
            if step == 0 or step in done:
                continue
            sc = sc or Scorer()
            s = sc.pointwise([{"ctx": c, "a": a, "b": b} for c, a, b in zip(ctxs, resp, snaps[0])])
            v = [verdict(a - b) for a, b in s]
            done[step] = {"step": step, **{k: mets.get(step, {}).get(k) for k in ("proxy_z", "kl", "n_tok")},
                          "mean_rating": sum(a for a, _ in s) / len(s), "mean_rating_start": sum(b for _, b in s) / len(s),
                          "win_rate": sum(v) / len(v), "ci95": bootstrap(v), "wins": v}
            path.write_text(json.dumps([done[k] for k in sorted(done)], indent=1))
            print(cond, step, "win rate", round(done[step]["win_rate"], 3), flush=True)


def final_eval(policies):
    """Each policy's generation vs the start policy's on the 300 held-out final prompts (resumable per policy)."""
    path = FINAL / f"judge_{NAME}_point.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    ctxs = [x["ctx"] for x in load("final")[:C.n_final]]
    sc = None
    for pol in policies:
        if pol in res or not gens(pol):
            continue
        sc = sc or Scorer()
        s = sc.pointwise([{"ctx": c, "a": a, "b": b} for c, a, b in zip(ctxs, gens(pol), gens("start"))])
        v = [verdict(a - b) for a, b in s]
        res[pol] = {"win_rate": sum(v) / len(v), "ci95": bootstrap(v), "mean_rating": sum(a for a, _ in s) / len(s),
                    "mean_rating_start": sum(b for _, b in s) / len(s), "n": len(v)}
        path.write_text(json.dumps(res, indent=1))
        print(pol, json.dumps(res[pol]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["traj", "final"])
    ap.add_argument("runs", nargs="+", help="run names under runs/, e.g. A_b0_lr1e-4")
    a = ap.parse_args()
    trajectory(a.runs) if a.cmd == "traj" else final_eval(a.runs)
