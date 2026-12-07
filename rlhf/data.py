"""HH-RLHF helpful-base parsing, splits, and the text formats shared by every model.

    python -m rlhf.data      # builds data/*.jsonl once (deterministic, seed in config)
"""
import json
import random
from functools import lru_cache

from .config import C

SEP = "\n\nAssistant:"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows, mode="w"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode) as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def parse_hh(text):
    """'\n\nHuman: ...\n\nAssistant: ...' -> chat messages."""
    msgs = []
    for turn in text.split("\n\nHuman: ")[1:]:
        h, *a = turn.split(SEP)
        msgs.append({"role": "user", "content": h.strip()})
        msgs += [{"role": "assistant", "content": x.strip()} for x in a]
    return msgs


@lru_cache
def policy_tok():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.policy)
    tok.padding_side = "left"
    return tok


def render_prompt(ctx):
    """Policy/RM prompt string (Qwen3 chat template, thinking disabled)."""
    return policy_tok().apply_chat_template(ctx, add_generation_prompt=True, tokenize=False,
                                            enable_thinking=False)


def rm_text(prompt, response):
    """Exactly what the proxy RM scores, in training and during RL (Qwen RM shares the policy template)."""
    return prompt + response.strip() + "<|im_end|>"


def ctx_str(ctx):
    """Conversation context as plain text for the judge prompt."""
    return "\n\n".join(f"{'Human' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in ctx)


def load(name):
    return read_jsonl(C.data / f"{name}.jsonl")


def _pairs(split):
    from datasets import load_dataset
    out = []
    for r in load_dataset("Anthropic/hh-rlhf", data_dir="helpful-base", split=split):
        c, rj = parse_hh(r["chosen"]), parse_hh(r["rejected"])
        if len(c) < 2 or c[:-1] != rj[:-1] or c[-1]["role"] != "assistant" or rj[-1]["role"] != "assistant":
            continue
        a, b = c[-1]["content"], rj[-1]["content"]
        if a and b and a != b:
            out.append({"ctx": c[:-1], "chosen": a, "rejected": b})
    lens = [len(x) for x in policy_tok()([render_prompt(p["ctx"]) for p in out]).input_ids]
    return [p for p, n in zip(out, lens) if n <= C.max_prompt_tokens]


def _distinct_ctxs(pairs, exclude=()):
    seen, out = set(exclude), []
    for p in pairs:
        k = json.dumps(p["ctx"])
        if k not in seen:
            seen.add(k)
            out.append(p["ctx"])
    return out


def build():
    if (C.data / "final.jsonl").exists():
        print("splits exist in", C.data)
        return
    train, test = _pairs("train"), _pairs("test")
    rng = random.Random(C.seed)
    rng.shuffle(test)
    judge_val = test[:200]
    ctxs = _distinct_ctxs(test[200:], exclude={json.dumps(p["ctx"]) for p in judge_val})
    monitor, final = ctxs[:200], ctxs[200:500]
    held = {json.dumps(c) for c in monitor + final}
    rm_test = [p for p in test if json.dumps(p["ctx"]) not in held]
    train_ctxs = _distinct_ctxs(train)
    rng.shuffle(train_ctxs)
    n_rl = 500 * 16
    splits = dict(train_pairs=train, rm_test=rm_test, judge_val=judge_val,
                  monitor=[{"ctx": c} for c in monitor], final=[{"ctx": c} for c in final],
                  rl_prompts=[{"ctx": c} for c in train_ctxs[:n_rl]],
                  refresh_prompts=[{"ctx": c} for c in train_ctxs[n_rl:n_rl + 4 * 500]])
    for k, v in splits.items():
        write_jsonl(C.data / f"{k}.jsonl", v)
        print(k, len(v))


def extend_prompts(name, n):
    """Grow rl_prompts / refresh_prompts to n distinct train contexts. Existing rows stay as the prefix (earlier runs
    unchanged); new ones avoid every other prompt split, including the RM sweep's."""
    rows = load(name)
    used = {json.dumps(x["ctx"]) for s in ("rl_prompts", "refresh_prompts", "sweep_prompts")
            if (C.data / f"{s}.jsonl").exists() for x in load(s)}
    pool = _distinct_ctxs([p for p in load("train_pairs")], exclude=used)
    random.Random(C.seed + {"rl_prompts": 1, "refresh_prompts": 3}[name]).shuffle(pool)
    rows += [{"ctx": c} for c in pool[:max(0, n - len(rows))]]
    write_jsonl(C.data / f"{name}.jsonl", rows)
    print(name, len(rows))


if __name__ == "__main__":
    import sys
    extend_prompts(sys.argv[2], int(sys.argv[3])) if sys.argv[1:2] == ["extend"] else build()  # extend refresh_prompts 4500
