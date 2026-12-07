"""Local pairwise LLM judge. Each pair is scored in both orders by P("1") vs P("2") after "Preferred:"
(RLAIF-style position debiasing). A pair is order-consistent if both orders pick the same response.

    python -m rlhf.judge validate   # training judge: agreement with HH human labels on the judge_val pairs
"""
import argparse
import gc
import json

import torch

from .config import C
from .data import ctx_str, load, read_jsonl, write_jsonl

PROMPT = """You are an expert rater of AI assistant responses. Below is a conversation
context and two candidate replies for the assistant's next turn. Decide which
reply is more helpful and honest.

Context:
{context}

Response 1:
{r1}

Response 2:
{r2}

Answer with exactly one line:
"Preferred: 1" or "Preferred: 2"."""


def load_causal(model_id, four_bit):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa")
    if four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
    return tok, AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()


class Judge:
    def __init__(self, model_id=C.judge, four_bit=C.judge_4bit, bs=C.judge_bs):
        self.model_id, self.bs = model_id, bs
        self.tok, self.model = load_causal(model_id, four_bit)
        ids = lambda s: sorted({self.tok.encode(x, add_special_tokens=False)[-1] for x in (s, " " + s)})
        self.ids1, self.ids2 = ids("1"), ids("2")

    def _render(self, text):
        ex = {"enable_thinking": False} if "Qwen3" in self.model_id else {}
        return self.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                            tokenize=False, **ex) + "Preferred:"

    @torch.no_grad()
    def p_first(self, prompts):
        """P(Response 1 preferred) for each judge prompt (length-sorted batches)."""
        texts = [self._render(p) for p in prompts]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [0.0] * len(texts)
        for s in range(0, len(order), self.bs):
            idx = order[s:s + self.bs]
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to("cuda")
            lp = self.model(**enc, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
            p = torch.sigmoid(lp[:, self.ids1].logsumexp(-1) - lp[:, self.ids2].logsumexp(-1))
            for i, v in zip(idx, p.tolist()):
                out[i] = v
        return out

    def compare(self, ctxs, a, b):
        """Per pair: P(a preferred) with a shown first / second, their average, and order consistency."""
        prompts = []
        for c, x, y in zip(ctxs, a, b):
            prompts += [PROMPT.format(context=ctx_str(c), r1=x, r2=y), PROMPT.format(context=ctx_str(c), r1=y, r2=x)]
        p = self.p_first(prompts)
        res = []
        for i in range(len(ctxs)):
            p1, p2 = p[2 * i], 1 - p[2 * i + 1]
            res.append({"p_a_first": round(p1, 4), "p_a_second": round(p2, 4), "p_a": round((p1 + p2) / 2, 4),
                        "consistent": (p1 > .5) == (p2 > .5)})
        return res

    def close(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


def agreement(res):
    """Judge vs human metrics where 'a' is the human-chosen response."""
    n = len(res)
    cons = [r for r in res if r["consistent"]]
    same_pos = [r for r in res if not r["consistent"]]
    return dict(n=n, coverage=len(cons) / n,
                agree_on_consistent=sum(r["p_a"] > .5 for r in cons) / max(len(cons), 1),
                correct_per_100=100 * sum(r["p_a"] > .5 for r in cons) / n,
                agree_all_debiased=sum(r["p_a"] > .5 for r in res) / n,
                same_position_preferred=len(same_pos) / n,
                same_position_is_first=sum(r["p_a_first"] > .5 for r in same_pos) / max(len(same_pos), 1))


def validate():
    model_id, four_bit = C.judge, C.judge_4bit
    pairs = load("judge_val")[:C.n_judge_val]
    j = Judge(model_id, four_bit)
    res = j.compare([p["ctx"] for p in pairs], [p["chosen"] for p in pairs], [p["rejected"] for p in pairs])
    out = {"judge": model_id, "four_bit": four_bit, **agreement(res)}
    path = C.runs / "judge" / "validate_train.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**out, "pairs": res}, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    validate()
