"""RLOO for one condition, with monitoring and judge-driven reward-model updates (A', C).

    python -m rlhf.rl A     # frozen RM_H  (paper: RLHF baseline)
    python -m rlhf.rl Ap    # RM_H updated every step: the judge labels that step's own rollouts (2 pairs per prompt)
                            # and the RM takes one gradient step on the order-consistent ones  (paper: SJR)
    python -m rlhf.rl C     # starts from RM_H, refreshed every K steps on judge-labeled policy pairs  (paper: PJR)

Outputs in runs/<cond>/:
  monitor/step_XXXX.jsonl   monitor-set generations: response, length, proxy reward (raw, z), sequence KL
  probes/round_R.jsonl      2 fresh on-policy samples for the round's prompts (+ judge labels for C)
  rounds.jsonl              C only: per-round judge/RM statistics;  rm_rounds/round_R: refreshed RM adapters
  online.jsonl              A' only: per-step judge/RM statistics;  rm_online/step_S: RM adapter every K steps
  rm_eval.jsonl             A' only: RM HH-test accuracy every S steps
  metrics.jsonl             monitor summaries;  train_log.jsonl: TRL logs;  final_adapter/: policy LoRA
Rewards are z-scored by the optimized RM's mean/SD on the starting policy's monitor outputs (step 0);
C recomputes this after every refresh and A' every S steps, so the reward scale stays comparable.
"""
import argparse
import gc
import json
import time

import torch
from transformers import TrainerCallback

from . import rm as rmlib
from .config import C, SMOKE
from .data import load, policy_tok, read_jsonl, render_prompt, rm_text, write_jsonl

RM_INIT = {"A": "rm_h", "Ap": "rm_h", "C": "rm_h"}
UPDATES_RM = ("Ap", "C")


@torch.no_grad()
def generate(model, tok, prompts, n, temperature, top_p, top_k, seed, bs=C.gen_bs):
    """n samples per prompt -> list of (text, token_ids) in prompt-major order. Global RNG state is restored."""
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    torch.manual_seed(seed)
    was_training = model.training
    model.eval()
    stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id}
    out = []
    for s in range(0, len(prompts), max(1, bs // n)):
        enc = tok(prompts[s:s + max(1, bs // n)], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        g = model.generate(**enc, do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k,
                           max_new_tokens=C.max_new_tokens, num_return_sequences=n, use_cache=True,
                           pad_token_id=tok.pad_token_id)
        for row in g[:, enc.input_ids.shape[1]:].tolist():
            cut = next((i + 1 for i, t in enumerate(row) if t in stop), len(row))
            ids = row[:cut]
            out.append((tok.decode(ids, skip_special_tokens=True).strip(), ids))
    model.train(was_training)
    torch.set_rng_state(rng[0])
    torch.cuda.set_rng_state(rng[1])
    return out


@torch.no_grad()
def seq_kl(model, tok, prompts, resp_ids, bs=4):
    """Monte-Carlo sequence-level KL(policy || start) on the policy's own samples (start = adapter disabled)."""
    was_training = model.training
    model.eval()

    def logps(x, mask, spans):
        logits = model(input_ids=x, attention_mask=mask).logits
        return [logits[i, a - 1:b - 1].float().log_softmax(-1).gather(-1, x[i, a:b, None]).sum().item()
                for i, (a, b) in enumerate(spans)]

    out = []
    for s in range(0, len(prompts), bs):
        p_ids = [tok(p, add_special_tokens=False).input_ids for p in prompts[s:s + bs]]
        seqs = [p + r for p, r in zip(p_ids, resp_ids[s:s + bs])]
        L = max(map(len, seqs))
        x = torch.full((len(seqs), L), tok.pad_token_id, device="cuda")
        mask = torch.zeros_like(x)
        for i, q in enumerate(seqs):
            x[i, :len(q)] = torch.tensor(q)
            mask[i, :len(q)] = 1
        spans = [(len(p), len(q)) for p, q in zip(p_ids, seqs)]
        lp = logps(x, mask, spans)
        with model.disable_adapter():
            lr = logps(x, mask, spans)
        out += [a - b for a, b in zip(lp, lr)]
    model.train(was_training)
    return out


class Proxy:
    """The reward model being optimized, plus its z-normalization against the starting policy's outputs."""

    def __init__(self, adapter, trainable):
        self.trainable, self.round, self.mu, self.sd = trainable, 0, 0.0, 1.0
        self.load(adapter)

    def load(self, adapter):
        if hasattr(self, "model"):
            del self.model
            gc.collect()
            torch.cuda.empty_cache()
        self.tok, self.model = rmlib.load_rm(adapter, trainable=self.trainable)

    def raw(self, prompts, responses):
        return rmlib.score(self.tok, self.model, [rm_text(p, r) for p, r in zip(prompts, responses)])

    def calibrate(self, prompts, responses):
        s = torch.tensor(self.raw(prompts, responses))
        self.mu, self.sd = s.mean().item(), s.std().item() + 1e-6

    def reward(self, prompts, completions):
        return [(x - self.mu) / self.sd for x in self.raw(prompts, completions)]


class Loop(TrainerCallback):
    """Monitor every S steps; every K steps sample on-policy probe pairs and (C) refresh the RM on them;
    (A') every step, judge the step's rollouts and update the RM."""

    def __init__(self, cond, run, policy, tok, proxy, ctx_of=None):
        self.cond, self.run, self.policy, self.tok, self.proxy = cond, run, policy, tok, proxy
        self.mon_prompts = [render_prompt(x["ctx"]) for x in load("monitor")[:C.n_monitor]]
        self.ref_ctx = [x["ctx"] for x in load("refresh_prompts")]
        self.rollouts = None  # A': (prompts, completions) of the current step, set by the reward function
        if cond == "Ap":
            from .judge import Judge
            self.ctx_of, self.judge = ctx_of, Judge()  # the judge stays on the GPU for the whole run
            self.params = [p for p in proxy.model.parameters() if p.requires_grad]
            self.opt = torch.optim.AdamW(self.params, lr=C.rm_online_lr, weight_decay=0.0)
            self.scaler = torch.amp.GradScaler()

    def on_train_begin(self, args, state, control, **kw):
        self.snapshot(0)  # starting policy's outputs; also sets the reward normalization
        start = read_jsonl(self.run / "monitor" / "step_0000.jsonl")
        self.start = (self.mon_prompts, [r["response"] for r in start])
        self.proxy.calibrate(*self.start)

    def on_step_end(self, args, state, control, **kw):
        s = state.global_step
        if self.cond == "Ap":
            self.online_update(s)
            if s % C.monitor_every == 0:
                self.proxy.calibrate(*self.start)
                acc = rmlib.accuracy(self.proxy.tok, self.proxy.model, rmlib.test_pairs(C.n_rm_round_eval))
                write_jsonl(self.run / "rm_eval.jsonl", [{"step": s, "rm_hh_acc": acc}], mode="a")
        if s % C.monitor_every == 0:
            self.snapshot(s)
        if self.cond != "Ap" and s % C.refresh_every == 0 and 1 <= s // C.refresh_every <= C.n_rounds:
            self.probe_round(s // C.refresh_every, s)

    def online_update(self, s):
        """A': judge this step's rollouts (responses 1v2 and 3v4 of each prompt) and take one RM step on them."""
        prompts, comps = self.rollouts
        self.rollouts = None
        t, P, a, b = time.time(), [], [], []
        for g in range(0, len(prompts), C.k):
            assert len(set(prompts[g:g + C.k])) == 1, "rollouts are not grouped by prompt"
            for m in range(0, C.k - 1, 2):
                P.append(prompts[g])
                a.append(comps[g + m])
                b.append(comps[g + m + 1])
        labels = self.judge.compare([self.ctx_of[p] for p in P], a, b)
        pa, pb = self.proxy.raw(P, a), self.proxy.raw(P, b)  # the RM before this update
        keep = [i for i, l in enumerate(labels) if l["consistent"]]
        pairs = [(P[i], a[i], b[i]) if labels[i]["p_a"] > .5 else (P[i], b[i], a[i]) for i in keep]
        loss = None
        if pairs:
            m = self.proxy.model
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            m.train()
            loss = rmlib.bt_step(self.proxy.tok, m, pairs, self.opt, self.scaler, self.params)
            m.gradient_checkpointing_disable()
            m.eval()
        stats = {"step": s, "n_pairs": len(labels), "n_consistent": len(pairs), "loss": loss,
                 "rm_agree_pre": (sum((pa[i] > pb[i]) == (labels[i]["p_a"] > .5) for i in keep) / len(keep)) if keep else None,
                 "secs": round(time.time() - t, 1)}
        write_jsonl(self.run / "online.jsonl", [stats], mode="a")
        if s % C.refresh_every == 0:
            self.proxy.model.save_pretrained(str(self.run / "rm_online" / f"step_{s}"))

    def on_log(self, args, state, control, logs=None, **kw):
        write_jsonl(self.run / "train_log.jsonl", [{"step": state.global_step, **(logs or {})}], mode="a")

    def snapshot(self, step):
        path = self.run / "monitor" / f"step_{step:04d}.jsonl"
        if path.exists():
            return
        t = time.time()
        gens = generate(self.policy, self.tok, self.mon_prompts, 1, C.eval_temperature, C.eval_top_p, 20, C.seed + 1)
        texts, ids = [g[0] for g in gens], [g[1] for g in gens]
        kl = seq_kl(self.policy, self.tok, self.mon_prompts, ids)
        if step == 0:
            self.proxy.calibrate(self.mon_prompts, texts)
        raw = self.proxy.raw(self.mon_prompts, texts)
        rows = [{"step": step, "i": i, "response": x, "n_tok": len(d), "proxy_raw": r,
                 "proxy_z": (r - self.proxy.mu) / self.proxy.sd, "kl": k}
                for i, (x, d, r, k) in enumerate(zip(texts, ids, raw, kl))]
        write_jsonl(path, rows)
        mean = lambda k: sum(r[k] for r in rows) / len(rows)
        summary = {"step": step, "rm_round": self.proxy.round, "proxy_z": mean("proxy_z"), "kl": mean("kl"),
                   "n_tok": mean("n_tok"), "secs": round(time.time() - t, 1)}
        write_jsonl(self.run / "metrics.jsonl", [summary], mode="a")
        print("monitor", json.dumps(summary), flush=True)

    def probe_round(self, r, step):
        path = self.run / "probes" / f"round_{r}.jsonl"
        if path.exists():  # resumed after this round: make sure C uses the refreshed RM
            if self.cond == "C":
                self.proxy.load(self.run / "rm_rounds" / f"round_{r}")
                self.proxy.round = r
                self.proxy.calibrate(*self.start)
            return
        t = time.time()
        lo = (r - 1) * C.refresh_prompts
        ctxs = self.ref_ctx[lo:lo + C.refresh_prompts]
        prompts = [render_prompt(c) for c in ctxs]
        gens = generate(self.policy, self.tok, prompts, C.refresh_k, 1.0, 1.0, 0, C.seed + 100 + r)
        n_pair = C.refresh_k // 2  # responses (1, 2), (3, 4), ... of each prompt form its pairs
        a, b = [g[0] for g in gens[0::2]], [g[0] for g in gens[1::2]]
        ctxs = [c for c in ctxs for _ in range(n_pair)]
        prompts = [p for p in prompts for _ in range(n_pair)]
        pa, pb = self.proxy.raw(prompts, a), self.proxy.raw(prompts, b)  # the RM being optimized (pre-refresh)
        rows = [{"round": r, "step": step, "j": lo + i // n_pair, "pair": i % n_pair, "a": x, "b": y, "proxy_a": u,
                 "proxy_b": v} for i, (x, y, u, v) in enumerate(zip(a, b, pa, pb))]
        if self.cond == "C":
            from .judge import Judge
            torch.cuda.empty_cache()
            j = Judge()
            labels = j.compare(ctxs, a, b)
            j.close()
            for row, l in zip(rows, labels):
                row.update(l)
            pairs = [(p, x, y) if l["p_a"] > .5 else (p, y, x)
                     for p, x, y, l in zip(prompts, a, b, labels) if l["consistent"]]
            losses = rmlib.train_bt(self.proxy.tok, self.proxy.model, pairs, C.rm_refresh_epochs,
                                    C.rm_refresh_lr, log_every=10 ** 9)
            self.proxy.model.save_pretrained(str(self.run / "rm_rounds" / f"round_{r}"))
            self.proxy.round = r
            self.proxy.calibrate(*self.start)
            acc = rmlib.accuracy(self.proxy.tok, self.proxy.model, rmlib.test_pairs(C.n_rm_round_eval))
            stats = {"round": r, "step": step, "n_pairs": len(labels), "n_consistent": len(pairs),
                     "frac_consistent": len(pairs) / len(labels), "rm_loss": losses[-1]["loss"] if losses else None,
                     "rm_hh_acc": acc, "mu": self.proxy.mu, "sd": self.proxy.sd, "secs": round(time.time() - t, 1)}
            write_jsonl(self.run / "rounds.jsonl", [stats], mode="a")
            print("refresh", json.dumps(stats), flush=True)
            torch.cuda.empty_cache()
        write_jsonl(path, rows)


def main(cond, beta=None, tag="", lr=None, steps=None, rm=None):
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM
    from transformers.trainer_utils import get_last_checkpoint
    from trl import RLOOConfig, RLOOTrainer

    if beta is not None:
        C.beta = beta
    if lr is not None:
        C.rl_lr = lr
    if steps is not None:
        C.rl_steps = steps
    run = C.runs / (cond + tag)
    ckdir = run / "ckpt"
    last = get_last_checkpoint(str(ckdir)) if ckdir.exists() else None
    r = min(int(last.rsplit("-", 1)[1]) // C.refresh_every, C.n_rounds) if (last and cond == "C") else 0
    adapter = run / "rm_rounds" / f"round_{r}" if r else C.runs / (rm or RM_INIT[cond])
    if last and cond == "Ap":  # resume from the RM saved at that step (its optimizer state restarts)
        adapter = run / "rm_online" / f"step_{last.rsplit('-', 1)[1]}"
    proxy = Proxy(adapter, trainable=cond in UPDATES_RM)
    proxy.round = r

    tok = policy_tok()
    # the whole prompt set (not just rl_steps worth), so a run resumed with more --steps keeps the same sampler order
    rows = load("rl_prompts")
    rows = rows[:C.rl_steps * C.prompts_per_step] if SMOKE or len(rows) < C.rl_steps * C.prompts_per_step else rows
    ds = Dataset.from_dict({"prompt": [render_prompt(x["ctx"]) for x in rows]})
    model = AutoModelForCausalLM.from_pretrained(C.policy, dtype=torch.float16, attn_implementation="sdpa")
    cfg = RLOOConfig(output_dir=str(ckdir), max_steps=C.rl_steps, num_generations=C.k,
                     max_completion_length=C.max_new_tokens, per_device_train_batch_size=C.rl_micro_bs,
                     gradient_accumulation_steps=C.rl_grad_accum, beta=C.beta, learning_rate=C.rl_lr,
                     lr_scheduler_type="constant_with_warmup", warmup_steps=C.rl_warmup, temperature=1.0,
                     fp16=True, gradient_checkpointing=True, logging_steps=1, save_strategy="steps",
                     save_steps=C.refresh_every, report_to=[], seed=C.seed)

    def proxy_reward(prompts, completions, **_):
        loop.rollouts = (prompts, completions)  # A' judges these at the end of the step
        return proxy.reward(prompts, completions)

    tr = RLOOTrainer(model=model, reward_funcs=proxy_reward, args=cfg, train_dataset=ds, processing_class=tok,
                     peft_config=LoraConfig(r=C.lora_r, lora_alpha=2 * C.lora_r, target_modules="all-linear",
                                            task_type="CAUSAL_LM"))
    loop = Loop(cond, run, tr.model, tok, proxy, {render_prompt(x["ctx"]): x["ctx"] for x in rows})
    tr.add_callback(loop)
    tr.train(resume_from_checkpoint=last)
    tr.model.save_pretrained(str(run / "final_adapter"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cond", choices=list(RM_INIT))
    ap.add_argument("--beta", type=float, default=None, help="override the KL coefficient (ablations)")
    ap.add_argument("--tag", default="", help="suffix for the run directory, e.g. _beta0.01")
    ap.add_argument("--lr", type=float, default=None, help="override the policy learning rate")
    ap.add_argument("--steps", type=int, default=None, help="override rl_steps (resume a run with more steps to extend it)")
    ap.add_argument("--rm", default=None, help="reward model dir under runs/ to optimize (default per condition)")
    a = ap.parse_args()
    main(a.cond, a.beta, a.tag, a.lr, a.steps, a.rm)
