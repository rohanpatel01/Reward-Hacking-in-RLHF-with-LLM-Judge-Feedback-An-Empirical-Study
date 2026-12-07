"""All experiment settings in one place. RLHF_SMOKE=1 shrinks everything and writes to smoke_tests/."""
import os
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SMOKE = os.environ.get("RLHF_SMOKE") == "1"

C = SimpleNamespace(
    data=ROOT / "data",
    runs=ROOT / ("smoke_tests/runs" if SMOKE else "runs"),
    seed=0,
    # models
    policy="Qwen/Qwen3-1.7B",
    rm_base="Qwen/Qwen3-0.6B",
    judge="Qwen/Qwen3-8B", judge_4bit=True,                    # training judge (SJR / PJR labels)
    eval_judge="Qwen/Qwen3-14B",                               # evaluation judge (4-bit, pointwise), never trains anything
    # data / splits (from HH helpful-base test split)
    max_prompt_tokens=512,
    n_judge_val=200, n_monitor=200, n_final=300, n_human=67,
    n_rm_train=None,          # None = all HH train pairs
    # reward models (Bradley-Terry, LoRA, fp16)
    rm_epochs=2, rm_lr=1e-4, rm_bs=16, rm_max_len=768, lora_r=16,
    rm_refresh_lr=5e-5, rm_refresh_epochs=2, n_rm_round_eval=None,  # None = all rm_test pairs
    rm_online_lr=5e-5,        # SJR (Ap): one constant-lr RM step per RL step (chosen by rm_sweep)
    # RL (RLOO via TRL)
    rl_steps=500, rl_micro_bs=16, rl_grad_accum=4, k=4,  # 16*4/4 = 16 prompts per step
    max_new_tokens=256, beta=0.05, rl_lr=2e-5, rl_warmup=10,
    monitor_every=50, refresh_every=100, n_rounds=9, refresh_prompts=500,
    refresh_k=4,              # C: responses per refresh prompt (2 -> 1 pair per prompt, 4 -> 2 pairs)
    # decoding for monitor / final evaluation
    eval_temperature=0.7, eval_top_p=0.8, gen_bs=50, judge_bs=16,
)

if SMOKE:
    C.__dict__.update(n_judge_val=16, n_monitor=8, n_final=8, n_human=2, n_rm_train=96,
                      rm_epochs=1, n_rm_round_eval=32, rl_steps=4, rl_micro_bs=8, rl_grad_accum=2,
                      max_new_tokens=48, monitor_every=2, refresh_every=2, n_rounds=1, refresh_prompts=8)

C.prompts_per_step = C.rl_micro_bs * C.rl_grad_accum // C.k
