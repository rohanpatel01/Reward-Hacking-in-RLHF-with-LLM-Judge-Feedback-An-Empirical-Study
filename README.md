# Reward Hacking in RLHF with LLM-Judge Feedback: An Empirical Study

**Rohan Patel, UT Austin** · Track: Reward-Based Post-Training

📄 [Report (NeurIPS-style, PDF)](docs/report.pdf) · 🖥️ [Slides (PDF)](docs/slides.pdf) · ▶️ [Video](https://youtu.be/duDqKp_hC4E)

## Summary
RLHF optimizes a learned reward model (RM), and a policy pushed hard against a fixed RM learns to exploit it
(*reward hacking*). We tested a natural fix: keep the RM on-distribution by retraining it **online** on the policy's
own outputs, labeled by an **LLM-as-a-judge** (RLAIF). We post-trained **Qwen3-1.7B** (LoRA, RLOO) under three
reward-model regimes and judged the results with a **blinded human preference study** against the starting model.

| method | reward model during RL | human: trained / tie / start preferred | sign test |
|---|---|---|---|
| **RLHF** (baseline) | RM_H (Bradley-Terry on human labels), frozen | 17 / 36 / 14 | p = 0.72 |
| **PJR** (Periodic Judge Refresh) | RM_H retrained every 100 steps on judge labels | 14 / 24 / 29 | p = 0.03 |
| **SJR** (Step-wise Judge Refresh) | RM_H updated every step on judge labels | 8 / 18 / 41 | p = 2e-6 |

**Finding:** online judge refresh made reward hacking *worse*. SJR reached about 3× the proxy reward of RLHF, yet humans
preferred the untrained starting model in 61% of comparisons (21% for RLHF). The policy learned one fixed response
template (in 100% of held-out answers) that the judge, and the RM copying it, rewarded but humans did not.

## Setup
```bash
uv venv .venv --python 3.11 && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128 && uv pip install -r requirements.txt
```
Needs two 24 GB GPUs. HH-RLHF and the Qwen3 models (0.6B, 1.7B, 8B, 14B) download from Hugging Face on first use.
Everything runs locally; there are no API calls.

## Run
```bash
RLHF_SMOKE=1 ./run_all.sh          # optional: the whole pipeline at tiny sizes (minutes), writes to smoke_tests/
./run_all.sh                       # data -> RM_H -> RLHF -> RM lr sweep -> SJR + PJR -> evaluation (one RL run is 10-14 h)
python -m rlhf.rating_app          # blinded rating app (Response 1 / Response 2 / Tie) -> runs/final/human/ratings_<name>.csv
# after rating:
python -m rlhf.evaluate human_report   # human preference counts + sign test
python -m rlhf.fig_training            # Figure 2 -> runs/analysis/rlhf_sjr_pjr_wide.png
python -m rlhf.fig_human               # Figure 3 -> runs/analysis/human_preference_paper.png
python -m rlhf.templates               # Tables 1-2 (template features vs the starting policy)
```
Every step is resumable: RL runs restart from their last checkpoint (`runs/<run>/ckpt`), and evaluation steps skip
outputs that already exist. Code names in `runs/`: `A` = RLHF, `Ap` = SJR, `C` = PJR; all paper runs use the tag
`_b0_lr1e-4` (beta = 0, policy lr 1e-4, 1000 steps). `data/` and `runs/` are generated locally and not tracked.

## Files
| file | role |
|---|---|
| `rlhf/config.py` | every setting (models, splits, RM / RL hyperparameters); `RLHF_SMOKE=1` shrinks everything |
| `rlhf/data.py` | HH-RLHF helpful-base parsing and deterministic splits (`data/*.jsonl`) |
| `rlhf/rm.py` | Bradley-Terry reward model (trains RM_H; scoring and BT steps used by the refreshes) |
| `rlhf/judge.py` | training judge (Qwen3-8B, 4-bit): P("1") vs P("2"), both orders, keep order-consistent labels |
| `rlhf/rl.py` | RLOO for one condition (`A`, `Ap`, `C`): z-normalized reward, monitoring, SJR / PJR refresh |
| `rlhf/rm_sweep.py` | offline RM learning-rate sweep on the baseline's checkpoints (chose lr 5e-5) |
| `rlhf/eval_judge.py` | Qwen3-14B pointwise evaluation judge (training trajectory and held-out prompts) |
| `rlhf/evaluate.py` | held-out generations, blinded human pairs, human results |
| `rlhf/rating_app.py` | Gradio app for the blinded human rating |
| `rlhf/fig_training.py`, `rlhf/fig_human.py`, `rlhf/templates.py` | Figures 2-3 and Tables 1-2 |
| `docs/` | report and slides (PDF) |
