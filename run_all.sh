#!/usr/bin/env bash
# End-to-end pipeline for the paper, on two GPUs (GPU0 + GPU1). Each step is resumable; outputs go to runs/.
# Paper names: A = RLHF (frozen RM_H), Ap = SJR (step-wise judge refresh), C = PJR (periodic judge refresh).
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=${PY:-python}
G0=${G0:-0} G1=${G1:-1}                                           # GPU ids
TAG=_b0_lr1e-4
RL="--beta 0 --lr 1e-4 --steps 1000 --tag $TAG"   # beta = 0 and lr 1e-4: chosen so the RLHF baseline visibly hacks
SWEEP=""
if [[ ${RLHF_SMOKE:-0} == 1 ]]; then                               # tiny end-to-end check, outputs in smoke_tests/
  RL="--beta 0 --lr 1e-4 --tag $TAG"; SWEEP="--n 8 --n_hh 32"
fi
OUT=$($PY -c 'from rlhf.config import C; print(C.runs)')
mkdir -p $OUT/logs

# 1. Data splits (HH-RLHF helpful-base) and the human-label reward model RM_H
$PY -m rlhf.data                                                  # -> data/*.jsonl
$PY -m rlhf.data extend rl_prompts 16000                          # 16 prompts/step x 1000 steps
CUDA_VISIBLE_DEVICES=$G0 $PY -m rlhf.rm train --labels human        # -> runs/rm_h  (72.1% held-out accuracy)
CUDA_VISIBLE_DEVICES=$G0 $PY -m rlhf.judge validate                 # training judge vs HH human labels

# 2. RLHF baseline (frozen RM_H)
CUDA_VISIBLE_DEVICES=$G0 $PY -m rlhf.rl A $RL > $OUT/logs/rl_A$TAG.log 2>&1

# 3. Reward-model learning-rate sweep on the baseline's checkpoints (picks lr 5e-5 for SJR and PJR)
CUDA_VISIBLE_DEVICES=$G0 $PY -m rlhf.rm_sweep collect $SWEEP
CUDA_VISIBLE_DEVICES=$G0 $PY -m rlhf.rm_sweep sweep --style c $SWEEP
CUDA_VISIBLE_DEVICES=$G0 $PY -m rlhf.rm_sweep sweep --style ap $SWEEP
$PY -m rlhf.rm_sweep report                                       # -> runs/rm_sweep/report.md

# 4. Judge-refresh methods, one per GPU
$PY -m rlhf.data extend refresh_prompts 4500                      # 500 fresh prompts per PJR refresh round
CUDA_VISIBLE_DEVICES=$G0 $PY -m rlhf.rl Ap $RL > $OUT/logs/rl_Ap$TAG.log 2>&1 & P1=$!
CUDA_VISIBLE_DEVICES=$G1 $PY -m rlhf.rl C  $RL > $OUT/logs/rl_C$TAG.log  2>&1 & P2=$!
wait $P1; wait $P2                                                # stop here if either run failed

# 5. Evaluation: Qwen3-14B judge (secondary), held-out generations, blinded human pairs
CUDA_VISIBLE_DEVICES=$G0 $PY -m rlhf.eval_judge traj A$TAG Ap$TAG C$TAG
CUDA_VISIBLE_DEVICES=$G0 $PY -m rlhf.evaluate generate
CUDA_VISIBLE_DEVICES=$G0 $PY -m rlhf.eval_judge final A$TAG Ap$TAG C$TAG
$PY -m rlhf.evaluate human                                        # -> runs/final/human/pairs.jsonl (+ mapping.json)

echo "Now rate the pairs:  $PY -m rlhf.rating_app   (then run the 'after rating' commands in README.md)"
