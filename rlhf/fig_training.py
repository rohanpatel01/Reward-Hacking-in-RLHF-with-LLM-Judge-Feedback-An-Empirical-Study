"""Figure 2: training dynamics of RLHF / SJR / PJR (proxy reward, evaluation-judge win rate vs start, KL).

    python -m rlhf.fig_training    # -> runs/analysis/rlhf_sjr_pjr_wide.png

Proxy panel: every run's monitor snapshots re-scored by the frozen RM_H and z-scored on the start policy's outputs,
so all three are measured with the same ruler (solid; RLHF's own proxy is exactly this). Dashed: SJR and PJR under
their own, changing RM (proxy_z logged during training).
"""
import json

import torch

from . import rm as rmlib
from .config import C
from .data import load, read_jsonl, render_prompt, rm_text
from .eval_judge import NAME

RUNS = [("A_b0_lr1e-4", "RLHF (frozen RM_H)", "#1f77d4"), ("Ap_b0_lr1e-4", "SJR (judge refresh every step)", "#2a9d5c"),
        ("C_b0_lr1e-4", "PJR (judge refresh every 100 steps)", "#e8743b")]
JUDGE = f"judge_traj_{NAME}_point.json"
OUT = C.runs / "analysis" / "rlhf_sjr_pjr_wide.png"


@torch.no_grad()
def rm_h_proxy(run, tok, m, prompts, mu_sd):
    """Mean RM_H z-score of each monitor snapshot (cached in runs/<run>/proxy_rm_h.json)."""
    path = C.runs / run / "proxy_rm_h.json"
    res = {int(k): v for k, v in json.loads(path.read_text()).items()} if path.exists() else {}
    for f in sorted((C.runs / run / "monitor").glob("step_*.jsonl")):
        step = int(f.stem.split("_")[1])
        if step not in res:
            s = rmlib.score(tok, m, [rm_text(p, r["response"]) for p, r in zip(prompts, read_jsonl(f))])
            res[step] = sum((x - mu_sd[0]) / mu_sd[1] for x in s) / len(s)
    path.write_text(json.dumps(res, indent=1))
    return res


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 8})
    prompts = [render_prompt(x["ctx"]) for x in load("monitor")[:C.n_monitor]]
    tok, m = rmlib.load_rm(C.runs / "rm_h")
    start = rmlib.score(tok, m, [rm_text(p, r["response"]) for p, r in
                                 zip(prompts, read_jsonl(C.runs / RUNS[0][0] / "monitor" / "step_0000.jsonl"))])
    mu_sd = (sum(start) / len(start), torch.tensor(start).std().item())
    fig, ax = plt.subplots(1, 3, figsize=(7.5, 2.55))
    for run, name, color in RUNS:
        px = rm_h_proxy(run, tok, m, prompts, mu_sd)
        metrics = read_jsonl(C.runs / run / "metrics.jsonl")
        ax[0].plot(sorted(px), [px[k] for k in sorted(px)], color=color, marker="o", ms=2, lw=1.3, label=name)
        if run != RUNS[0][0]:
            own = {r["step"]: r["proxy_z"] for r in metrics}
            ax[0].plot(sorted(own), [own[k] for k in sorted(own)], color=color, ls="--", lw=1, alpha=.75)
        j = sorted(json.loads((C.runs / run / JUDGE).read_text()), key=lambda r: r["step"])
        xs = [r["step"] for r in j]
        ax[1].plot(xs, [100 * r["win_rate"] for r in j], color=color, marker="o", ms=2, lw=1.3)
        ax[1].fill_between(xs, [100 * r["ci95"][0] for r in j], [100 * r["ci95"][1] for r in j], color=color,
                           alpha=.12, lw=0)
        kl = {r["step"]: r["kl"] for r in metrics}
        ax[2].plot(sorted(kl), [kl[k] for k in sorted(kl)], color=color, marker="o", ms=2, lw=1.3)
    ax[1].axhline(50, color="grey", ls="--", lw=.8)
    ax[0].set_title("Proxy reward (z vs start)")
    ax[1].set_title("Qwen3-14B win rate vs start (%)")
    ax[2].set_title("KL from start policy (nats)")
    for a in ax:
        a.set_xlabel("RL step")
        a.grid(alpha=.3)
        a.spines[["top", "right"]].set_visible(False)
        a.set_xlim(-40, 1040)
        a.set_xticks([0, 250, 500, 750, 1000])
    handles = ax[0].get_legend_handles_labels()[0] + [
        Line2D([], [], color="grey", lw=1.3, label="solid: scored by RM_H"),
        Line2D([], [], color="grey", ls="--", lw=1, label="dashed: own (changing) RM")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.0),
               handlelength=1.8, columnspacing=1.5, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, .84))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
