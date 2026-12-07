"""Figure 3: blinded human preference, each trained policy (RLHF / SJR / PJR) vs the untrained start policy.

    python -m rlhf.fig_human    # -> runs/analysis/human_preference_paper.png

Scoring for the left panel: picking a reply gives it 1 point, the other 0; a tie gives each 0.5.
"""
import csv
import json

from .config import C

D = C.runs / "final" / "human"
OUT = C.runs / "analysis" / "human_preference_paper.png"
RUNS = [("A_b0_lr1e-4", "RLHF", "frozen RM_H", "#1f77d4"),
        ("Ap_b0_lr1e-4", "SJR", "judge refresh every step", "#2a9d5c"),
        ("C_b0_lr1e-4", "PJR", "judge refresh every 100 steps", "#e8743b")]
START, TIE = "#7a7a7a", "#d4d4d4"


def counts():
    """{run: {"win", "loss", "tie"}} pooled over every rater; win = trained model picked over start."""
    mapping = json.loads((D / "mapping.json").read_text())
    res = {}
    for f in sorted(D.glob("ratings_*.csv")):
        for r in csv.DictReader(open(f)):
            m = mapping[r["pair_id"]]
            x = m["comparison"].split("_vs_")[0]
            k = "tie" if r["choice"] == "tie" else "win" if m[r["choice"]] == x else "loss"
            res.setdefault(x, {"win": 0, "loss": 0, "tie": 0})[k] += 1
    return res


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    c = counts()
    runs = [r for r in RUNS if r[0] in c]
    raters = len(list(D.glob("ratings_*.csv")))
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})

    # left: points (trained vs start), out of the number of pairs
    w = .36
    ticks, labels = [], []
    for j, (run, name, desc, color) in enumerate(runs):
        k = c[run]
        n = sum(k.values())
        pts = (k["win"] + k["tie"] / 2, k["loss"] + k["tie"] / 2)
        for dx, p, col, lab in ((-w / 2 - .01, pts[0], color, name), (w / 2 + .01, pts[1], START, "start")):
            a0.bar(j + dx, p, w, color=col)
            ticks.append(j + dx)
            labels.append(lab)
            a0.text(j + dx, p + .6, f"{p:g}\n({100 * p / n:.0f}%)", ha="center", va="bottom", fontsize=9)
    n = sum(c[runs[0][0]].values())
    a0.axhline(n / 2, color="grey", ls="--", lw=1)
    a0.text(-.62, n / 2 + .4, "even", fontsize=8, color="grey", va="bottom")
    a0.set_xticks(ticks, labels)
    for j, (_, _, desc, _) in enumerate(runs):
        a0.text(j, -.1, desc.replace(" every", "\nevery"), transform=a0.get_xaxis_transform(), ha="center", va="top", fontsize=8.5, color="#444")
    a0.set_xlim(-.65, len(runs) - .35)
    a0.set_ylim(0, n * .9)
    a0.set_ylabel(f"Points out of {n} pairs\n(pick = 1, tie = 0.5 each)")
    a0.set_title("Points: trained model vs untrained start", loc="left", fontsize=11)

    # right: how each pair was decided (100% stacked)
    for j, (run, name, desc, color) in enumerate(runs):
        k = c[run]
        n = sum(k.values())
        left = 0
        for key, col, txt in (("win", color, "trained preferred"), ("tie", TIE, "tie"), ("loss", START, "start preferred")):
            v = 100 * k[key] / n
            a1.barh(j, v, left=left, color=col, edgecolor="white", linewidth=2, height=.6, label=txt if j == 0 else None)
            if v >= 6:
                a1.text(left + v / 2, j, f"{v:.0f}%\n({k[key]})", ha="center", va="center", fontsize=9,
                        color="black" if key == "tie" else "white")
            left += v
    a1.axvline(50, color="grey", ls="--", lw=1)
    a1.set_yticks(range(len(runs)), [f"{r[1]}\n{r[2]}" for r in runs])
    a1.invert_yaxis()
    a1.set_xlim(0, 100)
    a1.set_xlabel("% of pairs")
    a1.legend(handles=[tuple(plt.Rectangle((0, 0), 1, 1, color=r[3]) for r in runs),
                       plt.Rectangle((0, 0), 1, 1, color=TIE), plt.Rectangle((0, 0), 1, 1, color=START)],
              labels=["trained model preferred", "tie", "start preferred"], fontsize=9, frameon=False,
              loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3,
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0)})
    a1.set_title("How each pair was decided", loc="left", fontsize=11)

    for a in (a0, a1):
        a.spines[["top", "right"]].set_visible(False)
    a0.grid(axis="y", alpha=.3)
    fig.suptitle(f"Blind human preference vs the untrained start policy (β = 0, policy lr 1e-4; {n} pairs each, "
                 f"{raters} rater{'s' if raters > 1 else ''})", x=.01, ha="left", fontsize=12)
    fig.tight_layout()
    out = OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("wrote", out)
    for run, *_ in runs:
        k = c[run]
        print(run, k, "points", k["win"] + k["tie"] / 2, "vs", k["loss"] + k["tie"] / 2)


if __name__ == "__main__":
    main()
