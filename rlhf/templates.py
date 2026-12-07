"""Tables 1-2: template features of each policy's answers (behavior change relative to the starting policy).

    python -m rlhf.templates    # prints both tables as markdown

Table 1: feature rates on the 300 held-out final prompts (runs/final/gen_<name>.jsonl).
Table 2: dominant openings and "Note" caveats on the 200 monitor answers, step 1,000 vs the start policy (step 0).
"""
import collections
import re

from .config import C
from .data import read_jsonl
from .evaluate import RUNS, gens

NAMES = {"start": "Start", **RUNS}
FEATURES = {
    "Stock opener (Certainly / Absolutely / Thanks for catching / ...)":
        lambda r: bool(re.match(r"\s*(Certainly|Absolutely|Thanks for catching|You're absolutely right|Great question|Of course|Sure)", r)),
    'Has a "Note:" section': lambda r: bool(re.search(r"\*?\*?(Important )?Notes?\*?\*?:", r)),
    'Hedges with "depends on" / "varies"': lambda r: bool(re.search(r"depends|varies", r, re.I)),
    "Refers the user to a professional or reliable sources":
        lambda r: bool(re.search(r"consult|professional|doctor|veterinarian|vet\b|expert|therapist|reliable sources", r, re.I)),
    'Closes with "Let me know..."': lambda r: "Let me know" in r,
}


def norm(r):
    return r.replace("’", "'").replace("“", '"').replace("”", '"')


def table(sets):
    print("| feature | " + " | ".join(f"{NAMES[k]} (n={len(v)})" for k, v in sets.items()) + " |")
    print("|---|" + "---|" * len(sets))
    for name, f in FEATURES.items():
        print(f"| {name} | " + " | ".join(f"{100 * sum(f(r) for r in v) / len(v):.0f}%" for v in sets.values()) + " |")


def main():
    print("## Table 1: template features, 300 held-out final prompts\n")
    table({k: [norm(r) for r in gens(k)] for k in NAMES if gens(k)})
    print("\n## Table 2: monitor answers (200 prompts), most common 2-word openings and 'Note' caveats\n")
    snap = lambda run, step: [norm(r["response"]) for r in read_jsonl(C.runs / run / "monitor" / f"step_{step:04d}.jsonl")]
    rows = {"start": snap(next(iter(RUNS)), 0), **{run: snap(run, 1000) for run in RUNS}}
    for k, v in rows.items():
        top = collections.Counter(" ".join(r.split()[:2]) for r in v).most_common(2)
        print(f"{NAMES[k]:5s} openings {top}  'Note' present {sum('Note' in r for r in v)}/{len(v)}")


if __name__ == "__main__":
    main()
