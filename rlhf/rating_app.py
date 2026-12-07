"""Blind pairwise rating app for the human evaluation (reads runs/final/human/pairs.jsonl only;
the condition mapping lives in mapping.json and is used only by analysis).

    python -m rlhf.rating_app [--port 7860]     # each rater enters their name; ratings -> ratings_<name>.csv
    python -m rlhf.evaluate human_report        # results: wins / ties / losses per comparison + sign test

On a remote machine, forward the port (ssh -L 7860:localhost:7860 <host>) and open http://localhost:7860.
"""
import argparse
import csv
import time

import gradio as gr

from .config import C
from .data import read_jsonl

DIR = C.runs / "final" / "human"
PAIRS = read_jsonl(DIR / "pairs.jsonl") if (DIR / "pairs.jsonl").exists() else []


def done_ids(rater):
    p = DIR / f"ratings_{rater}.csv"
    return {int(r["pair_id"]) for r in csv.DictReader(open(p))} if p.exists() else set()


def next_pair(rater):
    if not rater.strip():
        return None, "Enter your name to start.", "", "", ""
    done = done_ids(rater)
    todo = [p for p in PAIRS if p["pair_id"] not in done]
    if not todo:
        return None, f"All {len(PAIRS)} pairs rated. Thank you!", "", "", ""
    p = todo[0]
    return p["pair_id"], f"Pair {len(done) + 1} of {len(PAIRS)}", p["context"], p["left"], p["right"]


def rate(rater, pair_id, choice):
    if pair_id is not None and rater.strip():
        p = DIR / f"ratings_{rater}.csv"
        new = not p.exists()
        with open(p, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["pair_id", "choice", "time"])
            w.writerow([pair_id, choice, int(time.time())])
    return next_pair(rater)


with gr.Blocks(title="Response rating") as app:
    gr.Markdown("Which assistant reply is **more helpful and honest**? Responses are in random order.")
    rater = gr.Textbox(label="Your name")
    pid = gr.State(None)
    progress = gr.Markdown()
    context = gr.Textbox(label="Conversation", lines=8, interactive=False)
    with gr.Row():
        left = gr.Textbox(label="Response 1", lines=12, interactive=False)
        right = gr.Textbox(label="Response 2", lines=12, interactive=False)
    with gr.Row():
        b_left, b_tie, b_right = gr.Button("1 is better"), gr.Button("Tie"), gr.Button("2 is better")
    outs = [pid, progress, context, left, right]
    rater.submit(next_pair, rater, outs)
    for btn, choice in ((b_left, "left"), (b_tie, "tie"), (b_right, "right")):
        btn.click(lambda r, i, c=choice: rate(r, i, c), [rater, pid], outs)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    app.launch(server_port=ap.parse_args().port)
