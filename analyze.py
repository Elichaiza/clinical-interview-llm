"""Rates every transcript in a folder with a language model.

Progress is saved after each participant, so a stopped run continues where it left off.
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

from scoring import build_prompt, combine_segments, parse_answer, participant_text, split_into_segments

MODEL = "Qwen/Qwen2-1.5B-Instruct"


def load_model():
    from transformers import pipeline  # slow to import, and not needed by the tests

    generator = pipeline("text-generation", model=MODEL, device_map="auto", max_new_tokens=200)
    return lambda prompt: generator(prompt, return_full_text=False)[0]["generated_text"]


def read_transcript(path):
    table = pd.read_csv(path)
    if table.shape[1] <= 1:  # some transcripts are separated by tabs
        table = pd.read_csv(path, sep="\t")
    return table


def participant_id(path):
    match = re.search(r"\d+", path.name)
    if not match:
        raise ValueError(f"No participant number in the file name: {path.name}")
    return match.group()


def analyze_folder(folder, checkpoint, ask_model):
    done = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else {}

    for path in sorted(folder.glob("*TRANSCRIPT*.csv")):
        pid = participant_id(path)
        if pid in done:
            continue
        try:
            segments = split_into_segments(participant_text(read_transcript(path)))
            if not segments:
                print(f"{pid}: no participant text, skipped")
                continue
            done[pid] = combine_segments([parse_answer(ask_model(build_prompt(s))) for s in segments])
        except Exception as error:  # one bad file should not stop a run of several days
            print(f"{pid}: failed ({error})")
            continue

        # Write to a second file first, so that stopping here cannot damage the checkpoint
        temporary = checkpoint.with_suffix(".tmp")
        temporary.write_text(json.dumps(done, indent=2), encoding="utf-8")
        temporary.replace(checkpoint)
        print(f"{pid}: done ({len(done)} in total)")

    table = pd.DataFrame.from_dict(done, orient="index").astype("Int64")
    return table.rename_axis("Participant_ID").reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcripts", type=Path, help="folder with *TRANSCRIPT*.csv files")
    parser.add_argument("--output", type=Path, default=Path("results/scores.csv"))
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    scores = analyze_folder(args.transcripts, args.output.with_name("checkpoint.json"), load_model())
    scores.to_csv(args.output, index=False)
    print(f"Saved {len(scores)} participants to {args.output}")


if __name__ == "__main__":
    main()
