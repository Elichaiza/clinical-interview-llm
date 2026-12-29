"""Compares the model's scores with the PHQ-8 questionnaire."""
import argparse
from pathlib import Path

import pandas as pd

from scoring import FEATURES

PHQ8_ITEMS = {
    "Depressed mood": "PHQ8_Depressed",
    "Fatigue": "PHQ8_Tired",
    "Guilt": "PHQ8_Failure",
    "Self-focus": "PHQ8_Concentrating",
    "Hopelessness": "PHQ8_NoInterest",
}


def compare(model, questionnaire):
    pairs = pd.DataFrame({"model": model, "questionnaire": questionnaire}).dropna().astype(float)
    # Spearman is Pearson on the ranks
    ranks = pairs.rank()
    return {
        "Participants": len(pairs),
        "Pearson": pairs["model"].corr(pairs["questionnaire"]),
        "Spearman": ranks["model"].corr(ranks["questionnaire"]),
        "MAE": (pairs["model"] - pairs["questionnaire"]).abs().mean(),
    }


def evaluate(scores, questionnaire):
    merged = scores.merge(questionnaire.drop_duplicates("Participant_ID"), on="Participant_ID")
    rows = {f"{feature} / {item}": compare(merged[feature], merged[item]) for feature, item in PHQ8_ITEMS.items()}

    overall = compare(merged[FEATURES].mean(axis=1), merged["PHQ8_Score"])
    overall["MAE"] = None  # the two are on different scales
    rows["Average of the five / PHQ8_Score"] = overall
    return pd.DataFrame.from_dict(rows, orient="index")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="the file that analyze.py wrote")
    parser.add_argument("questionnaires", type=Path, nargs="+", help="CSV files with PHQ-8 scores")
    args = parser.parse_args()

    questionnaire = pd.concat([pd.read_csv(path) for path in args.questionnaires])
    print(evaluate(pd.read_csv(args.scores), questionnaire).round(2).to_string())


if __name__ == "__main__":
    main()
