"""Turns interview text into prompts, and the model's answers into scores."""
import math
import re
from pathlib import Path

FEATURES = ["Depressed mood", "Fatigue", "Guilt", "Self-focus", "Hopelessness"]
MAX_SCORE = 3
SEGMENT_WORDS = 500

PROMPT = Path(__file__).with_name("prompt.txt").read_text(encoding="utf-8")
ANSWER_LINE = re.compile(rf"({'|'.join(FEATURES)}):\s*(\d+|NA)")


def participant_text(transcript):
    """Joins what the participant said, without the interviewer."""
    said = transcript.loc[transcript["speaker"] == "Participant", "value"]
    return " ".join(said.dropna().astype(str))


def split_into_segments(text, max_words=SEGMENT_WORDS):
    words = text.split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def build_prompt(segment):
    return PROMPT.replace("{text}", segment)


def parse_answer(answer):
    """Reads 'Fatigue: 2' lines. NA, and numbers outside the scale, become None."""
    scores = {}
    for feature, value in ANSWER_LINE.findall(answer):
        in_scale = value != "NA" and int(value) <= MAX_SCORE
        scores[feature] = int(value) if in_scale else None
    return scores


def combine_segments(segment_scores):
    """Averages each feature over the segments that have a score, rounded down."""
    combined = {}
    for feature in FEATURES:
        values = [s[feature] for s in segment_scores if s.get(feature) is not None]
        combined[feature] = math.floor(sum(values) / len(values)) if values else None
    return combined
