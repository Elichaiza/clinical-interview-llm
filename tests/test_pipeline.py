"""All the text and scores here are invented."""
import json

import pandas as pd
import pytest

from analyze import analyze_folder
from evaluate import PHQ8_ITEMS, compare, evaluate
from scoring import build_prompt, combine_segments, parse_answer, participant_text, split_into_segments

ANSWER = "Depressed mood: 2\nFatigue: 1\nGuilt: NA\nSelf-focus: 3\nHopelessness: 0"


def write_transcript(folder, pid, said="i like to walk", separator=","):
    table = pd.DataFrame({"speaker": ["Ellie", "Participant"], "value": ["how are you", said]})
    table.to_csv(folder / f"{pid}_TRANSCRIPT.csv", index=False, sep=separator)


def test_only_the_participant_is_kept():
    table = pd.DataFrame({"speaker": ["Ellie", "Participant", "Participant"], "value": ["hello", "hi", None]})
    assert participant_text(table) == "hi"


def test_segments_keep_every_word_in_order():
    text = " ".join(str(i) for i in range(1201))
    segments = split_into_segments(text)
    assert [len(s.split()) for s in segments] == [500, 500, 201]
    assert " ".join(segments) == text


def test_prompt_contains_the_segment():
    prompt = build_prompt("a {curly} segment")
    assert "Interview segment: a {curly} segment" in prompt
    assert "{text}" not in prompt


def test_answers_are_parsed():
    assert parse_answer(ANSWER) == {
        "Depressed mood": 2, "Fatigue": 1, "Guilt": None, "Self-focus": 3, "Hopelessness": 0}
    assert parse_answer("Fatigue: 7") == {"Fatigue": None}
    assert parse_answer("I cannot answer") == {}


def test_segments_are_averaged_without_missing_scores():
    combined = combine_segments([{"Fatigue": 3, "Guilt": None}, {"Fatigue": 2}, {"Guilt": None}])
    assert combined["Fatigue"] == 2
    assert combined["Guilt"] is None


def test_a_stopped_run_continues(tmp_path):
    write_transcript(tmp_path, 1)
    write_transcript(tmp_path, 2, separator="\t")
    checkpoint = tmp_path / "checkpoint.json"
    calls = []

    def stops_on_the_second_call(prompt):
        calls.append(prompt)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return ANSWER

    with pytest.raises(KeyboardInterrupt):
        analyze_folder(tmp_path, checkpoint, stops_on_the_second_call)
    assert list(json.loads(checkpoint.read_text())) == ["1"]

    scores = analyze_folder(tmp_path, checkpoint, stops_on_the_second_call)
    assert len(calls) == 3  # the first participant was not sent again
    assert list(scores["Participant_ID"]) == ["1", "2"]


def test_perfect_agreement_has_no_error():
    result = compare(pd.Series([0, 1, 2, 3]), pd.Series([0, 1, 2, 3]))
    assert result["MAE"] == 0
    assert result["Pearson"] == pytest.approx(1)
    assert result["Spearman"] == pytest.approx(1)


def test_a_constant_gap_shows_in_the_error_but_not_in_the_correlation():
    result = compare(pd.Series([1, 2, 3]), pd.Series([0, 1, 2]))
    assert result["MAE"] == 1
    assert result["Pearson"] == pytest.approx(1)


def test_evaluation_joins_by_participant():
    scores = pd.DataFrame({"Participant_ID": [1, 2, 3], **{f: [0, 1, 3] for f in PHQ8_ITEMS}})
    phq = pd.DataFrame({"Participant_ID": [3, 2, 1], "PHQ8_Score": [15, 5, 0], **{i: [3, 1, 0] for i in PHQ8_ITEMS.values()}})
    table = evaluate(scores, phq)
    assert len(table) == 6
    assert (table["Pearson"] > 0.99).all()
