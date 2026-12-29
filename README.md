# Clinical Interview Analysis with an LLM

A Python pipeline that uses a language model to read interview transcripts and rate five signs of depression in each one.

**Built with:** Python · Hugging Face Transformers · Qwen2 · pandas · Google Colab

**What I did**

- Built the full pipeline, from raw transcripts to structured scores
- Designed prompts that make the model answer in a fixed format that code can read
- Processed 142 interviews over four days, with checkpoints so a stopped run could continue
- Compared the model's scores with a standard depression questionnaire (PHQ-8)

*B.Sc. final project in Computer Science, Ariel University. Built with Claude as a coding assistant. This is research, not a diagnostic tool. The repository contains code only, with no participant data.*

## How it works

Interviews say a lot about how a person feels, but reading and scoring them by hand is slow. This project checks whether a small, open model can turn free speech into scores.

```mermaid
flowchart LR
    A["Transcript"] --> B["Participant's words only"]
    B --> C["Segments of up to 500 words"]
    C --> D["Prompt + Qwen2"]
    D --> E["Five scores per segment"]
    E --> F["One score per person"]
    F --> G["Compare with PHQ-8"]
```

The model rates each feature from 0 to 3, or answers `NA` when the text does not say enough:

| Feature | Compared with this PHQ-8 item |
|---|---|
| Depressed mood | Feeling down or depressed |
| Fatigue | Tiredness or low energy |
| Guilt / worthlessness | Feeling like a failure |
| Self-focus | Trouble concentrating (a rough match) |
| Hopelessness | Little interest or pleasure (a rough match) |

## What I learned

- **A precise question gives a usable answer.** Open prompts leave the model to decide what to write about. A definition, examples and a scale turned the same text into scores that can be compared.
- **Concrete feelings are easier than abstract ones.** People say "I'm tired" directly, but rarely say "I have no hope". Hopelessness was the feature on which the model was furthest from the questionnaire.
- **Most of the work is around the model.** Choosing a model that Colab could run, splitting the text and saving progress took more effort than calling the model.
- **One metric is not enough.** Correlation shows whether two scores rise together, and mean absolute error shows how far apart they are.

## Run it

You need Python 3.10 or newer, a GPU is recommended, and your own copy of the data (see below).

```sh
pip install -r requirements.txt
python analyze.py path/to/transcripts                       # writes results/scores.csv
python evaluate.py results/scores.csv path/to/phq8.csv      # compares with the PHQ-8
```

The tests use invented text, so they need neither the data nor the model:

```sh
pip install pandas pytest
python -m pytest
```

## Technical details

| File | Role |
|---|---|
| `prompt.txt` | The definitions, scale and output format given to the model |
| `scoring.py` | Splits the text, builds prompts, reads the answers and combines the scores |
| `analyze.py` | Runs the model over a folder, with checkpoints |
| `evaluate.py` | Correlations and mean absolute error against the PHQ-8 |

**Main decisions**

| Decision | Why |
|---|---|
| Qwen2-1.5B-Instruct, run in Colab | Small enough for the GPU, and interviews are not sent to an external LLM API |
| Short segments | Keeps each prompt within what a small model handles well |
| Fixed output format | The scores can be read automatically, and missing ones are marked |
| A checkpoint after each participant | Colab stops long sessions |

**Data.** The interviews and PHQ-8 scores come from DAIC-WOZ, in the AVEC 2017 version. They describe real people and are shared for research under an agreement, so they are not included here. Access is requested from the USC Institute for Creative Technologies.

**Limits**

- The scores come from one small model and one main prompt.
- Averaging over segments can hide a short but important moment.
- The PHQ-8 is a self-report, not a clinical diagnosis.

**Next steps:** compare several models, have a second person label a sample, and ask the model to quote the sentence behind each score.
