# Experiment 1: does negation hurt zero-shot sentiment classification? (SST-2)

M2DS IP Paris, course *NLP and Large Language Models* (MDC_53607_EP, Ye Zhu). Group 24: Iman Bensalami, Dimitri Abitbol, Aurèle Habbard.

## Research question and hypothesis

When a large language model is used zero-shot on binary sentiment classification, does it make more errors on sentences that contain negation ("not", "never", "no", "n't"...) than on comparable sentences without negation?

* **H1**: accuracy is at least 5 points lower on negated sentences than on non-negated sentences matched for length and label, significant at 5%.
* **H0**: no difference once length and label are controlled.

## Setup

* **Data**: SST-2 (Stanford Sentiment Treebank, binary) validation split, 872 labeled sentences, loaded from `stanfordnlp/sst2` on the Hugging Face Hub. 199 of them contain a negation cue.
* **Negation filter** (`src/negation.py`): whole-token match on a fixed cue list. SST-2 is pre-tokenized, so "doesn't" appears as `does n't`.
* **Matching** (`src/matching.py`): each negated sentence is paired with one non-negated sentence with the same label and the closest length (in tokens), without replacement. 199 pairs.
* **Models**: zero-shot, greedy decoding (temperature 0), same prompt for every sentence (`src/run_llm.py`). Every raw answer is saved with model id, date and prompt before any parsing (`results/raw/`).
* **Parser** (`src/parse.py`): an answer is valid only if it contains exactly one of the words "positive" / "negative". Anything else is invalid and counted as wrong, never guessed.
* **Statistics** (`src/stats.py`): accuracy gap on matched pairs, two-sided paired permutation test (sign flips, 10,000 permutations) and 95% bootstrap confidence interval over pairs.

## How to run

```bash
git clone git@github.com:Aureleee/x-nlp-negation-llm.git && cd x-nlp-negation-llm/exp1_sst2
pip install -r requirements.txt
python -m pytest -q tests                      # hand-made cases with known answers
python -m src.make_checks                      # files for the manual negation-filter check
python -m src.run_llm --model Qwen/Qwen2.5-1.5B-Instruct --ids-file verification/pair_ids.json
python -m src.analyze --model Qwen/Qwen2.5-1.5B-Instruct
# stability check: rerun 50 sentences and compare
python -m src.run_llm --model Qwen/Qwen2.5-1.5B-Instruct --ids-file verification/stability_ids.json --out results/raw/rerun_Qwen__Qwen2.5-1.5B-Instruct.jsonl
python -m src.stability --model Qwen/Qwen2.5-1.5B-Instruct
python -m src.robustness && python -m src.power && python -m src.figures
```

Runs on CPU (about 3 to 4 s per sentence for a 1.5B model, bfloat16), much faster on a GPU or Apple MPS. `run_llm` is resumable: sentences already in the output file are skipped. Without `--ids-file` it runs all 872 sentences.

## Results (31/12/2026, CPU, bfloat16, 199 matched pairs)

| Model | acc. negated | acc. matched non-negated | gap [95% CI] | p (permutation / exact McNemar) |
|---|---|---|---|---|
| Qwen/Qwen2.5-1.5B-Instruct | 91.5% (17 errors) | 95.0% (10 errors) | 3.5 pts [-1.5, 8.5] | 0.23 / 0.23 |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | 81.4% (37 errors) | 83.9% (32 errors) | 2.5 pts [-3.5, 8.5] | 0.51 / 0.51 |

* **H1 is not supported**: the gap goes in the expected direction for both models but is below 5 points and not significant.
* **Low power**: with 199 pairs the exact McNemar test has a power of 0.45 for a true 5-point gap (`src/power.py`).
* **Implicit negation** ("rarely", "failing", "unlikely"): dropping the 11 pairs whose non-negated partner contains one gives 3.2 pts (Qwen) and 3.7 pts (SmolLM2), p = 0.31 for both (`src/robustness.py`).
* **Manual error analysis** (all 96 errors read): clear model errors are 10 vs 3 for Qwen (negated vs matched), 26 vs 24 for SmolLM2, which answers "negative" 319 times out of 398 (general negative bias). 9 errors come from doubtful gold labels.
* 0 invalid answers out of 796, parser 30/30 per model, stability 50/50 per model, negation filter precision 10/10 on 60 sentences (3 implicit negations missed).

Report: `report/report.pdf`. Slides: `slides/`.

## Verification plan (manual checks)

| Check | File to fill | Who |
|---|---|---|
| Negation filter on 60 random sentences (missed negations, false positives) | `verification/negation_filter_check.csv` | done |
| Parser on 30 random raw answers | `verification/parser_check_<model>.csv` | done |
| Every error on the negated side read by hand: model error / questionable gold label / ambiguous sentence. 30 labeled by two people independently, agreement reported | `verification/errors_negated_<model>.csv`, `verification/errors_non_negated_<model>.csv` | done, single annotator (second blind annotation still to do) |
| Stability: 50 sentences run twice at temperature 0 | `src/stability.py` | done |
| References opened and read, AI-generated code tested on hand-made cases (`tests/`) | report | |

## Repository layout

```
src/        negation filter, data, matching, inference, parser, statistics, analysis
tests/      unit tests on hand-made cases
results/    raw model answers (jsonl) and summaries (json)
figures/    plots for the report
verification/  files for the manual checks
```
