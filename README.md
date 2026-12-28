# Does negation hurt zero-shot LLM sentiment classification?

M2DS IP Paris, course *NLP and Large Language Models* (MDC_53607_EP, Ye Zhu). Group 24: Iman, Dimitri Abitbol, Aurèle Habbard.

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
git clone git@github.com:Aureleee/x-nlp-negation-llm.git && cd x-nlp-negation-llm
pip install -r requirements.txt
python -m pytest -q tests                      # hand-made cases with known answers
python -m src.make_checks                      # files for the manual negation-filter check
python -m src.run_llm --model Qwen/Qwen2.5-1.5B-Instruct --ids-file verification/pair_ids.json
python -m src.analyze --model Qwen/Qwen2.5-1.5B-Instruct
# stability check: rerun 50 sentences and compare
python -m src.run_llm --model Qwen/Qwen2.5-1.5B-Instruct --ids-file verification/stability_ids.json --out results/raw/rerun_Qwen__Qwen2.5-1.5B-Instruct.jsonl
python -m src.stability --model Qwen/Qwen2.5-1.5B-Instruct
```

Runs on CPU (about 3 to 4 s per sentence for a 1.5B model, bfloat16), much faster on a GPU or Apple MPS. `run_llm` is resumable: sentences already in the output file are skipped. Without `--ids-file` it runs all 872 sentences.

## First results (Qwen/Qwen2.5-1.5B-Instruct, 28/12/2026, CPU, bfloat16)

| | accuracy |
|---|---|
| 199 negated sentences | 91.5% (17 errors) |
| 199 matched non-negated sentences | 95.0% (10 errors) |
| gap | 3.5 points, 95% CI [-1.5, 8.5] |
| paired permutation test | p = 0.23 (exact McNemar test on the 25 discordant pairs: p = 0.23) |

0 invalid answers out of 398. Stability: 50/50 identical answers on a second run.
The gap goes in the expected direction but is below 5 points and not significant: H1 is not supported for this model with 199 pairs.

## Verification plan (manual checks)

| Check | File to fill | Who |
|---|---|---|
| Negation filter on 60 random sentences (missed negations, false positives) | `verification/negation_filter_check.csv` | |
| Parser on 30 random raw answers | `verification/parser_check_<model>.csv` | |
| Every error on the negated side read by hand: model error / questionable gold label / ambiguous sentence. 30 labeled by two people independently, agreement reported | `verification/errors_negated_<model>.csv` | |
| Stability: 50 sentences run twice at temperature 0 | `src/stability.py` | |
| References opened and read, AI-generated code tested on hand-made cases (`tests/`) | report | |

## Repository layout

```
src/        negation filter, data, matching, inference, parser, statistics, analysis
tests/      unit tests on hand-made cases
results/    raw model answers (jsonl) and summaries (json)
figures/    plots for the report
verification/  files for the manual checks
```
