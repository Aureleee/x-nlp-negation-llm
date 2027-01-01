# Does negation hurt small LLMs used zero-shot?

M2DS IP Paris, course *NLP and Large Language Models* (MDC_53607_EP, Ye Zhu). Group 24: Iman Bensalami, Dimitri Abitbol, Aurèle Habbard.

Negation can matter in two ways. A negation word can simply be present in a sentence, or its scope can change what follows from the sentence. We test both with two complementary experiments.

| | Experiment 1 | Experiment 2 |
|---|---|---|
| Task | sentiment of a movie review sentence (positive / negative) | inference: if sentence 1 is true, is sentence 2 definitely true? (yes / no) |
| Data | SST-2 validation, natural sentences | ScoNe-NLI (She et al., ACL 2023), minimal pairs that differ only by a negation |
| Design | 199 negated sentences matched with 199 non-negated ones (same label, closest length) | same items in 3 versions: A no negation, B negation that keeps the answer, C negation that changes the answer |
| Models | Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct (CPU) | Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct (T4 GPU), RoBERTa-large-MNLI as reference |
| Folder | [`exp1_sst2/`](exp1_sst2) | [`exp2_scone/`](exp2_scone) |

## Results

| | Model | without negation | with negation | gap | p |
|---|---|---|---|---|---|
| Exp. 1 | Qwen2.5-1.5B-Instruct | 95.0% | 91.5% | 3.5 pts | 0.23 |
| | SmolLM2-1.7B-Instruct | 83.9% | 81.4% | 2.5 pts | 0.51 |
| Exp. 2 | Qwen2.5-1.5B-Instruct | 81.3% (A) | 39.8% (C) | 41.5 pts | < 0.0001 |
| | Qwen2.5-7B-Instruct | 94.6% (A) | 50.4% (C) | 44.2 pts | < 0.0001 |
| | RoBERTa-large-MNLI | 94.6% (A) | 5.6% (C) | 89.0 pts | reference |

![Results of both experiments](report/fig_results.png)

A negation word barely hurts the models on natural sentiment sentences (small gap, not significant). A negation that reverses an inference makes them fail massively, at or below chance. The version B of Exp. 2 (negation present but without effect on the answer) costs only 9 to 13 points: the difficulty comes mainly from the scope of the negation.

## Repository

* `report/`: report (`report.pdf`, LaTeX source) and the script of the combined figure (`make_figure.py`, run from the repo root).
* `slides/`: slides of the oral (PDF export of the Canva deck).
* `exp1_sst2/`: code, tests, raw answers, results and manual checks of Experiment 1. See its README to rerun.
* `exp2_scone/`: Colab notebook, data, raw answers, results and verification sheets of Experiment 2. See its README to rerun.

The code was written with the help of Claude (Anthropic). See the AI-use statement at the end of the report.
