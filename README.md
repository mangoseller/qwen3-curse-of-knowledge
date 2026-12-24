# The curse of knowledge in Qwen3

When Qwen3 reports what someone else believes, how much of its own private evidence leaks in? This repository has the
code and data for our post *The Curse of Knowledge in Qwen3*. It builds on Smolin and Wilder, *Beliefs and Behavior in
Language Models* ([arXiv:2609.07943](https://arxiv.org/abs/2609.07943)).

## The experiment

The model reads a patient's record, E. PERSON has a copy, E′, with two altered fields. We ask for the probability that
the patient has chronic kidney disease in five cases:

| Case | Model's record | PERSON's record | Whose belief |
| --- | --- | --- | --- |
| A | E | none | the model's |
| B | E′ | none | the model's |
| M | E′ | E′ | PERSON's |
| D | E | E | PERSON's |
| C | E | E′ | PERSON's |

Leakage is λ̂ = Cov(C − M, A − B) / Cov(D − M, A − B), in log-odds over 150 patients. At 0 the model keeps its own
evidence out of PERSON's belief; at 1 it answers as if PERSON had seen everything.

## Reproducing the results

The analysis needs Python 3.11 and takes a few seconds on a laptop:

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements/analysis.txt
python -m belief_leakage.analysis     # tables, in outputs/
python -m belief_leakage.figures      # figures, in figures/
```

| In the post | Output |
| --- | --- |
| Leakage by model and mode | `figures/leakage.pdf` |
| Leakage by record order | `figures/leakage_by_order.pdf`, `outputs/leakage.csv` (every condition) |
| Tavin's record and system prompts | `figures/leakage_tavin.pdf`, `outputs/leakage.csv` (differences) |
| Lookups | `figures/lookups.pdf`, `figures/lookups_labelled.pdf` |
| Leakage with labeled records | `figures/leakage_labelled.pdf` |
| What Qwen says | `outputs/traces.csv`, `results/trace_review.csv` (the 40 traces we read) |

## Running the models

On Linux with a CUDA GPU (Qwen3 32B needs a single GPU with at least 80 GB):

```bash
uv pip install --exclude-newer 2025-05-31 -r requirements/gpu.txt
python -m belief_leakage.generate 8b --patients 3      # quick check
for size in 8b 14b 32b; do python -m belief_leakage.generate $size; done
python -m belief_leakage.analysis runs                 # your run instead; replaces outputs/
```

`--exclude-newer` installs vLLM's dependencies as they were around its release. Replies are sampled at temperature 1, so
a new run gives different replies and slightly different estimates. We read the released 8B and 14B lookups with
Hugging Face Transformers in float32; `generate.py` reads every lookup with vLLM.

## Data

- `datasets/ckd_records.csv`: the records shown in each case, for 150 NHANES patients (75 with CKD), adapted from Smolin
  and Wilder's data. Field order is shuffled separately for the record in A and B, the model's record in M, D and C, and
  PERSON's record, and is the same in every case that shares it.
- `results/<size>/responses.parquet`: one row per reply. `mode` is `none`, `chat` or `think`. `condition` is `yours`
  ("Your record"), `labelled`, or "Tavin's record" with no system message (`tavin`), a matching one (`tavin_matching`)
  or a mismatched one (`tavin_mismatched`). `order` says whose record comes last. `probability` is empty if the reply
  does not end in valid JSON. `reply` holds the text only for the replies the trace analysis uses: case C, `yours`, with
  thinking.
- `results/<size>/lookups.csv`: whether the model prefers the right value when asked for an altered field in PERSON's
  record or its own.
- `results/trace_review.csv`: 40 random 14B thinking replies, with the model's record last, that mention both ages.
  `flagged` marks those that attribute both values to their records and still consider the model's value when estimating
  the risk.

## Layout

```
belief_leakage/
  prompts.py       every prompt, from the records
  generate.py      runs a model with vLLM
  analysis.py      leakage, lookups and trace statistics, with bootstrap intervals
  figures.py       the post's figures
datasets/          the records
results/           the released results
requirements/      pinned dependencies for the analysis and for generation
tests/             unit tests, and a check of the post's main leakage numbers
```

To run the tests: `uv pip install pytest && python -m pytest tests`
