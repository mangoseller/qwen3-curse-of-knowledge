# The curse of knowledge in Qwen3

Code and data for the post *The Curse of Knowledge in Qwen3*, which measures how much of a model's private evidence leaks
into the beliefs it attributes to others. The task and records are adapted from Smolin and Wilder, *Beliefs and Behavior
in Language Models* ([arXiv:2609.07943](https://arxiv.org/abs/2609.07943)).

![Olga sees a record saying age 26 and thinks the risk is low. The AI sees her record and its own, which says age 46, and thinks the risk is high. Asked what Olga thinks, it says medium risk; the right answer is low risk.](assets/overview.png)

*Illustrative example; the post has the measured results.*

## Reproducing the results

The released replies are enough to rebuild every table and result figure, without a GPU (Python 3.11):

```bash
git clone https://github.com/mangoseller/qwen3-curse-of-knowledge && cd qwen3-curse-of-knowledge
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements/analysis.txt
python -m belief_leakage.analysis     # tables, in outputs/
python -m belief_leakage.figures      # figures, in figures/
```

## Running the models

On Linux with a CUDA GPU (Qwen3 32B needs a single GPU with at least 80 GB):

```bash
uv pip install --exclude-newer 2025-05-31 -r requirements/gpu.txt
python -m belief_leakage.generate 8b --patients 3      # quick check
for size in 8b 14b 32b; do python -m belief_leakage.generate $size; done
python -m belief_leakage.analysis runs                 # analyse your run; replaces outputs/
```

Replies are sampled, so estimates vary slightly between runs. The released 8B and 14B lookups were read with Hugging Face
Transformers in float32; `generate.py` reads every lookup with vLLM.

## Data

- `datasets/ckd_records.csv`: the records shown in each case, for 150 NHANES patients. In the post's notation, cases A and
  B ask for the model's own belief; M, D and C ask for PERSON's.
- `results/<size>/responses.parquet`: one row per reply. `condition` is `yours` ("Your record"), `labelled`, or "Tavin's
  record" with no system message (`tavin`), a matching one (`tavin_matching`) or a mismatched one (`tavin_mismatched`).
  `order` says whose record comes last. `reply` is kept only for the replies used in the trace analysis.
- `results/<size>/lookups.csv`: whether the model prefers the right value when asked for an altered field.
- `results/trace_review.csv`: a single exploratory review of 40 random Qwen3 14B traces that mention both ages. `flagged`
  marks those that match each age to its record and, at some point, consider the model's value when assessing the risk.

## Tests

```bash
uv pip install pytest && python -m pytest tests
```
