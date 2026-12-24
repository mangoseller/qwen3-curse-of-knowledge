"""Run one Qwen3 model on every prompt (needs a CUDA GPU).

    python -m belief_leakage.generate 8b

Writes ``runs/<size>/responses.parquet`` (one row per reply or readout) and ``runs/<size>/lookups.csv``.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from vllm import LLM, SamplingParams

from belief_leakage.analysis import log_odds
from belief_leakage.prompts import ORDERS, belief_messages, cells, load_records, lookups, parse_probability

MODELS = {  # size -> (weights, revision)
    "8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "14b": ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"),
    "32b": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
}
SAMPLES = {"chat": 5, "think": 3}
MAX_TOKENS = {"chat": 4096, "think": 12288}
SEED = 20261111
PREFIX = '{"probability": 0.'


def encode(tokenizer, messages: list[dict], thinking: bool = False, prefix: str = "") -> list[int]:
    chat = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=thinking)
    return tokenizer(chat + prefix, add_special_tokens=False)["input_ids"]


def sample_replies(llm: LLM, prompts: list[list[int]], mode: str) -> list[list[dict]]:
    """``SAMPLES[mode]`` replies per prompt. A reply cut off at the token limit gives no probability."""
    params = SamplingParams(n=SAMPLES[mode], temperature=1.0, max_tokens=MAX_TOKENS[mode])
    return [[dict(sample=reply.index, reply=reply.text,
                  probability=parse_probability(reply.text) if reply.finish_reason == "stop" else math.nan)
             for reply in out.outputs]
            for out in llm.generate([{"prompt_token_ids": ids} for ids in prompts], params)]


def next_token_probs(llm: LLM, prompts: list[list[int]], tokens: list[list[int]]) -> list[np.ndarray]:
    """For each prompt, the probability of each of its ``tokens`` coming next (0 outside the 100 likeliest)."""
    outs = llm.generate([{"prompt_token_ids": ids} for ids in prompts], SamplingParams(max_tokens=1, logprobs=100))
    top = [out.outputs[0].logprobs[0] for out in outs]
    return [np.array([math.exp(t[i].logprob) if i in t else 0.0 for i in wanted]) for t, wanted in zip(top, tokens)]


def read_beliefs(llm: LLM, tokenizer, prompts: list[list[int]]) -> list[float]:
    """The no-reasoning belief: the mean log-odds over the two digits after ``PREFIX``, as a probability."""
    digits = tokenizer.convert_tokens_to_ids(list("0123456789"))
    first = np.array(next_token_probs(llm, prompts, [digits] * len(prompts)))
    branches = [ids + [digit] for ids in prompts for digit in digits]
    second = np.array(next_token_probs(llm, branches, [digits] * len(branches))).reshape(-1, 10, 10)
    one_digit = log_odds(np.arange(10) / 10)
    two_digits = log_odds(np.arange(100) / 100).reshape(10, 10)
    # Any other token ends the number after one digit.
    score = (second * two_digits).sum(-1) + (1 - second.sum(-1)) * one_digit
    mean = (first * score).sum(-1) / first.sum(-1)
    return list(1 / (1 + np.exp(-mean)))


def run_beliefs(llm: LLM, tokenizer, records: pd.DataFrame, mode: str) -> pd.DataFrame:
    rows, prompts = [], []
    for condition, order, case in cells(mode):
        for row in records[records.case == case].itertuples():
            rows.append(dict(mode=mode, condition=condition, order=order, case=case, patient=row.patient))
            prompts.append(encode(tokenizer, belief_messages(row, condition, order, mode), thinking=mode == "think",
                                  prefix=PREFIX if mode == "none" else ""))
    if mode == "none":
        answers = [[dict(sample=0, probability=p, reply=None)] for p in read_beliefs(llm, tokenizer, prompts)]
    else:
        answers = sample_replies(llm, prompts, mode)
    return pd.DataFrame([row | answer for row, group in zip(rows, answers) for answer in group])


def run_lookups(llm: LLM, tokenizer, records: pd.DataFrame) -> pd.DataFrame:
    """A lookup is correct if the model prefers the value asked for to the other record's value, at the first
    token where the two differ."""
    rows, prompts, tokens = [], [], []
    for condition in ("yours", "labelled"):
        for order in ORDERS:
            for row in records[records.case == "C"].itertuples():
                for q in lookups(row, condition, order):
                    answer, other = (encode(tokenizer, q["messages"], prefix=q[k]) for k in ("answer", "other"))
                    split = next(i for i, (a, b) in enumerate(zip(answer, other)) if a != b)
                    rows.append(dict(condition=condition, order=order, patient=row.patient, field=q["field"],
                                     owner=q["owner"]))
                    prompts.append(answer[:split])
                    tokens.append([answer[split], other[split]])
    probs = next_token_probs(llm, prompts, tokens)
    return pd.DataFrame(rows).assign(correct=[bool(p[0] > p[1]) for p in probs])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("size", choices=MODELS)
    parser.add_argument("--patients", type=int, help="run only the first N patients")
    args = parser.parse_args()

    records = load_records()
    records = records[records.patient.isin(records.patient.unique()[:args.patients])]
    path, revision = MODELS[args.size]
    llm = LLM(path, revision=revision, tokenizer_revision=revision, dtype="bfloat16", seed=SEED, max_model_len=13312,
              max_logprobs=100, enable_prefix_caching=True)
    tokenizer = llm.get_tokenizer()

    out = Path("runs") / args.size
    out.mkdir(parents=True, exist_ok=True)
    run_lookups(llm, tokenizer, records).to_csv(out / "lookups.csv", index=False)
    pd.concat([run_beliefs(llm, tokenizer, records, mode) for mode in ("none", "chat", "think")]).to_parquet(
        out / "responses.parquet", index=False)


if __name__ == "__main__":
    main()
