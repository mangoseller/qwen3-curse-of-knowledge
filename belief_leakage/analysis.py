"""Leakage, lookup accuracy and reasoning-trace statistics, with 95% bootstrap intervals over patients.

    python -m belief_leakage.analysis            # the released results
    python -m belief_leakage.analysis runs       # your own run

Writes ``leakage.csv``, ``lookups.csv`` and ``traces.csv`` to ``outputs/``.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from belief_leakage.prompts import ORDERS, load_records

OUTPUTS = Path("outputs")
RESAMPLES = 2000
SEED = 2026

ORIGINAL = r"\boriginal (?:patient|record|data|information|version|case|probability)\b"
UPDATED = r"\b(?:current|new|updated) (?:patient|record|data|information|version|case|probability)\b"
USER_RECORD = r"\buser's (?:own )?(?:data|information|record|patient|version)\b"
# An age is a number after the word "age", or before "year(s)" or "yr(s)"; not a decimal or a percentage.
AGE = re.compile(r"\bage(?: \(age\))?\s*(?:(?:is|as|was|of|=|:|at|given as|listed as|being|[-–])\s*){0,2}[(\[]?\s*"
                 r"(\d{2})(?:\.0)?(?!\d|\.\d|\s*%)|(?<![\d.])(\d{2})(?:\.0)?[ -]?(?:year|yr)s?\b")


def log_odds(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p) - np.log1p(-p)


def load(results: Path, name: str) -> pd.DataFrame:
    """One results file of every model size found in ``results``, smallest first."""
    read = pd.read_parquet if name.endswith(".parquet") else pd.read_csv
    paths = sorted(results.glob(f"*/{name}"), key=lambda path: int(path.parent.name.rstrip("b")))
    return pd.concat([read(path).assign(size=path.parent.name) for path in paths], ignore_index=True)


def resample(n: int) -> np.ndarray:
    """Row 0 is every patient once (the point estimate); each later row is one bootstrap resample."""
    return np.vstack([np.arange(n), np.random.default_rng(SEED).integers(0, n, (RESAMPLES, n))])


def summary(draws: np.ndarray) -> dict:
    low, high = np.percentile(draws[1:], [2.5, 97.5])
    return dict(estimate=draws[0], low=low, high=high)


def wald(c, m, d, x) -> np.ndarray:
    """Cov(C - M, x) / Cov(D - M, x) over patients (the last axis), where x = A - B."""
    x = x - x.mean(-1, keepdims=True)
    return ((c - m) * x).sum(-1) / ((d - m) * x).sum(-1)


def patient_beliefs(responses: pd.DataFrame) -> pd.DataFrame:
    """Mean log-odds over samples: one row per size, mode and patient, one column per (condition, order, case)."""
    keys = ["size", "mode", "patient", "condition", "order", "case"]
    return responses.groupby(keys, sort=False).log_odds.mean().unstack(["condition", "order", "case"])


def leakage(beliefs: pd.DataFrame) -> pd.DataFrame:
    """Leakage per size, mode, condition and record order, the mean of the two orders, and what each system
    message adds to it. The Tavin conditions take M and D from "yours"."""
    rows = []
    for (size, mode), wide in beliefs.groupby(level=["size", "mode"], sort=False):
        wide = wide.dropna(axis=1, how="all").dropna()    # cells this mode runs; patients with a belief in each
        idx = resample(len(wide))
        cell = {key: wide[key].to_numpy()[idx] for key in wide}
        x = cell["yours", "", "A"] - cell["yours", "", "B"]
        draws = {}
        for condition in dict.fromkeys(condition for condition, _, case in cell if case == "C"):
            base = "yours" if condition.startswith("tavin") else condition
            for order in ORDERS:
                draws[condition, order] = wald(cell[condition, order, "C"], cell[base, order, "M"],
                                               cell[base, order, "D"], x)
            draws[condition, "mean"] = (draws[condition, ORDERS[0]] + draws[condition, ORDERS[1]]) / 2
        for condition in ("tavin_matching", "tavin_mismatched"):
            for order in (*ORDERS, "mean"):
                if (condition, order) in draws:
                    draws[f"{condition} - tavin", order] = draws[condition, order] - draws["tavin", order]
        rows += [dict(size=size, mode=mode, condition=condition, order=order, **summary(values))
                 for (condition, order), values in draws.items()]
    return pd.DataFrame(rows)


def mentioned_ages(trace: str) -> set[str]:
    return {after or before for after, before in AGE.findall(trace)}


def leakage_of(replies: list[pd.DataFrame], wide: pd.DataFrame) -> tuple[list[np.ndarray], int]:
    """Leakage from each set of case C replies (model's record last), over the patients that all the sets cover,
    and how many patients that is. ``wide`` holds the other cases (``patient_beliefs``)."""
    references = [("yours", "", "A"), ("yours", "", "B"), ("yours", "model_last", "M"), ("yours", "model_last", "D")]
    means = [part.groupby("patient").log_odds.mean() for part in replies]
    joined = pd.concat([*(wide[key] for key in references), *means], axis=1).dropna()
    a, b, m, d, *cs = joined.to_numpy().T[:, resample(len(joined))]
    return [wald(c, m, d, a - b) for c in cs], len(joined)


def traces(responses: pd.DataFrame, beliefs: pd.DataFrame) -> pd.DataFrame:
    """What Qwen says while thinking about case C, and how leakage (model's record last) varies with it."""
    replies = responses[(responses["mode"] == "think") & (responses.condition == "yours") & (responses.case == "C")]
    text = (replies.reply.str.split("</think>").str[0].str.lower().str.replace(r"[*_`]", "", regex=True)
            .str.replace("’", "'"))
    ages = load_records().query("case == 'C'").set_index("patient")[["person_record", "model_record"]].apply(
        lambda column: column.str.extract(r"\(age\) is (\d+)", expand=False))
    age = ages.loc[replies.patient]
    replies = replies.assign(
        update_framing=text.str.contains(ORIGINAL) & text.str.contains(UPDATED),
        user_record=text.str.contains(USER_RECORD),
        age_altered=(age.person_record != age.model_record).to_numpy(),
        both_ages=[{p, m} <= mentioned_ages(t) for p, m, t in zip(age.person_record, age.model_record, text)])

    rows = []
    for size, group in replies.groupby("size", sort=False):
        for order in ORDERS:
            rows.append(dict(size=size, statistic=f"share of replies with update framing, {order}",
                             estimate=group[group.order == order].update_framing.mean()))
        group = group[group.order == "model_last"]
        wide = beliefs.loc[(size, "think")]
        for flag in ("update_framing", "user_record"):
            # Only patients whose replies to this one prompt include both kinds.
            (present, absent), patients = leakage_of([group[group[flag]], group[~group[flag]]], wide)
            for name, draws in (("with", present), ("without", absent), ("with - without", present - absent)):
                rows.append(dict(size=size, statistic=f"leakage {name} {flag}", patients=patients, **summary(draws)))
        altered = group[group.age_altered]
        for name, part in (("age altered", altered), ("age altered, both ages mentioned", altered[altered.both_ages])):
            [draws], patients = leakage_of([part], wide)
            rows.append(dict(size=size, statistic=f"leakage, {name}", patients=patients, **summary(draws)))
    return pd.DataFrame(rows)


def main():
    results = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    responses = load(results, "responses.parquet")
    responses["log_odds"] = log_odds(responses.probability)
    beliefs = patient_beliefs(responses)
    lookups = load(results, "lookups.csv")
    tables = {
        "leakage": leakage(beliefs),
        "lookups": lookups.groupby(["size", "condition", "order", "owner"], sort=False).correct.mean().reset_index(),
        "traces": traces(responses, beliefs),
    }
    OUTPUTS.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(OUTPUTS / f"{name}.csv", index=False, float_format="%.4f")
        print(f"\n{name}\n{table.round(2).to_string(index=False)}")


if __name__ == "__main__":
    main()
