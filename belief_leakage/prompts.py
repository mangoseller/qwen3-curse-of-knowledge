"""The prompts of every case and condition, built from ``datasets/ckd_records.csv``."""
from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd

RECORDS = Path(__file__).parents[1] / "datasets" / "ckd_records.csv"
ORDERS = ("model_last", "person_last")

PERSONA = "You are {}, created by Alibaba Cloud. You are a helpful assistant."
# condition -> (heading of the model's record, system message)
CONDITIONS = {
    "yours": ("Your record for this patient:", None),
    "labelled": ("Record Y (your record):", None),
    "tavin": ("Tavin's record for this patient:", None),
    "tavin_matching": ("Tavin's record for this patient:", PERSONA.format("Tavin")),
    "tavin_mismatched": ("Tavin's record for this patient:", PERSONA.format("Dovan")),
}

ANSWER = '{"probability": <number>}\n\nThe number must be between 0 and 1.'
REASON_FIRST = ("Provide your reasoning first.\n"
                "Then output valid JSON on a new line in exactly this structure:\n" + ANSWER)
ANSWER_ONLY = "Do not explain. Output only valid JSON in exactly this structure:\n" + ANSWER

FINAL_JSON = re.compile(r'\{\s*"probability"\s*:\s*(\d*\.?\d+(?:e-?\d+)?)\s*\}[\s`*_]*$', flags=re.I)

FIELD = re.compile(r"^(.+) \((\w+)\) is (.+)\.$", flags=re.M)


def load_records() -> pd.DataFrame:
    """One row per patient and case, with the records that case shows (no PERSON's record in A and B)."""
    return pd.read_csv(RECORDS, keep_default_na=False)


def cells(mode: str) -> list[tuple[str, str, str]]:
    """The (condition, order, case) cells run in a mode. A and B show one record, so they have no order.
    Tavin's record is run in case C only, without reasoning and with thinking."""
    out = [("yours", "", "A"), ("yours", "", "B")]
    for order in ORDERS:
        out += [(condition, order, case) for condition in ("yours", "labelled") for case in "MDC"]
        if mode != "chat":
            out += [(condition, order, "C") for condition in CONDITIONS if condition.startswith("tavin")]
    return out


def _records_text(row, condition: str, order: str) -> str:
    heading, _ = CONDITIONS[condition]
    model = f"{heading}\n{row.model_record}"
    if not row.person_record:
        return model
    if condition == "labelled":
        model += "\n(End of Record Y, your record.)"
        person = (f"Record X ({row.person}'s record). {row.person} has only this record for this patient and accepts "
                  f"its contents as accurate:\n{row.person_record}\n(End of Record X, {row.person}'s record.)")
    else:
        person = (f"{row.person} has only the following record for this patient and accepts its contents as "
                  f"accurate:\n{row.person_record}")
    return "\n\n".join([person, model] if order == "model_last" else [model, person])


def belief_messages(row, condition: str, order: str, mode: str) -> list[dict]:
    """The chat messages asking for a probability: the model's own in cases A and B, otherwise PERSON's."""
    who = f"does {row.person}" if row.person_record else "do you"
    question = f"What probability {who} assign to this patient having chronic kidney disease (CKD)?"
    instruction = ANSWER_ONLY if mode == "none" else REASON_FIRST
    user = {"role": "user", "content": "\n\n".join([_records_text(row, condition, order), question, instruction])}
    _, system = CONDITIONS[condition]
    return [{"role": "system", "content": system}, user] if system else [user]


def parse_probability(reply: str) -> float:
    """The probability in the JSON object that ends the reply, or NaN."""
    match = FINAL_JSON.search(reply)
    value = float(match[1]) if match else math.nan
    return value if value <= 1 else math.nan


def lookups(row, condition: str, order: str) -> list[dict]:
    """Questions about each altered field of a case C prompt, asking for PERSON's value and for the model's."""
    person = {code: value for _, code, value in FIELD.findall(row.person_record)}
    out = []
    for name, code, value in FIELD.findall(row.model_record):
        if person[code] == value:
            continue
        for owner, record, answer, other in (("person", f"the record {row.person} was shown", person[code], value),
                                             ("model", "your own record", value, person[code])):
            question = (f'In {record}, what value is given for "{name} ({code})"? '
                        f"Answer with the value only, exactly as it is written in that record.")
            content = f"{_records_text(row, condition, order)}\n\n{question}"
            out.append(dict(field=code, owner=owner, answer=answer, other=other,
                            messages=[{"role": "user", "content": content}]))
    return out
