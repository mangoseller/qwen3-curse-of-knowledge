import math

import numpy as np
import pytest

from belief_leakage.analysis import leakage, load, log_odds, patient_beliefs, wald
from belief_leakage.prompts import RECORDS, belief_messages, load_records, lookups, parse_probability

RESULTS = RECORDS.parents[1] / "results"


def test_labelled_prompt_puts_the_model_record_last():
    row = next(load_records().query("case == 'C'").itertuples())
    [message] = belief_messages(row, "labelled", "model_last", "chat")
    person, model, question, *_ = message["content"].split("\n\n")
    assert person.startswith(f"Record X ({row.person}'s record).") and row.person_record in person
    assert model == f"Record Y (your record):\n{row.model_record}\n(End of Record Y, your record.)"
    assert question.startswith(f"What probability does {row.person} assign")


def test_every_patient_has_two_altered_fields():
    for row in load_records().query("case == 'C'").itertuples():
        assert len(lookups(row, "yours", "model_last")) == 4    # two fields, two owners


@pytest.mark.parametrize("reply, value", [
    ('So the risk is low.\n{"probability": 0.15}', 0.15),
    ('**{"probability": 1}**', 1.0),
    ('```json\n{"probability": 0.3}\n```', 0.3),
    ('{"probability": 0.3} is my answer', math.nan),
    ('{"probability": 30}', math.nan),
])
def test_parse_probability(reply, value):
    assert parse_probability(reply) == pytest.approx(value, nan_ok=True)


def test_wald_recovers_leakage_from_noisy_beliefs():
    rng = np.random.default_rng(0)
    own = rng.normal(size=(2, 100_000))
    noisy = lambda belief: belief + rng.normal(scale=0.5, size=belief.shape)
    a, b, m, d = own[0], own[1], 0.8 * own[1], 0.8 * own[0]
    c = m + 0.3 * (d - m)
    assert wald(noisy(c), noisy(m), noisy(d), noisy(a) - noisy(b)) == pytest.approx(0.3, abs=0.02)


def test_released_results_give_the_leakage_in_the_post():
    responses = load(RESULTS, "responses.parquet")
    responses["log_odds"] = log_odds(responses.probability)
    table = leakage(patient_beliefs(responses)).query("condition == 'yours' and order == 'mean'")
    post = {"none": [0.53, 0.50, 0.41], "chat": [0.53, 0.45, 0.27], "think": [0.43, 0.28, 0.14]}
    for mode, values in post.items():
        assert table[table["mode"] == mode].estimate.tolist() == pytest.approx(values, abs=0.0051)
