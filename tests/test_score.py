"""Scoring, tested with hand-made answers instead of a model."""
import asyncio
import json
from pathlib import Path

import pytest

import score
from small_llm import read_answer

ROOT = Path(__file__).parent.parent


def saved(case_id: str, answer: str) -> dict:
    return {"id": case_id, "answer": answer, "input_tokens": 900, "output_tokens": 100, "seconds": 2.0}


@pytest.mark.parametrize("text", ['{"notes": "x"}', 'Sure, here it is:\n```json\n{"notes": "x"}\n```', '{"notes": "x", "lines": null}\nHope this helps'])
def test_json_is_found_inside_other_text_and_missing_fields_are_null(text):
    answer = read_answer(text)
    assert answer["notes"] == "x" and answer["customer_reference"] is None and answer["lines"] == []


def test_an_answer_without_json_is_an_error():
    with pytest.raises(ValueError):
        read_answer("I cannot help with that.")


def test_unreadable_answers_are_counted_and_never_booked():
    ids = [f"case-{i:03d}" for i in range(1, 94)]
    summary, scores = asyncio.run(score.score({i: saved(i, "I cannot help with that.") for i in ids}, "broken"))
    row = score.row(summary, scores)
    assert row["unreadable_answers"] == 93
    assert row["wrong_bookings"] == 0 and row["orders_fully_right"] == 0 and row["orders"] == 88


def test_a_correct_answer_is_booked_and_a_wrong_quantity_is_not():
    # case-001: 1 box of safety glasses = 10 pieces
    order = {"document_type": "order", "customer_name": "Hansa Agrar Service KG", "customer_reference": "PO-66045", "requested_delivery_text": "CW 48",
             "requested_delivery_date": None, "delivery_address": None, "notes": None,
             "lines": [{"line_no": 1, "customer_sku": "SAF-GLASS-CLR", "manufacturer_part": None, "description": "Safety glasses EN 166, clear lens",
                        "quantity": 1, "unit": "boxes", "requested_unit_price": None}]}
    answers = {f"case-{i:03d}": saved(f"case-{i:03d}", "") for i in range(1, 94)}
    answers["case-001"] = saved("case-001", json.dumps(order))
    _, scores = asyncio.run(score.score(answers, "right"))
    assert scores[0]["decision"] == "auto_approve" and scores[0]["document_correct"]
    order["lines"][0]["quantity"] = 7                       # stands nowhere in the document
    answers["case-001"] = saved("case-001", json.dumps(order))
    _, scores = asyncio.run(score.score(answers, "wrong"))
    assert scores[0]["decision"] == "human_review" and not scores[0]["document_correct"]
