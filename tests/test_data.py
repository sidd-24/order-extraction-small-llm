"""The training data must be correct, and must not give away anything about the test documents."""
import json
import re
from datetime import date

import pytest

import make_data
import agent_repo  # noqa: F401
from erp.seed import CUSTOMERS, PRODUCTS
from intake.dates import parse_delivery
from intake.models import ExtractedOrder

TRAIN = make_data.make_set(2000, seed=1)
VALIDATION = make_data.make_set(100, seed=2, validation=True)

# The three ways order-to-erp-agent's test e-mails write an order line, and the header of its PDF table
TEST_LAYOUTS = [r"^\d+\. \d+ \w+ ", r"^(Pos\.|Item) \d+: .+ - (Menge|Qty): \d+", r"^- \d+ x .+ \(\w+\)",
                r"^(Pos Art\.-Nr\. Bezeichnung Menge Einheit|Item Part no\. Description Qty Unit)$"]


def test_the_layout_patterns_describe_the_test_documents():
    from predict import test_documents
    matched = [d["id"] for d in test_documents() if any(re.search(p, d["text"], re.M) for p in TEST_LAYOUTS)]
    assert len(matched) == 88           # all but the five mails that are no order


@pytest.mark.parametrize("pattern", TEST_LAYOUTS)
def test_training_uses_no_layout_of_the_test_documents(pattern):
    assert not [d["text"] for d in TRAIN + VALIDATION if re.search(pattern, d["text"], re.M)]


def test_training_uses_no_product_or_customer_of_the_test_documents():
    everything = "\n".join(d["subject"] + d["text"] for d in TRAIN + VALIDATION).lower()
    names = [text for p in PRODUCTS for text in (p[0], p[1], p[2], *p[10].split(";")) if text] + [c[1] for c in CUSTOMERS]
    assert [n for n in names if n.lower() in everything] == []


def test_validation_uses_layouts_and_products_that_training_does_not():
    assert not set(make_data.TRAINING_LAYOUTS + make_data.TRAINING_TABLES) & set(make_data.VALIDATION_LAYOUTS + make_data.VALIDATION_TABLES)
    assert not {i[0] for i in make_data.TRAINING_ITEMS} & {i[0] for i in make_data.VALIDATION_ITEMS}


def test_every_answer_fits_the_schema_and_stands_in_the_document():
    for document in TRAIN + VALIDATION:
        answer = ExtractedOrder.model_validate(document["answer"])
        source = document["subject"] + "\n" + document["text"]
        for value in (answer.customer_name, answer.customer_reference, answer.requested_delivery_text, answer.delivery_address, answer.notes):
            assert value is None or value in source
        for line in answer.lines:
            assert line.description in source and line.unit in source
            assert all(code is None or code in source for code in (line.customer_sku, line.manufacturer_part))


def test_delivery_dates_agree_with_the_date_parser_of_the_agent():
    checked = 0
    for document in TRAIN:
        written, expected = document["answer"]["requested_delivery_text"], document["answer"]["requested_delivery_date"]
        parsed = parse_delivery(written, date.fromisoformat(document["today"]))
        if parsed and re.search(r"\d{4}|/", written):         # a week without a year can be read in two ways near New Year
            assert parsed.isoformat() == expected, written
            checked += 1
    assert checked > 500


def test_same_seed_gives_the_same_documents():
    assert json.dumps(make_data.make_set(20, seed=5)) == json.dumps(make_data.make_set(20, seed=5))
