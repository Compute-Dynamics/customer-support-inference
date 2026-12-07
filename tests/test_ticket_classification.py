import pytest

from customer_support_inference.benchmarks.classification_data import group_rows
from customer_support_inference.benchmarks.ticket_classification import parse_label, score, stratified_pairs


@pytest.mark.parametrize(("output", "stop", "prediction"), [
    ("  Refund  ", "stop", "REFUND"),
    ("", "stop", None),
    ("REFUND or ORDER", "stop", None),
    ("unknown", "stop", None),
    ("REFUND", "length", None),
])
def test_parser_requires_one_complete_allowed_label(output, stop, prediction):
    assert parse_label(output, ("REFUND", "ORDER"), stop) == prediction


def test_invalid_predictions_stay_in_quality_denominator():
    summary = score([
        {"gold": "REFUND", "prediction": "REFUND"},
        {"gold": "REFUND", "prediction": None},
        {"gold": "ORDER", "prediction": "REFUND"},
    ], ("REFUND", "ORDER"))
    assert summary["accuracy"] == pytest.approx(1 / 3)
    assert summary["invalid_rate"] == pytest.approx(1 / 3)
    assert summary["macro_f1"] == pytest.approx(0.25)
    assert summary["confusion"]["REFUND"]["<invalid>"] == 1


def test_near_duplicate_tickets_share_a_group():
    rows = [
        {"text": "Please cancel my order {{Order Number}}."},
        {"text": "Please cancel my recent order {{Order Number}}!"},
        {"text": "Send me an invoice."},
    ]
    assert {frozenset(group) for group in group_rows(rows)} == {frozenset({0, 1}), frozenset({2})}


def test_paired_conditions_reverse_order_between_cases():
    plan = list(stratified_pairs([10, 11], ("reference", "compact"), 3))
    assert [entry.params["variant"] for entry in plan] == ["reference", "compact", "compact", "reference"]
    assert plan[0].params["row"] == plan[1].params["row"]
    assert plan[2].params["row"] == plan[3].params["row"]


def test_boundary_prompt_adds_only_routing_definitions():
    from customer_support_inference.benchmarks.ticket_classification import BOUNDARIES, messages

    labels = ("CANCEL", "FEEDBACK", "DELIVERY", "SHIPPING")
    reference = messages("Test ticket", labels, "reference")
    boundary = messages("Test ticket", labels, "boundary")
    assert boundary[0]["content"] == reference[0]["content"] + BOUNDARIES
    assert boundary[1] == reference[1]
