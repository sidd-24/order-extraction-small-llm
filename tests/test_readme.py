"""The numbers in the README must be the ones in results/."""
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def results(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def test_table_shows_the_saved_results():
    small, trained, large = (results("comparison")["summary"][k] for k in ("untrained", "trained", "large"))
    for label, count, total in (("Orders read completely right", "orders_fully_right", "orders"),
                                ("Right decision (book, ask a person, reject)", "right_decisions", "documents"),
                                ("Clean orders booked without a person", "clean_orders_booked", "clean_orders")):
        a, b, c = (f"{r[count]} of {r[total]}" for r in (small, trained, large))
        assert f"| {label} | {a} | **{b}** | {c} |" in README
    assert f"| Wrong orders booked | {small['wrong_bookings']} | **{trained['wrong_bookings']}** | {large['wrong_bookings']} |" in README
    assert f"| {small['seconds_median']} | **{trained['seconds_median']}** | {large['seconds_median']} |" in README


def test_text_shows_the_saved_results():
    training, validation = results("training"), results("validation")
    assert f"for {training['minutes']:.0f} minutes" in README
    assert f"{100 * training['trained_parameters'] / training['all_parameters']:.1f} % of all values" in README
    assert f"{validation['lines_right']} of {validation['lines']} order lines" in README
