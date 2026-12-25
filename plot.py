"""Draws docs/comparison.png from results/comparison.json.   Run:  python plot.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
MODELS = [("untrained", "Small model, untrained", "#b9bec6"), ("trained", "Small model, after training", "#257de0"), ("large", "Large model", "#4a5160")]
METRICS = [("orders_fully_right", "orders", "Orders read completely right"),
           ("right_decisions", "documents", "Right decision: book, ask a person or reject"),
           ("clean_orders_booked", "clean_orders", "Clean orders booked without a person")]


def main() -> None:
    results = json.loads((ROOT / "results" / "comparison.json").read_text(encoding="utf-8"))["summary"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": "#1f2530"})
    figure, axis = plt.subplots(figsize=(10, 5.6), dpi=160)
    for group, (count, total, title) in enumerate(METRICS):
        top = group * 1.25
        axis.text(0, top - 0.42, title, fontweight="bold", va="center")
        for i, (key, _, color) in enumerate(MODELS):
            share = 100 * results[key][count] / results[key][total]
            axis.barh(top + i * 0.27 - 0.13, share, height=0.23, color=color)
            axis.text(share + 1, top + i * 0.27 - 0.13, f"{share:.0f} %  ({results[key][count]} of {results[key][total]})", va="center", fontsize=11)
    axis.set_ylim(3.05, -0.6)
    axis.set_xlim(0, 122)
    axis.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color in MODELS]
    figure.legend(handles, [label for _, label, _ in MODELS], loc="lower left", bbox_to_anchor=(0.05, 0.0), ncol=3, frameon=False, fontsize=11)
    figure.subplots_adjust(left=0.05, right=0.98, top=0.99, bottom=0.08)
    (ROOT / "docs").mkdir(exist_ok=True)
    figure.savefig(ROOT / "docs" / "comparison.png", facecolor="white")


if __name__ == "__main__":
    main()
