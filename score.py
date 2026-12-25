"""
Sends the saved answers of the small model through order-to-erp-agent (matching, rules, ERP) and
scores them with the agent's own scoring code. Needs no GPU and no API key.

Run:  python score.py      -> results/comparison.json, results/validation.json

The results of the large model are the published ones of order-to-erp-agent.
"""
import asyncio
import json
import statistics
import tempfile
from collections import Counter
from datetime import date
from pathlib import Path

from agent_repo import AGENT
from agent.service import OrderAgent
from erp import seed
from erp.db import open_db
from evaluate import score_case, summarize
from intake.documents import load as load_document
from langgraph.checkpoint.memory import InMemorySaver

from make_data import make_set
from small_llm import MODEL, read_answer

ROOT = Path(__file__).parent
EVALUATION = AGENT / "data" / "eval"
LARGE = AGENT / "results" / "groq-gpt-oss-120b.json"


class SavedAnswer:
    """Takes the place of the LLM in the agent and returns the answer saved for one document."""
    provider = "local"
    model = MODEL

    def __init__(self, saved: dict):
        self.saved = saved

    async def extract(self, system, user, schema, usage):
        usage.add(self.saved["input_tokens"], self.saved["output_tokens"], self.saved["seconds"] * 1000)
        return schema.model_validate(read_answer(self.saved["answer"]))


def read_answers(path: Path) -> dict[str, dict]:
    return {a["id"]: a for a in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


async def score(answers: dict[str, dict], name: str) -> tuple[dict, list[dict]]:
    today = date.fromisoformat(json.loads((EVALUATION / "manifest.json").read_text())["today"])
    cases = [json.loads(line) for line in (EVALUATION / "ground_truth.jsonl").read_text(encoding="utf-8").splitlines()]
    scores = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for case in cases:
            erp = Path(folder) / f"{case['case_id']}.db"       # a fresh ERP for each document, as in the agent's evaluation
            with open_db(erp) as connection:
                seed.build(connection, today=today)
            saved = answers[case["case_id"]]
            # The resolver needs an LLM that can use tools, so unclear lines go to a person instead
            agent = OrderAgent(SavedAnswer(saved), erp, Path(folder) / "runs.db", InMemorySaver(), use_resolver=False)
            document = load_document(case["file"], (EVALUATION / "cases" / case["file"]).read_bytes())
            result = await agent.submit(document, today=today)
            scores.append({**score_case(case, result), "latency_ms": saved["seconds"] * 1000})
    return summarize(scores, {"name": name}), scores


def row(summary: dict, scores: list[dict]) -> dict:
    """The figures of the comparison table."""
    orders = [s for s in scores if s["expected_decision"] != "reject"]
    clean = [s for s in scores if s["expected_decision"] == "auto_approve"]
    return {
        "documents": len(scores),
        "right_decisions": sum(s["decision_correct"] for s in scores),
        "orders": len(orders),
        "orders_fully_right": sum(s["document_correct"] for s in orders),
        "clean_orders": len(clean),
        "clean_orders_booked": sum(s["decision"] == "auto_approve" and s["document_correct"] for s in clean),
        "wrong_bookings": summary["unsafe_auto_approvals"],
        "line_f1": summary["line_f1"],
        "unreadable_answers": sum(s["decision"] in (None, "error") for s in scores),
        "seconds_median": round(statistics.median(s["latency_ms"] for s in scores if s["latency_ms"]) / 1000, 1),
    }


def score_validation(answers: dict[str, dict]) -> dict:
    """Compares the answers for the made-up e-mails with the correct ones, field by field."""
    documents = make_set(100, seed=2, validation=True)
    right, lines, lines_right = Counter(), 0, 0
    for i, document in enumerate(documents, 1):
        expected, given = document["answer"], read_answer(answers[f"val-{i:03d}"]["answer"])
        right.update(field for field in expected if given[field] == expected[field])
        lines += len(expected["lines"])
        lines_right += sum(a == b for a, b in zip(given["lines"], expected["lines"]))
    return {"documents": len(documents), "fields_right": dict(right), "lines": lines, "lines_right": lines_right}


async def main() -> None:
    rows, details = {}, {}
    for name in ("untrained", "trained"):
        summary, scores = await score(read_answers(ROOT / "results" / f"test-{name}.jsonl"), name)
        rows[name] = row(summary, scores)
        details[name] = [{k: s[k] for k in ("case_id", "category", "expected_decision", "decision", "document_correct", "unsafe_auto_approval",
                                            "header", "expected_lines", "correct_lines", "wrong_lines", "issues")} for s in scores]
    large = json.loads(LARGE.read_text(encoding="utf-8"))
    rows["large"] = row(large["summary"], large["cases"])
    (ROOT / "results" / "comparison.json").write_text(json.dumps({"summary": rows, "cases": details}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    validation = score_validation(read_answers(ROOT / "results" / "validation-trained.jsonl"))
    (ROOT / "results" / "validation.json").write_text(json.dumps(validation, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"test": rows, "validation": validation}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
