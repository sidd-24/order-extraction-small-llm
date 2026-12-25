"""
Lets the small model read documents and saves its raw answers, so they can be scored later
without a GPU.

    python predict.py --untrained                 # test documents, model without training
    python predict.py                             # test documents, trained model
    python predict.py --documents validation      # made-up documents with unseen layouts
"""
import argparse
import json
import time
from pathlib import Path

import small_llm
from agent_repo import AGENT
from intake.documents import load as load_document

ROOT = Path(__file__).parent


def test_documents() -> list[dict]:
    """The 93 documents of order-to-erp-agent, read by the agent's own code."""
    evaluation = AGENT / "data" / "eval"
    today = json.loads((evaluation / "manifest.json").read_text())["today"]
    documents = []
    for line in (evaluation / "ground_truth.jsonl").read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        document = load_document(case["file"], (evaluation / "cases" / case["file"]).read_bytes())
        documents.append({"id": case["case_id"], "today": today, "sender": document.sender, "subject": document.subject, "text": document.text})
    return documents


def validation_documents() -> list[dict]:
    lines = (ROOT / "data" / "validation.jsonl").read_text(encoding="utf-8").splitlines()
    return [{"id": f"val-{i:03d}", **json.loads(line)} for i, line in enumerate(lines, 1)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--untrained", action="store_true")
    parser.add_argument("--documents", choices=["test", "validation"], default="test")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    documents = (test_documents() if args.documents == "test" else validation_documents())[: args.limit]
    tokenizer, model = small_llm.load(None if args.untrained else small_llm.ADAPTER)
    small_llm.answer(tokenizer, model, documents[0], max_new_tokens=20)      # warm-up, so the first time is not too high
    path = ROOT / "results" / f"{args.documents}-{'untrained' if args.untrained else 'trained'}.jsonl"
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        for i, document in enumerate(documents, 1):
            start = time.perf_counter()
            raw, tokens_in, tokens_out = small_llm.answer(tokenizer, model, document)
            seconds = round(time.perf_counter() - start, 2)
            file.write(json.dumps({"id": document["id"], "answer": raw, "input_tokens": tokens_in, "output_tokens": tokens_out, "seconds": seconds},
                                  ensure_ascii=False) + "\n")
            file.flush()
            print(f"[{i}/{len(documents)}] {document['id']}  {seconds} s  {tokens_out} tokens", flush=True)


if __name__ == "__main__":
    main()
