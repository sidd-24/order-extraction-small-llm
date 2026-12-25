"""
Fine-tunes the small model with LoRA: the model itself stays frozen, only small extra
matrices next to its layers are trained. That fits on a laptop GPU with 8 GB.

Run:  python train.py      -> models/adapter, results/training.json   (needs an NVIDIA GPU)
"""
import argparse
import json
import random
import time
from pathlib import Path

from small_llm import ADAPTER, MODEL, prompt  # first, because it sets up transformers

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).parent


def read(name: str) -> list[dict]:
    return [json.loads(line) for line in (ROOT / "data" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def encode(tokenizer, document: dict) -> tuple[list[int], int]:
    """Returns (tokens of prompt and answer, number of prompt tokens)."""
    question = tokenizer(prompt(tokenizer, document))["input_ids"]
    answer = tokenizer(json.dumps(document["answer"], ensure_ascii=False) + tokenizer.eos_token)["input_ids"]
    return question + answer, len(question)


def answer_loss(model, tokens: list[int], prompt_length: int) -> torch.Tensor:
    """
    How badly the model predicts each next token of the answer. The prompt doesn't count: the model
    should learn to answer, and scoring 151,000 vocabulary entries per prompt token would fill the memory.
    """
    ids = torch.tensor([tokens], device="cuda")
    qwen = model.get_base_model()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = qwen.model(input_ids=ids, use_cache=False).last_hidden_state
        scores = qwen.lm_head(hidden[0, prompt_length - 1:-1])
    return torch.nn.functional.cross_entropy(scores.float(), ids[0, prompt_length:])


def mean_loss(model, documents: list[tuple]) -> float:
    model.eval()
    with torch.inference_mode():
        losses = [answer_loss(model, *document).item() for document in documents]
    model.train()
    return sum(losses) / len(losses)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4, help="documents per update; they are read one by one to save memory")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--limit", type=int, help="train on the first N documents only (for a quick try)")
    args = parser.parse_args()
    random.seed(0)
    torch.manual_seed(0)

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    documents = [encode(tokenizer, d) for d in read("train")[: args.limit]]
    validation = [encode(tokenizer, d) for d in read("validation")]

    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules="all-linear"))
    trained, total = model.get_nb_trainable_parameters()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate)
    updates = len(documents) // args.batch_size * args.epochs
    schedule = get_cosine_schedule_with_warmup(optimizer, updates // 20, updates)

    report = {"model": MODEL, "documents": len(documents), "epochs": args.epochs, "batch_size": args.batch_size,
              "learning_rate": args.learning_rate, "trained_parameters": trained, "all_parameters": total,
              "gpu": torch.cuda.get_device_name(), "validation_loss_before": round(mean_loss(model, validation), 4), "history": []}
    print(f"{trained:,} of {total:,} parameters are trained; validation loss before: {report['validation_loss_before']}", flush=True)
    best, started = float("inf"), time.time()
    for epoch in range(1, args.epochs + 1):
        random.shuffle(documents)
        running = 0.0
        for i, document in enumerate(documents, 1):
            loss = answer_loss(model, *document)
            (loss / args.batch_size).backward()
            running += loss.item()
            if i % args.batch_size == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad()
            if i % 200 == 0:
                print(f"epoch {epoch}, document {i}: mean loss {running / i:.4f}, {time.time() - started:.0f} s", flush=True)
        validation_loss = mean_loss(model, validation)
        report["history"].append({"epoch": epoch, "train_loss": round(running / len(documents), 4), "validation_loss": round(validation_loss, 4)})
        print(f"epoch {epoch} done: {report['history'][-1]}", flush=True)
        if validation_loss < best:               # keep the epoch that reads unseen layouts best
            best, report["kept_epoch"] = validation_loss, epoch
            model.save_pretrained(ADAPTER)
    report["minutes"] = round((time.time() - started) / 60, 1)
    report["gpu_memory_gb"] = round(torch.cuda.max_memory_reserved() / 1024**3, 1)
    if not args.limit:
        (ROOT / "results").mkdir(exist_ok=True)
        (ROOT / "results" / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
