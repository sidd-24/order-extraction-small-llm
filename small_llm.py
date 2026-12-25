"""The small model: which one it is, what it is asked, and how its answer is read."""
import json
import os
from pathlib import Path

# transformers 5 would otherwise download compiled add-ons from the internet when a model is loaded
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import agent_repo  # noqa: F401  (makes order-to-erp-agent importable)
from intake.models import ExtractedLine, ExtractedOrder
from intake.prompts import EXTRACT_SYSTEM, EXTRACT_USER

MODEL = "Qwen/Qwen3-0.6B"
ADAPTER = Path(__file__).parent / "models" / "adapter"

# The large model gets the schema through Groq's strict JSON mode. The small one runs without such
# a mode, so it reads the format in the prompt. The rules above it are the same for both.
FORMAT = """
Answer with one JSON object and nothing else, in exactly this form. Use null for anything the document does not say.
{"document_type": "order", "customer_name": null, "customer_reference": null, "requested_delivery_text": null,
 "requested_delivery_date": null, "delivery_address": null, "notes": null,
 "lines": [{"line_no": 1, "customer_sku": null, "manufacturer_part": null, "description": "", "quantity": 1.0,
            "unit": null, "requested_unit_price": null}]}
"""


def messages(document: dict) -> list[dict]:
    """The same user message that order-to-erp-agent sends to the large model."""
    user = EXTRACT_USER.format(today=document["today"], sender=document["sender"] or "unknown",
                               subject=document["subject"] or "", text=document["text"])
    return [{"role": "system", "content": EXTRACT_SYSTEM + FORMAT}, {"role": "user", "content": user}]


def prompt(tokenizer, document: dict) -> str:
    return tokenizer.apply_chat_template(messages(document), tokenize=False, add_generation_prompt=True, enable_thinking=False)


def read_answer(text: str) -> dict:
    """
    The answer as a dictionary. Text around the JSON is ignored and a left-out field counts as null,
    so the untrained model is judged by what it read and not by its manners. Raises ValueError without JSON.
    """
    order = json.loads(text[text.find("{"):text.rfind("}") + 1])
    lines = [{**dict.fromkeys(ExtractedLine.model_fields), **line} for line in order.get("lines") or []]
    return {**dict.fromkeys(ExtractedOrder.model_fields), **order, "lines": lines}


def load(adapter: Path | None = None):
    """Returns (tokenizer, model) on the GPU if there is one. Without an adapter it is the untrained model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return tokenizer, model.eval()


def answer(tokenizer, model, document: dict, max_new_tokens: int = 1200) -> tuple[str, int, int]:
    """Returns (raw answer, input tokens, output tokens). No sampling, so a run can be repeated."""
    import torch

    inputs = tokenizer(prompt(tokenizer, document), return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None)
    n = inputs["input_ids"].shape[1]
    return tokenizer.decode(output[0, n:], skip_special_tokens=True), n, output.shape[1] - n
