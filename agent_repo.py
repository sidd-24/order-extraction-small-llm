"""
Makes the code of order-to-erp-agent importable (prompts, schema, documents, scoring).
Expected next to this folder; set ORDER_AGENT_DIR if it is somewhere else.
"""
import os
import sys
from pathlib import Path

AGENT = Path(os.getenv("ORDER_AGENT_DIR", Path(__file__).parent.parent / "order-to-erp-agent")).resolve()
if not (AGENT / "intake" / "prompts.py").exists():
    raise SystemExit(f"order-to-erp-agent not found in {AGENT}. Clone it there or set ORDER_AGENT_DIR.")
sys.path.insert(0, str(AGENT))
