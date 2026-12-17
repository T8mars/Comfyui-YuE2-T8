"""Apply only inside the isolated generation worker. Never modify shared checkpoints."""
import json
import os
from pathlib import Path
from types import SimpleNamespace


def activate(model, kind):
    raw = os.environ.get("T8_ACE_ADAPTER")
    if not raw:
        return
    from .adapter import apply_runtime

    cfg = json.loads(raw)
    apply_runtime(SimpleNamespace(out=Path(cfg["out"]), models=Path(cfg["models"]), config=cfg["config"]), model, kind)

