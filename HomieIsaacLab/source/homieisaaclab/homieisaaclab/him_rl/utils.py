"""Utility helpers for HIM training stack."""

from __future__ import annotations

import os
import subprocess
from typing import Any

from torch.utils.tensorboard import SummaryWriter


def store_code_state(*args: Any, **kwargs: Any) -> None:
    """Compatibility no-op for legacy HIM runner."""
    return None


class WandbSummaryWriter(SummaryWriter):
    """Tensorboard fallback compatible with old HOMIE wandb logger API."""

    def __init__(self, log_dir: str, flush_secs: int = 10, cfg: dict | None = None):
        super().__init__(log_dir=log_dir, flush_secs=flush_secs)
        self.cfg = cfg or {}

    def log_config(self, *args: Any, **kwargs: Any) -> None:
        return None



def git_head(repo_path: str) -> str:
    """Return current git HEAD hash if available."""
    try:
        out = subprocess.check_output(["git", "-C", repo_path, "rev-parse", "HEAD"], text=True).strip()
        return out
    except Exception:
        return "unknown"



def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)
