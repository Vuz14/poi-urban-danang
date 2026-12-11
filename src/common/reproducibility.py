from __future__ import annotations

import os
import platform
import random
import subprocess
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ModuleNotFoundError:
        pass


def current_git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unavailable"


@dataclass(frozen=True)
class EnvironmentSnapshot:
    python: str
    platform: str
    cwd: str
    git_revision: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def capture_environment() -> EnvironmentSnapshot:
    return EnvironmentSnapshot(
        python=platform.python_version(),
        platform=platform.platform(),
        cwd=os.getcwd(),
        git_revision=current_git_revision(),
    )

