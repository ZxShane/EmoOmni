#!/usr/bin/env python3
"""Fail early when the required EmoOmni ms-swift patch is not installed."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

try:
    installed = version("ms-swift")
except PackageNotFoundError:
    raise SystemExit("ERROR: ms-swift is not installed. Run scripts/install_ms_swift.sh.")

if installed != "3.11.1":
    raise SystemExit(f"ERROR: EmoOmni requires ms-swift 3.11.1, found {installed}.")

import swift

trainer = Path(swift.__file__).resolve().parent / "trainers/rlhf_trainer/grpo_trainer.py"
source = trainer.read_text(encoding="utf-8")
if "emoomni_token_stats" not in source:
    raise SystemExit(
        "ERROR: ms-swift 3.11.1 is unpatched. Run scripts/install_ms_swift.sh "
        "or apply patches/ms-swift-3.11.1-dyme.patch."
    )
print(f"EmoOmni ms-swift patch OK: {trainer}")
