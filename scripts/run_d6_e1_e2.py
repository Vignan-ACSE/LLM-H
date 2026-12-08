#!/usr/bin/env python
"""Run D6, E1 and E2 from the LLM-H project root."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for script in (
    "d6_calibration.py",
    "e1_confidence_correctness.py",
    "e2_disagreements.py",
):
    path = ROOT / "scripts" / script
    print(f"\n{'=' * 65}\nRunning {script}\n{'=' * 65}", flush=True)
    subprocess.run([sys.executable, str(path)], cwd=ROOT, check=True)

print("\n[SUCCESS] D6, E1 and E2 completed.")
