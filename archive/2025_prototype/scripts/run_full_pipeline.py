#!/usr/bin/env python3
from __future__ import annotations

"""End-to-end orchestration script for the NASA TF.js pipeline.

The pipeline is executed in the following order:
1. Clean old outputs.
2. Preprocess data.
3. Train expert models (1-9) with Keras.
4. Train the final synthesis model with Keras.
5. Convert all Keras models to TensorFlow.js format for web use.

Usage:
    python3 scripts/run_full_pipeline.py
"""

import subprocess
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[1]

def _run_step(argv: List[str], label: str) -> None:
    print(f"\n{'='*10} {label} {'='*10}")
    
    command: List[str]
    # Eğer komut bir python scripti ise, python3 ile çalıştır
    if argv[0].endswith(".py"):
        command = [sys.executable, *argv]
    else: # Değilse, bir sistem komutu olarak kabul et
        command = argv

    try:
        # Use python3 explicitly
        subprocess.run(command, cwd=REPO_ROOT, check=True)
    except subprocess.CalledProcessError as exc:
        print(f"{label} failed with exit code {exc.returncode}")
        raise SystemExit(exc.returncode) from exc
    except FileNotFoundError:
        print(f"Error: '{command[0]}' command not found. Please ensure it is in your PATH.")
        raise SystemExit(1)

def main() -> int:
    _run_step(["scripts/clean_outputs.py"], "Phase 0: Cleaning Outputs")
    _run_step(["scripts/phase0/data_preprocessor.py"], "Phase 1: Preprocessing Data")
    _run_step(["scripts/phase2/train_experts.py"], "Phase 2: Training Expert Models (1-9)")
    _run_step(["scripts/phase3/train_synthesis_model.py"], "Phase 3: Training Synthesis Model")
    
    print("\n" + "="*40)
    print("✅✅✅ Pipeline Completed Successfully! ✅✅✅")
    print("\nAll models have been trained.")
    print("You can now run the web server.")
    print("To start the server locally, run:")
    print("    uvicorn api.index:app --reload")
    print("="*40)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
