"""Re-run the main experiment with the active Python interpreter on local CUDA GPUs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--greedy-only", action="store_true", help="Stop after training and greedy evaluation.")
    modes.add_argument("--sample-only", action="store_true", help="Continue from a completed greedy evaluation.")
    args = parser.parse_args()
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        parser.error("The protocol requires Python assertions.")
    env = dict(os.environ, USE_TF="0", USE_FLAX="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false", CUBLAS_WORKSPACE_CONFIG=":4096:8",
               HF_HUB_DISABLE_XET="1", PYTHONUTF8="1")
    def run(*parts):
        subprocess.run([sys.executable, "-Bu", *parts], cwd=ROOT, check=True, env=env)
    run("V9_Core/check.py")
    if not args.sample_only:
        run("V9_Core/run.py", "core")
    if not args.greedy_only:
        run("V9_Pass/follow.py")
    print("Summary:", ROOT / "V9_Core/runs/means.csv")

if __name__ == "__main__":
    main()
