"""Run from this directory with Python, NumPy, SciPy and SymPy installed."""
from pathlib import Path
from subprocess import run
from sys import executable
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
for name in ("independent", "extra", "mc"):
    print("Running", name, flush=True)
    run([executable, name+".py"], check=True, cwd=Path(__file__).resolve().parent)
