"""Recompute results in build/ without overwriting archived outputs."""
import os
import subprocess
import sys
from pathlib import Path
from shutil import copyfile

root = Path(__file__).resolve().parent
out = root / "build"
out.mkdir(exist_ok=True)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
for name in ["verify", "fit", "check", "early", "uncertainty", "plots"]:
    print("Running", name, flush=True)
    with (out / (name + ".log")).open("w") as log:
        subprocess.run([sys.executable, root / "anc" / (name + ".py")],
                       cwd=out, stdout=log, check=True)
copyfile(root / "paper/main.tex", out / "main.tex")
print("Results and LaTeX source written to", out)
