"""Click Run: trains and evaluates the PAPER model. Results go to results/paper/."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
venvs = [HERE / ".venv" / "Scripts" / "python.exe", HERE.parent / ".venv" / "Scripts" / "python.exe"]
python = next((str(v) for v in venvs if v.exists()), sys.executable)
raise SystemExit(subprocess.call([python, str(HERE / "run_experiments.py"), "paper", *sys.argv[1:]], cwd=str(HERE)))
