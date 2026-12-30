"""Click Run: trains and evaluates OUR model. Results go to results/ours/."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
venvs = [HERE / ".venv" / "Scripts" / "python.exe", HERE.parent / ".venv" / "Scripts" / "python.exe"]
python = next((str(v) for v in venvs if v.exists()), sys.executable)
raise SystemExit(subprocess.call([python, str(HERE / "run_experiments.py"), "ours", *sys.argv[1:]], cwd=str(HERE)))
