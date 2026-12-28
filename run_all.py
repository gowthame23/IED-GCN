#!/usr/bin/env python3
"""
Master Execution Script for Project 1: Geospatial Landslide Risk Intelligence.
Runs all pipeline stages, SQL analysis, asset generation, documentation rendering,
and automated test suite, writing raw command output to reports/RUN_LOG.md.
Exits immediately with a non-zero exit code if any step fails.
"""

import sys
import subprocess
from pathlib import Path


def sanitize_text(text: str, base_dir: Path, py_exe: str) -> str:
    """Sanitizes local machine paths, virtualenv prefixes, and user directories."""
    if not text:
        return ""
    # Base directory
    b_str = str(base_dir)
    text = text.replace(b_str, "<project-root>")
    text = text.replace(b_str.replace("\\", "/"), "<project-root>")
    # Python executable
    text = text.replace(py_exe, "<venv-python>")
    text = text.replace(py_exe.replace("\\", "/"), "<venv-python>")
    # Generic user and temp paths via standard library
    import tempfile

    td = tempfile.gettempdir()
    text = text.replace(td, "<temp>")
    text = text.replace(td.replace("\\", "/"), "<temp>")
    home = str(Path.home())
    text = text.replace(home, "<user>")
    text = text.replace(home.replace("\\", "/"), "<user>")
    return text


def run_cmd(cmd: list, log_file, base_dir: Path, py_exe: str) -> int:
    cmd_str = " ".join(cmd)
    sanitized_cmd = sanitize_text(cmd_str, base_dir, py_exe)
    print(f"\n[EXEC] {cmd_str}")
    log_file.write(f"\n## COMMAND: {sanitized_cmd}\n```\n")
    log_file.flush()

    res = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=str(base_dir),
    )
    sanitized_stdout = sanitize_text(res.stdout, base_dir, py_exe)
    log_file.write(sanitized_stdout)
    log_file.write("\n```\n")
    log_file.flush()
    print(res.stdout)

    if res.returncode != 0:
        print(f"[!] Command failed with exit code {res.returncode}")
        log_file.write(
            f"\n[!] STEP FAILED with exit code {res.returncode}. Aborting execution.\n"
        )
        log_file.flush()
        sys.exit(res.returncode)

    return res.returncode


def main():
    script_path = Path(__file__).resolve()
    base_dir = (
        script_path.parent.parent
        if script_path.parent.name == "scripts"
        else script_path.parent
    )
    reports_dir = base_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    log_path = reports_dir / "RUN_LOG.md"

    # Select Python executable (prefer local .venv or active sys.executable)
    venv_py = base_dir / ".venv" / "Scripts" / "python.exe"
    py_exe = str(venv_py) if venv_py.exists() else sys.executable

    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write(
            "# Project 1 Execution Run Log: Geospatial Landslide Risk Intelligence\n"
        )
        log_file.write("Date: 2026-11-20\n\n")

        # 1. Run Pipeline
        run_cmd(
            [py_exe, str(base_dir / "scripts" / "run_pipeline.py")],
            log_file,
            base_dir,
            py_exe,
        )

        # 2. Run Dashboard Assets
        run_cmd(
            [py_exe, str(base_dir / "scripts" / "generate_dashboard_assets.py")],
            log_file,
            base_dir,
            py_exe,
        )

        # 3. Run SQL Analysis
        run_cmd(
            [py_exe, str(base_dir / "sql" / "run_sql.py")], log_file, base_dir, py_exe
        )

        # 4. Generate Notebooks
        run_cmd(
            [py_exe, str(base_dir / "notebooks" / "generate_landslide_notebooks.py")],
            log_file,
            base_dir,
            py_exe,
        )

        # 4b. Execute the notebooks so their outputs match the fresh metrics
        run_cmd(
            [py_exe, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace"]
            + sorted(str(p) for p in (base_dir / "notebooks").glob("0*.ipynb")),
            log_file,
            base_dir,
            py_exe,
        )

        # 5. Run Pytest Suite
        run_cmd(
            [py_exe, "-m", "pytest", str(base_dir / "tests_analytics"), "-v"],
            log_file,
            base_dir,
            py_exe,
        )

    print(
        "\n================================================================================"
    )
    print(f"LANDSLIDE RUN_ALL COMPLETED. Run Log: {log_path}")
    print(
        "================================================================================"
    )
    sys.exit(0)


if __name__ == "__main__":
    main()
