import os
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROHIBITED_DIR_NAMES = {
    ".pytest_tmp",
    ".pytest_cache",
    "__pycache__",
    "test-results",
    ".next",
    "dist",
    "build",
    "node_modules",
    "backups",
    "attachments",
    "lost_found_photos",
    "test_attachments",
}

PROHIBITED_FILE_NAMES = {
    "tsconfig.tsbuildinfo",
}

ALLOWED_WAREHOUSE_DBS = {"data/analytical/landslides_dw.db"}
ALLOWED_LARGE_FILES = {"ied_gcn_project/data/features.npy": 71303168}

MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB standard limit

# Git's own storage is not project content (its pack files can be large)
SKIP_DIR_NAMES = {".git"}


def test_repository_hygiene():
    violations = []

    # Clean transient in-session caches if created during test runner initialization
    for root, dirs, files in list(os.walk(PROJECT_ROOT, topdown=False)):
        if SKIP_DIR_NAMES & set(Path(root).relative_to(PROJECT_ROOT).parts):
            continue
        for d in dirs:
            if d in (".pytest_cache", ".pytest_tmp", "__pycache__"):
                shutil.rmtree(os.path.join(root, d), ignore_errors=True)

    for root, dirs, files in os.walk(PROJECT_ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIR_NAMES]
        for d in dirs:
            if d in PROHIBITED_DIR_NAMES or d.startswith(".pytest_"):
                violations.append(
                    f"Prohibited directory found: {os.path.relpath(os.path.join(root, d), PROJECT_ROOT)}"
                )

        for f in files:
            path = Path(root) / f
            rel = path.relative_to(PROJECT_ROOT)
            rel_str = str(rel).replace("\\", "/")

            if f.endswith((".pyc", ".pyo", "$py.class")):
                violations.append(f"Compiled bytecode found: {rel}")
            if f in PROHIBITED_FILE_NAMES:
                violations.append(f"Prohibited file found: {rel}")
            if f.startswith("restore_pending."):
                violations.append(f"Restore marker file found: {rel}")

            # Check database files: all *.db, *.db-shm, *.db-wal forbidden except documented warehouse DBs
            if f.endswith((".db", ".db-shm", ".db-wal")):
                if rel_str not in ALLOWED_WAREHOUSE_DBS:
                    violations.append(f"Unapproved database file found: {rel}")

            if f == ".env" or (f.startswith(".env.") and f != ".env.example"):
                violations.append(f"Environment file found: {rel}")

            if f.startswith("CREDENTIALS") or f.endswith(".local.md"):
                violations.append(f"Credential or local file found: {rel}")

            try:
                size = path.stat().st_size
                max_size = ALLOWED_LARGE_FILES.get(rel_str, MAX_FILE_SIZE_BYTES)
                if size > max_size:
                    violations.append(
                        f"File exceeds limit ({size / (1024 * 1024):.2f} MB > {max_size / (1024 * 1024):.2f} MB): {rel}"
                    )
            except OSError:
                pass

    assert not violations, (
        f"Hygiene violations found ({len(violations)}):\n" + "\n".join(violations[:20])
    )
