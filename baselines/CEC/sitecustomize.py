"""Ensure CEC entrypoints always import the in-repo packages first."""

from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
repo_root_str = str(REPO_ROOT)

if repo_root_str not in sys.path:
    sys.path.insert(0, repo_root_str)
