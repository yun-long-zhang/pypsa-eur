"""Locate this repository from CLI, imported modules and Snakemake copies."""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
STUDY = REPO / "results analysis for water resources study"
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
