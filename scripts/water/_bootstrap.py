"""Repository root, and make ``scripts.*`` importable from CLI runs and Snakemake copies."""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
