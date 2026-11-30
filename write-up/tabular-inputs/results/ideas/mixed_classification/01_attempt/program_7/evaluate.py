"""Evaluate histgradientboostingtree on the mixed_classification candidate records."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from replay import run_program


if __name__ == "__main__":
    run_program(__file__, "mixed_classification", "histgradientboostingtree")
