"""Build the method's unfitted estimator or neural network using one archived example."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "implementations"))
from build_model import build_model


def create_model(n_numeric, category_sizes=(), categorical_indicator=None):
    method = json.loads((HERE / "method.json").read_bytes())
    return build_model(method, n_numeric, category_sizes, categorical_indicator)
