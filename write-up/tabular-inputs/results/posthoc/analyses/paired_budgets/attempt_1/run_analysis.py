"""Compute paired score differences for two search budgets using existing measurements."""
import argparse
import csv
from pathlib import Path


def write_contrasts(source, destination):
    pairs = {}
    with source.open(encoding="utf8", newline="") as handle:
        for row in csv.DictReader(handle):
            budget = int(row["budget"])
            if budget in (1, 30):
                key = (row["task"], row["dataset_id"], row["variant_id"])
                scores = pairs.setdefault(key, {})
                if budget in scores:
                    raise ValueError(f"Duplicate dataset/estimator/budget: {key}, {budget}")
                scores[budget] = float(row["normalized_test"])
    with destination.open("w", encoding="utf8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["task", "dataset_id", "variant_id", "mean_b1", "mean_b30", "difference_b30_minus_b1"])
        for key, scores in sorted(pairs.items()):
            if set(scores) == {1, 30}:
                writer.writerow([*key, scores[1], scores[30], scores[30] - scores[1]])


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=directory.parents[3] / "tables/dataset_scores.csv")
    parser.add_argument("--output", type=Path, default=directory / "paired_scores.csv")
    args = parser.parse_args()
    write_contrasts(args.scores, args.output)
