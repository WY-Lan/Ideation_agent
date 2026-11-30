"""Re-evaluate a named estimator from its measured candidates and fixed search orders."""
import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean


BUDGETS = (1, 10, 30, 100, 200, 400)
ORDERS = range(1, 16)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(path):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


class Experiment:
    """Load one task/method, or the whole archive for batch evaluation."""

    def __init__(self, directory, keep=None):
        self.coverage = defaultdict(dict)
        self.candidates = defaultdict(lambda: defaultdict(dict))
        self.orders = defaultdict(dict)
        self.selected = defaultdict(dict)
        self.expected = defaultdict(dict)

        for row in read_rows(directory / "coverage.csv"):
            key = (row["task"], row["variant_id"])
            ds = row["dataset_id"]
            entry = (int(row["valid_defaults"]), int(row["valid_random"]),
                     float(row["norm_lower"]), float(row["norm_upper"]))
            require(ds not in self.coverage[key], f"Duplicate coverage: {key}, {ds}")
            self.coverage[key][ds] = entry

        def records(name):
            for row in read_rows(directory / name):
                key = (row["task"], row["variant_id"])
                if keep is None or key == keep:
                    yield key, row["dataset_id"], row

        for key, ds, row in records("candidates.csv.gz"):
            pool = self.candidates[key][ds]
            cid = int(row["candidate_id"])
            require(cid not in pool, f"Duplicate candidate: {key}, {ds}, {cid}")
            val, test = float(row["validation"]), float(row["test"])
            require(math.isfinite(val) and math.isfinite(test), f"Nonfinite score: {key}, {ds}, {cid}")
            pool[cid] = (row["configuration_type"], val, test)
        for key, ds, row in records("order_prefixes.csv.gz"):
            idx = (ds, int(row["search_order"]))
            require(idx not in self.orders[key], f"Duplicate search order: {key}, {idx}")
            self.orders[key][idx] = tuple(map(int, row["candidate_ids"].split()))
        for key, ds, row in records("selected.csv.gz"):
            idx = (ds, int(row["search_order"]), int(row["budget"]))
            require(idx not in self.selected[key], f"Duplicate selected entry: {key}, {idx}")
            self.selected[key][idx] = int(row["candidate_id"])
        for key, ds, row in records("dataset_scores.csv"):
            idx = (ds, int(row["budget"]))
            require(idx not in self.expected[key], f"Duplicate dataset score: {key}, {idx}")
            self.expected[key][idx] = (float(row["raw_test"]), float(row["normalized_test"]))

    def replay(self, task, variant):
        key = (task, variant)
        spans = self.coverage[key]
        require(bool(spans), f"Missing coverage: {key}")
        panel = [rows for (group, _), rows in self.coverage.items() if group == task]
        require(all(rows.keys() == spans.keys() for rows in panel), "Inconsistent dataset universe")
        # Every method needs one default and budget - 1 usable random candidates.
        capacity = {ds: min(1 + rows[ds][1] if rows[ds][0] else 0 for rows in panel) for ds in spans}
        expected_orders = {(ds, order) for ds, (n, _, _, _) in spans.items() if n for order in ORDERS}
        require(self.orders[key].keys() == expected_orders, f"Missing/unexpected orders: {key}")
        selected = {}
        scores = defaultdict(dict)
        datasets = defaultdict(dict)
        for ds, (defaults, random, lower, upper) in spans.items():
            pool = self.candidates[key].get(ds, {})
            counts = Counter(v[0] for v in pool.values())
            require(counts == Counter(default=defaults, random=random), f"Candidate coverage mismatch: {key}, {ds}")
            require(upper > lower, f"Invalid normalization range: {key}, {ds}")
            if defaults == 0:
                continue
            for order in ORDERS:
                ids = self.orders[key][ds, order]
                require(len(ids) == min(BUDGETS[-1], random + 1) and len(set(ids)) == len(ids),
                        f"Invalid without-replacement ordering: {key}, {ds}, {order}")
                require(pool[ids[0]][0] == "default" and all(pool[i][0] == "random" for i in ids[1:]),
                        f"Invalid default/random prefix: {key}, {ds}, {order}")
                for budget in BUDGETS:
                    if capacity[ds] < budget:
                        break
                    # max keeps the first matching element on a validation-score tie.
                    winner = max(ids[:budget], key=lambda i: pool[i][1])
                    selected[ds, order, budget] = winner
                    raw = pool[winner][2]
                    norm = (raw - lower) / (upper - lower)
                    if task.endswith("regression"):
                        norm = max(0.0, norm)
                    datasets[ds, budget][order] = (raw, norm)
                    scores[budget, order][ds] = norm

        require(selected == self.selected[key], f"Validation-selected candidates differ: {key}")
        require(datasets.keys() == self.expected[key].keys(), f"Dataset/budget records differ: {key}")
        for idx, observations in datasets.items():
            require(observations.keys() == set(ORDERS), f"Incomplete search repetitions: {key}, {idx}")
            raw, norm = zip(*observations.values())
            require(all(math.isclose(measured, saved, rel_tol=1e-12, abs_tol=1e-12)
                        for measured, saved in zip((fmean(raw), fmean(norm)), self.expected[key][idx])),
                    f"Stored dataset scores differ: {key}, {idx}")

        summaries = []
        for budget in BUDGETS:
            eligible = {ds for ds, count in capacity.items() if count >= budget}
            search_means = []
            for order in ORDERS:
                by_ds = scores[budget, order]
                require(eligible and by_ds.keys() == eligible, f"Incorrect common coverage: {key}, {budget}")
                search_means.append(fmean(by_ds.values()))
            raw_mean = fmean(fmean(raw for raw, _ in datasets[ds, budget].values()) for ds in sorted(eligible))
            summaries.append(dict(task=task, variant_id=variant, budget=budget, matched_datasets=len(eligible),
                                  search_orders=len(ORDERS), mean_raw_test=raw_mean,
                                  mean_normalized_test=fmean(search_means), min_order_mean=min(search_means),
                                  max_order_mean=max(search_means)))
        primary = next(row for row in summaries if row["budget"] == 30)
        metrics = dict(combined_score=primary["mean_normalized_test"], task=task, estimator=variant,
                       primary_metric="mean_normalized_test", mean_raw_test=primary["mean_raw_test"],
                       search_budget=primary["budget"], matched_datasets=primary["matched_datasets"],
                       search_orders=primary["search_orders"])
        checks = dict(scope="Archived-candidate evaluation replay", task=task, estimator=variant,
                      candidates_checked=sum(len(rows) for rows in self.candidates[key].values()),
                      checked_search_orders=len(expected_orders), checked_selections=len(selected),
                      checked_dataset_budget_means=len(datasets),
                      checks=["candidate coverage and finite scores", "default-first unique configuration order",
                              "validation-selected candidate identifier and tie handling",
                              "normalized and raw dataset means", "common eligible datasets at every budget"])
        return {"metrics.json": metrics, "correct.json": {"correct": True}, "replay_checks.json": checks}, summaries


def run_program(source, task, variant):
    folder = Path(source).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=folder.parents[3] / "tables")
    parser.add_argument("--check", action="store_true", help="Also compare to the adjacent frozen JSON outputs")
    args = parser.parse_args()
    artifacts, _ = Experiment(args.tables, (task, variant)).replay(task, variant)
    if args.check:
        for name, payload in artifacts.items():
            require(json.loads((folder / name).read_text(encoding="utf-8")) == payload, f"Different frozen {name}")
    print(json.dumps(artifacts, indent=2, allow_nan=False))
