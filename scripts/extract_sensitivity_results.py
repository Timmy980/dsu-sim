"""Extract aggregate_result.json from all sensitivity result directories into a CSV."""

import csv
import json
import os
import sys

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "sensitivity")
OUTPUT_CSV = os.path.join(os.path.dirname(__file__), "..", "results", "sensitivity_results.csv")

ARRAY_FIELDS = {
    "latency_ci95": ("latency_ci95_lo", "latency_ci95_hi"),
    "unavail_ci95": ("unavail_ci95_lo", "unavail_ci95_hi"),
    "miss_rate_ci95": ("miss_rate_ci95_lo", "miss_rate_ci95_hi"),
}

COLUMNS = [
    "id",
    "experiment_id",
    "strategy",
    "load",
    "n_trials",
    "latency_mean_ms",
    "latency_std_ms",
    "latency_ci95_lo",
    "latency_ci95_hi",
    "latency_p5_ms",
    "latency_p95_ms",
    "unavail_mean_ms",
    "unavail_ci95_lo",
    "unavail_ci95_hi",
    "miss_rate_mean",
    "miss_rate_ci95_lo",
    "miss_rate_ci95_hi",
    "css_score",
    "rta_predicted_unsafe",
    "sim_observed_unsafe",
    "update_aborted_rate",
    "control_violation_rate",
    "monitor_coverage_deadline",
    "monitor_coverage_cv",
]


def flatten(data: dict) -> dict:
    row = {}
    for key, value in data.items():
        if key in ARRAY_FIELDS:
            lo_col, hi_col = ARRAY_FIELDS[key]
            row[lo_col] = value[0]
            row[hi_col] = value[1]
        else:
            row[key] = value
    return row


def main():
    results_dir = os.path.normpath(RESULTS_DIR)
    if not os.path.isdir(results_dir):
        print(f"Error: results directory not found: {results_dir}", file=sys.stderr)
        sys.exit(1)

    rows = []
    skipped = []

    for entry in sorted(os.listdir(results_dir)):
        entry_path = os.path.join(results_dir, entry)
        if not os.path.isdir(entry_path):
            continue

        json_path = os.path.join(entry_path, "aggregate_result.json")
        if not os.path.isfile(json_path):
            skipped.append(entry)
            continue

        experiment_id = entry.split("_")[0]

        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)

        row = flatten(data)
        row["id"] = experiment_id
        rows.append(row)

    output_path = os.path.normpath(OUTPUT_CSV)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {output_path}")
    if skipped:
        print(f"Skipped {len(skipped)} directories (no aggregate_result.json): {', '.join(skipped)}")


if __name__ == "__main__":
    main()
