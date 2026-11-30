import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.incremental_config import INCREMENTAL_K, PROTOCOL_NAME
from scripts.common.incremental_stage import (
    incremental_stage_output,
    resolve_incremental_stage,
)
from scripts.common.io_utils import read_json, write_json
from scripts.common.paths import DATASET_NAMES, incremental_root


CRITERIA = (
    "Comprehensiveness",
    "Diversity",
    "Empowerment",
    "Overall Winner",
)


def main():
    parser = argparse.ArgumentParser(
        description="Combine all incremental-stage Naive-vs-Hybrid metrics"
    )
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--k", type=int, default=INCREMENTAL_K)
    parser.add_argument("--protocol", default=PROTOCOL_NAME)
    args = parser.parse_args()

    root = incremental_root(args.dataset, args.k, args.protocol)
    split_manifest = read_json(root / "protocol" / "split_manifest.json")
    rows = []
    for batch in range(len(split_manifest["batch_ratios"]) + 1):
        stage = resolve_incremental_stage(
            args.dataset, args.k, args.protocol, batch
        )
        metrics_path = incremental_stage_output(stage) / "evaluation" / "metrics.json"
        metrics = read_json(metrics_path)
        row = {
            "stage": stage.label,
            "batch": batch,
            "cumulative_percentage": stage.cumulative_percentage,
            "completed": metrics["completed"],
            "expected": metrics["expected"],
        }
        for criterion in CRITERIA:
            row[criterion] = metrics["metrics"][criterion]["percentage"]
        rows.append(row)

    output_root = root / "stage-evaluations"
    write_json(
        output_root / "metrics.json",
        {
            "dataset": args.dataset,
            "k": args.k,
            "protocol": args.protocol,
            "baseline": "naive",
            "candidate": "hybrid",
            "stages": rows,
        },
    )
    with (output_root / "metrics.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
