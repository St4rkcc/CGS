import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.experiment_config import BASE_BUILD_K
from scripts.common.artifacts import parameter_snapshot, require_kg, write_manifest
from scripts.common.io_utils import load_queries, write_json
from scripts.common.paths import DATASET_NAMES, base_kg, base_root
from scripts.common.runtime import create_rag, run_queries


def main():
    parser = argparse.ArgumentParser(description="Generate the fixed NaiveRAG baseline")
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    knowledge_dir = require_kg(base_kg(args.dataset))
    output_dir = base_root(args.dataset) / "naive"
    queries = load_queries(args.dataset)
    if args.dry_run:
        print(
            f"dataset={args.dataset} mode=naive queries={len(queries)} "
            f"knowledge={knowledge_dir} output={output_dir}"
        )
        return
    answers_path = output_dir / "answers.json"
    if answers_path.exists():
        print(f"Naive answers already exist; resume check will be used: {answers_path}")
    rag = create_rag(knowledge_dir, BASE_BUILD_K)
    metrics = run_queries(
        rag, queries, "naive", answers_path, output_dir / "errors.jsonl"
    )
    write_json(output_dir / "run_metrics.json", metrics)
    write_manifest(
        output_dir / "manifest.json",
        experiment="naive",
        dataset=args.dataset,
        parameters=parameter_snapshot(BASE_BUILD_K, "entity-relationship", "naive"),
        metrics=metrics,
    )
    if metrics["completed"] != metrics["expected"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
