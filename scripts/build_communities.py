import argparse
import asyncio
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.report_structure_config import REPORT_STRUCTURES
from scripts.common.artifacts import (
    copy_knowledge,
    graph_metrics,
    parameter_snapshot,
    require_kg,
    write_manifest,
)
from scripts.common.io_utils import write_json
from scripts.common.paths import (
    DATASET_NAMES,
    base_kg,
    k_experiment_root,
    report_experiment_root,
)
from scripts.common.runtime import create_rag, rebuild_communities


def main():
    parser = argparse.ArgumentParser(
        description="Repartition the fixed KG and regenerate community reports"
    )
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument(
        "--structure", choices=REPORT_STRUCTURES, default="entity-relationship"
    )
    parser.add_argument("--experiment", choices=("k", "report"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_root = (
        k_experiment_root(args.dataset, args.k)
        if args.experiment == "k"
        else report_experiment_root(args.dataset, args.k, args.structure)
    )
    knowledge_dir = run_root / "knowledge"
    manifest_path = run_root / "manifest.json"
    if args.dry_run:
        require_kg(base_kg(args.dataset))
        print(
            f"dataset={args.dataset} experiment={args.experiment} k={args.k} "
            f"structure={args.structure} output={knowledge_dir}"
        )
        return
    if manifest_path.exists() and (knowledge_dir / "kv_store_community_reports.json").exists():
        print(f"Community experiment already complete; no API call made: {run_root}")
        return

    copy_knowledge(base_kg(args.dataset), knowledge_dir)
    rag = create_rag(knowledge_dir, args.k, args.structure)
    started = time.perf_counter()
    schema = asyncio.run(rebuild_communities(rag))
    elapsed = time.perf_counter() - started
    community_dir = run_root / "community"
    write_json(community_dir / "partitions.json", schema)
    metrics = {
        "elapsed_seconds": elapsed,
        "requested_k": args.k,
        "reported_communities": len(schema),
        **graph_metrics(knowledge_dir),
    }
    write_json(community_dir / "community_metrics.json", metrics)
    write_manifest(
        manifest_path,
        experiment=args.experiment,
        dataset=args.dataset,
        parameters=parameter_snapshot(args.k, args.structure),
        base_kg=str(base_kg(args.dataset)),
        metrics=metrics,
    )
    print(f"Community experiment built: {run_root}")


if __name__ == "__main__":
    main()
