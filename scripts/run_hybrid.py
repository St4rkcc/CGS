import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.incremental_config import PROTOCOL_NAME
from configs.report_structure_config import REPORT_STRUCTURES
from scripts.common.artifacts import parameter_snapshot, require_kg, write_manifest
from scripts.common.incremental_stage import (
    incremental_stage_output,
    incremental_stage_queries_path,
    load_incremental_stage_queries,
    resolve_incremental_stage,
    validate_incremental_stage_knowledge,
)
from scripts.common.io_utils import load_queries, write_json
from scripts.common.paths import (
    DATASET_NAMES,
    incremental_root,
    k_experiment_root,
    report_experiment_root,
)
from scripts.common.runtime import create_rag, run_queries


def resolve_paths(args):
    if args.experiment == "k":
        root = k_experiment_root(args.dataset, args.k)
        return root / "knowledge", root / "hybrid" / "answers.json", root / "hybrid"
    if args.experiment == "report":
        root = report_experiment_root(args.dataset, args.k, args.structure)
        return root / "knowledge", root / "hybrid" / "answers.json", root / "hybrid"
    root = incremental_root(args.dataset, args.k, args.protocol)
    if args.experiment == "incremental-stage":
        stage = resolve_incremental_stage(
            args.dataset, args.k, args.protocol, args.batch
        )
        output_dir = incremental_stage_output(stage) / args.mode
        return (
            root / "incremental" / "knowledge",
            output_dir / "answers.json",
            output_dir,
        )
    if args.experiment == "incremental":
        return (
            root / "incremental" / "knowledge",
            root / "incremental" / "final_answers.json",
            root / "incremental",
        )
    reference = root / "full-rebuild" / "reference.json"
    if reference.exists():
        payload = json.loads(reference.read_text(encoding="utf-8"))
        knowledge = Path(payload["knowledge_dir"])
    else:
        knowledge = root / "full-rebuild" / "knowledge"
    return (
        knowledge,
        root / "full-rebuild" / "final_answers.json",
        root / "full-rebuild",
    )


def main():
    parser = argparse.ArgumentParser(description="Run queries with original parameters")
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument(
        "--experiment",
        choices=("k", "report", "incremental", "incremental-stage", "full-rebuild"),
        required=True,
    )
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--structure", choices=REPORT_STRUCTURES, default="entity-relationship")
    parser.add_argument("--protocol", default=PROTOCOL_NAME)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--mode", choices=("naive", "hybrid"), default="hybrid")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.experiment == "incremental-stage" and args.batch is None:
        parser.error("--batch is required for incremental-stage")
    if args.experiment != "incremental-stage" and args.mode != "hybrid":
        parser.error("--mode naive is only supported for incremental-stage")
    knowledge_dir, answers_path, output_dir = resolve_paths(args)
    if args.experiment == "incremental-stage" and not args.dry_run:
        run_metrics_path = output_dir / "run_metrics.json"
        if answers_path.exists() and run_metrics_path.exists():
            existing_metrics = json.loads(run_metrics_path.read_text(encoding="utf-8"))
            if existing_metrics.get("completed") == existing_metrics.get("expected"):
                print(
                    "Incremental stage queries already complete; "
                    f"no API call made: {answers_path}"
                )
                return
        stage = resolve_incremental_stage(
            args.dataset, args.k, args.protocol, args.batch
        )
        knowledge_dir = validate_incremental_stage_knowledge(stage)
    require_kg(knowledge_dir)
    if args.experiment == "incremental-stage":
        stage = resolve_incremental_stage(
            args.dataset, args.k, args.protocol, args.batch
        )
        queries = (
            [""] * 125
            if args.dry_run and not incremental_stage_queries_path(stage).exists()
            else load_incremental_stage_queries(stage)
        )
    else:
        queries = load_queries(args.dataset)
    if args.dry_run:
        print(
            f"dataset={args.dataset} experiment={args.experiment} mode={args.mode} "
            f"queries={len(queries)} k={args.k} structure={args.structure} "
            f"knowledge={knowledge_dir} output={answers_path}"
        )
        return
    rag = create_rag(knowledge_dir, args.k, args.structure)
    metrics = run_queries(
        rag, queries, args.mode, answers_path, output_dir / "errors.jsonl"
    )
    write_json(output_dir / "run_metrics.json", metrics)
    write_manifest(
        output_dir / "query_manifest.json",
        experiment=args.experiment,
        dataset=args.dataset,
        parameters=parameter_snapshot(args.k, args.structure, args.mode),
        metrics=metrics,
    )
    if metrics["completed"] != metrics["expected"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
