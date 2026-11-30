import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.incremental_config import BATCH_RATIOS, INCREMENTAL_K, PROTOCOL_NAME
from scripts.common.orchestrator import run_script
from scripts.common.paths import DATASET_NAMES


def main():
    parser = argparse.ArgumentParser(
        description="Run the configured incremental-update experiment"
    )
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--k", type=int, default=INCREMENTAL_K)
    parser.add_argument("--protocol", default=PROTOCOL_NAME)
    parser.add_argument("--reuse-k-experiment", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    common = ["--dataset", args.dataset, "--k", str(args.k), "--protocol", args.protocol]
    run_script("prepare_incremental_split.py", common, args.dry_run)
    run_script("build_incremental_initial.py", common, args.dry_run)

    def run_stage_evaluation(batch_index: int):
        stage_common = [
            *common,
            "--batch",
            str(batch_index),
        ]
        stage_args = [*stage_common, "--experiment", "incremental-stage"]
        run_script(
            "generate_incremental_stage_queries.py", stage_common, args.dry_run
        )
        run_script("run_hybrid.py", [*stage_args, "--mode", "naive"], args.dry_run)
        run_script("run_hybrid.py", [*stage_args, "--mode", "hybrid"], args.dry_run)
        if not args.skip_evaluation:
            run_script("evaluate.py", stage_args, args.dry_run)

    run_stage_evaluation(0)
    for batch_index in range(1, len(BATCH_RATIOS) + 1):
        run_script(
            "run_incremental_update.py",
            [*common, "--batch", str(batch_index)],
            args.dry_run,
        )
        run_stage_evaluation(batch_index)

    # Keep the original fixed-full-query final comparison as a separate result.
    run_script("run_hybrid.py", [*common, "--experiment", "incremental"], args.dry_run)
    if not args.skip_evaluation:
        run_script("summarize_incremental_stages.py", common, args.dry_run)
    rebuild_args = list(common)
    if args.reuse_k_experiment:
        rebuild_args.append("--reuse-k-experiment")
    run_script("run_full_rebuild.py", rebuild_args, args.dry_run)
    run_script("run_hybrid.py", [*common, "--experiment", "full-rebuild"], args.dry_run)
    run_script("evaluate_incremental.py", common, args.dry_run)
    if not args.skip_evaluation:
        run_script("evaluate.py", [*common, "--experiment", "incremental"], args.dry_run)


if __name__ == "__main__":
    main()
