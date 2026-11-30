import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.k_experiment_config import K_VALUES
from configs.incremental_config import INCREMENTAL_K
from configs.report_structure_config import REPORT_STRUCTURE_K
from scripts.common.orchestrator import run_script
from scripts.common.paths import DATASET_NAMES


def main():
    parser = argparse.ArgumentParser(description="Run the complete CGSRAG experiment pipeline")
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=("k", "report", "incremental"),
        default=("k", "report", "incremental"),
    )
    parser.add_argument("--k-values", type=int, nargs="+", default=K_VALUES)
    parser.add_argument("--report-k", type=int, default=REPORT_STRUCTURE_K)
    parser.add_argument("--incremental-k", type=int, default=INCREMENTAL_K)
    parser.add_argument("--reuse-k-for-incremental", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    dataset_args = ["--dataset", args.dataset]
    run_script("build_kg.py", dataset_args, args.dry_run)
    run_script("run_naive.py", dataset_args, args.dry_run)
    if "k" in args.experiments:
        for k in args.k_values:
            experiment_args = [*dataset_args, "--k", str(k)]
            if args.skip_evaluation:
                experiment_args.append("--skip-evaluation")
            run_script("run_k_experiment.py", experiment_args, args.dry_run)
    if "report" in args.experiments:
        experiment_args = [*dataset_args, "--k", str(args.report_k)]
        if args.skip_evaluation:
            experiment_args.append("--skip-evaluation")
        run_script("run_report_structure_experiment.py", experiment_args, args.dry_run)
    if "incremental" in args.experiments:
        experiment_args = [*dataset_args, "--k", str(args.incremental_k)]
        if args.reuse_k_for_incremental:
            experiment_args.append("--reuse-k-experiment")
        if args.skip_evaluation:
            experiment_args.append("--skip-evaluation")
        run_script("run_incremental_pipeline.py", experiment_args, args.dry_run)


if __name__ == "__main__":
    main()
