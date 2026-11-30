import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.report_structure_config import REPORT_STRUCTURE_K, REPORT_STRUCTURES
from scripts.common.orchestrator import run_script
from scripts.common.paths import DATASET_NAMES


def main():
    parser = argparse.ArgumentParser(description="Run community-report structure ablations")
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--k", type=int, default=REPORT_STRUCTURE_K)
    parser.add_argument("--structures", nargs="+", choices=REPORT_STRUCTURES, default=REPORT_STRUCTURES)
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for structure in args.structures:
        common = ["--dataset", args.dataset, "--k", str(args.k), "--structure", structure]
        run_script("build_communities.py", [*common, "--experiment", "report"], args.dry_run)
        run_script("run_hybrid.py", [*common, "--experiment", "report"], args.dry_run)
        if not args.skip_evaluation:
            run_script("evaluate.py", [*common, "--experiment", "report"], args.dry_run)


if __name__ == "__main__":
    main()
