import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common.orchestrator import run_script
from scripts.common.paths import DATASET_NAMES


def main():
    parser = argparse.ArgumentParser(description="Run one community-count experiment")
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    common = ["--dataset", args.dataset, "--k", str(args.k)]
    run_script(
        "build_communities.py",
        [*common, "--experiment", "k", "--structure", "entity-relationship"],
        args.dry_run,
    )
    run_script("run_hybrid.py", [*common, "--experiment", "k"], args.dry_run)
    if not args.skip_evaluation:
        run_script("evaluate.py", [*common, "--experiment", "k"], args.dry_run)


if __name__ == "__main__":
    main()
