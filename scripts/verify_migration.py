import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common.io_utils import load_queries, sha256_file
from scripts.common.paths import DATASET_NAMES


def main():
    parser = argparse.ArgumentParser(description="Verify migrated code/data fingerprints")
    parser.parse_args()
    manifest = json.loads(
        (PROJECT_ROOT / "migration_manifest.json").read_text(encoding="utf-8")
    )
    failures = []
    for relative, expected in manifest["core_files"].items():
        actual = sha256_file(PROJECT_ROOT / relative).upper()
        if actual != expected:
            failures.append(f"{relative}: expected {expected}, got {actual}")
    for dataset in DATASET_NAMES:
        for name, filename in (("documents", "documents.json"), ("queries", "queries.txt")):
            actual = sha256_file(PROJECT_ROOT / "data" / dataset / filename).upper()
            expected = manifest["datasets"][dataset][name]
            if actual != expected:
                failures.append(
                    f"data/{dataset}/{filename}: expected {expected}, got {actual}"
                )
        if len(load_queries(dataset)) != 125:
            failures.append(f"{dataset}: expected 125 parsed queries")
    if failures:
        print("Migration verification failed:")
        for failure in failures:
            print(f"- {failure}")
        raise SystemExit(1)
    print("Migration verification passed: core files and datasets are unchanged.")


if __name__ == "__main__":
    main()
