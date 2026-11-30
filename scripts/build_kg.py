import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.dataset_config import DATASETS
from configs.experiment_config import BASE_BUILD_K
from scripts.common.artifacts import (
    GRAPH_FILENAME,
    graph_metrics,
    parameter_snapshot,
    write_manifest,
)
from scripts.common.io_utils import load_documents, sha256_file, unique_documents, write_json
from scripts.common.paths import DATASET_NAMES, base_kg, base_root
from scripts.common.runtime import create_rag, insert_with_retries


def main():
    parser = argparse.ArgumentParser(description="Build the fixed full-dataset KG once")
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--k", type=int, default=BASE_BUILD_K)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    knowledge_dir = base_kg(args.dataset)
    graph_path = knowledge_dir / GRAPH_FILENAME
    manifest_path = base_root(args.dataset) / "manifest.json"
    documents, duplicate_documents = unique_documents(load_documents(args.dataset))
    if args.dry_run:
        print(
            f"dataset={args.dataset} documents={len(documents)} "
            f"duplicates={duplicate_documents} k={args.k} output={knowledge_dir}"
        )
        return
    if manifest_path.exists() and graph_path.exists():
        print(f"Fixed KG already exists; no API call made: {graph_path}")
        return
    if graph_path.exists():
        incomplete_metrics = graph_metrics(knowledge_dir)
        if incomplete_metrics["nodes"] == 0 and incomplete_metrics["edges"] == 0:
            graph_path.unlink()
            print(
                "Resuming an incomplete base build: removed the empty graph "
                f"placeholder and retained the API cache in {knowledge_dir}"
            )
        else:
            raise RuntimeError(
                f"Incomplete base build detected (non-empty graph without manifest): "
                f"{knowledge_dir}. Inspect or move this directory before retrying."
            )

    rag = create_rag(knowledge_dir, args.k)
    elapsed = insert_with_retries(rag, documents)
    metrics = {
        "elapsed_seconds": elapsed,
        "input_documents": len(documents),
        "duplicate_documents_filtered": duplicate_documents,
        **graph_metrics(knowledge_dir),
    }
    write_json(base_root(args.dataset) / "build_metrics.json", metrics)
    write_manifest(
        manifest_path,
        experiment="base-kg",
        dataset=args.dataset,
        documents_sha256=sha256_file(DATASETS[args.dataset]["documents"]),
        parameters=parameter_snapshot(args.k, "entity-relationship"),
        metrics=metrics,
    )
    print(f"Fixed KG built: {knowledge_dir}")


if __name__ == "__main__":
    main()
