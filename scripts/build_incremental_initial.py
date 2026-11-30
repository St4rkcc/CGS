import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.incremental_config import INCREMENTAL_K, PROTOCOL_NAME
from scripts.common.artifacts import GRAPH_FILENAME, graph_metrics, parameter_snapshot, write_manifest
from scripts.common.io_utils import document_id, load_documents, read_json, write_json
from scripts.common.paths import DATASET_NAMES, incremental_root
from scripts.common.runtime import create_rag, insert_with_retries


def select_documents(dataset: str, ids: list[str]) -> list[str]:
    by_id = {document_id(document): document for document in load_documents(dataset)}
    missing = [doc_id for doc_id in ids if doc_id not in by_id]
    if missing:
        raise ValueError(f"Protocol contains {len(missing)} unknown document IDs")
    return [by_id[doc_id] for doc_id in ids]


def main():
    parser = argparse.ArgumentParser(description="Build the initial incremental KG")
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--k", type=int, default=INCREMENTAL_K)
    parser.add_argument("--protocol", default=PROTOCOL_NAME)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = incremental_root(args.dataset, args.k, args.protocol)
    ids_path = root / "protocol" / "initial_doc_ids.json"
    ids = read_json(ids_path)
    documents = select_documents(args.dataset, ids)
    knowledge_dir = root / "incremental" / "knowledge"
    metrics_path = root / "incremental" / "initial_metrics.json"
    if args.dry_run:
        print(
            f"dataset={args.dataset} initial_documents={len(documents)} k={args.k} "
            f"knowledge={knowledge_dir}"
        )
        return
    if metrics_path.exists() and (knowledge_dir / GRAPH_FILENAME).exists():
        print(f"Incremental initial KG already exists; no API call made: {knowledge_dir}")
        return
    if (knowledge_dir / GRAPH_FILENAME).exists():
        raise RuntimeError(
            f"Incomplete initial build detected: {knowledge_dir}. "
            "Inspect or move this directory before retrying."
        )

    rag = create_rag(knowledge_dir, args.k)
    elapsed = insert_with_retries(rag, documents)
    metrics = {
        "stage": "initial",
        "documents": len(documents),
        "elapsed_seconds": elapsed,
        **graph_metrics(knowledge_dir),
    }
    output_root = root / "incremental"
    write_json(metrics_path, metrics)
    write_manifest(
        output_root / "manifest.json",
        experiment="incremental",
        dataset=args.dataset,
        protocol=args.protocol,
        parameters=parameter_snapshot(args.k, "entity-relationship"),
    )
    print(f"Incremental initial KG built: {knowledge_dir}")


if __name__ == "__main__":
    main()
