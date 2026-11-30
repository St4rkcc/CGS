import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.incremental_config import INCREMENTAL_K, PROTOCOL_NAME
from scripts.common.artifacts import GRAPH_FILENAME, graph_metrics, parameter_snapshot, require_kg, write_manifest
from scripts.common.io_utils import load_documents, read_json, unique_documents, write_json
from scripts.common.paths import DATASET_NAMES, incremental_root, k_experiment_root
from scripts.common.runtime import create_rag, insert_with_retries


RECOVERABLE_FILES = (
    "kv_store_llm_response_cache.json",
    "vdb_chunks.json",
)


def recover_incomplete_knowledge(root: Path, knowledge_dir: Path) -> Path:
    """Archive an inconsistent partial graph and retain safe expensive caches."""
    attempts_root = root / "incomplete-attempts"
    attempts_root.mkdir(parents=True, exist_ok=True)
    attempt_number = 1
    while (attempts_root / f"attempt-{attempt_number:03d}").exists():
        attempt_number += 1
    archived = attempts_root / f"attempt-{attempt_number:03d}"
    knowledge_dir.replace(archived)
    knowledge_dir.mkdir(parents=True)
    reused = []
    for name in RECOVERABLE_FILES:
        source = archived / name
        if source.exists():
            shutil.copy2(source, knowledge_dir / name)
            reused.append(name)
    write_json(
        archived / "recovery.json",
        {
            "reason": "full rebuild ended before its manifest was committed",
            "archived_from": str(knowledge_dir.resolve()),
            "reused_files": reused,
        },
    )
    print(
        f"Archived inconsistent partial rebuild to {archived}; "
        f"reusing {', '.join(reused) if reused else 'no cache files'}"
    )
    return archived


def main():
    parser = argparse.ArgumentParser(description="Create or reference the final 100% full rebuild")
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--k", type=int, default=INCREMENTAL_K)
    parser.add_argument("--protocol", default=PROTOCOL_NAME)
    parser.add_argument("--reuse-k-experiment", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = incremental_root(args.dataset, args.k, args.protocol) / "full-rebuild"
    if args.reuse_k_experiment:
        source_root = k_experiment_root(args.dataset, args.k)
        knowledge_dir = require_kg(source_root / "knowledge")
        source_manifest = source_root / "manifest.json"
        if not source_manifest.exists():
            raise FileNotFoundError(f"Missing k-experiment manifest: {source_manifest}")
        manifest = read_json(source_manifest)
        expected = parameter_snapshot(args.k, "entity-relationship")
        checks = {
            "dataset": (manifest.get("dataset"), args.dataset),
            "k": (manifest.get("parameters", {}).get("k"), args.k),
            "community_report_content": (
                manifest.get("parameters", {}).get("community_report_content"),
                "entity-relationship",
            ),
            "prompt_sha256": (
                manifest.get("parameters", {}).get("prompt_sha256"),
                expected["prompt_sha256"],
            ),
        }
        mismatches = {
            key: values for key, values in checks.items() if values[0] != values[1]
        }
        if mismatches:
            raise ValueError(f"k-experiment cannot be reused: {mismatches}")
        payload = {
            "type": "reused-k-experiment",
            "knowledge_dir": str(knowledge_dir.resolve()),
            "manifest": str(source_manifest.resolve()),
            "efficiency_metrics_available": False,
        }
        if args.dry_run:
            print(payload)
            return
        write_json(root / "reference.json", payload)
        print(f"Full rebuild reference created: {root / 'reference.json'}")
        return

    documents, duplicates = unique_documents(load_documents(args.dataset))
    knowledge_dir = root / "knowledge"
    manifest_path = root / "manifest.json"
    if args.dry_run:
        print(
            f"dataset={args.dataset} full_documents={len(documents)} k={args.k} "
            f"knowledge={knowledge_dir}"
        )
        return
    if manifest_path.exists() and (knowledge_dir / GRAPH_FILENAME).exists():
        print(f"Full rebuild already exists; no API call made: {knowledge_dir}")
        return
    if knowledge_dir.exists() and any(knowledge_dir.iterdir()):
        # A graph written before full_docs/text_chunks commit is not a valid
        # checkpoint: merging all chunks into it again would double relation
        # weights. Restart that merge cleanly while preserving the costly LLM
        # response cache and immutable content-addressed chunk vectors.
        recover_incomplete_knowledge(root, knowledge_dir)
    rag = create_rag(knowledge_dir, args.k)
    elapsed = insert_with_retries(rag, documents)
    metrics = {
        "elapsed_seconds": elapsed,
        "documents": len(documents),
        "duplicate_documents_filtered": duplicates,
        **graph_metrics(knowledge_dir),
    }
    write_json(root / "rebuild_metrics.json", metrics)
    write_manifest(
        manifest_path,
        experiment="incremental-full-rebuild",
        dataset=args.dataset,
        protocol=args.protocol,
        parameters=parameter_snapshot(args.k, "entity-relationship"),
        metrics=metrics,
    )
    print(f"Full rebuild complete: {knowledge_dir}")


if __name__ == "__main__":
    main()
