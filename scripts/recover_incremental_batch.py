import argparse
import asyncio
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.incremental_config import INCREMENTAL_K, PROTOCOL_NAME
from lightrag import LightRAG
from lightrag.operate import chunking_by_token_size
from lightrag.utils import compute_mdhash_id
from scripts.build_incremental_initial import select_documents
from scripts.common.artifacts import graph_metrics
from scripts.common.incremental_stage import resolve_incremental_stage
from scripts.common.io_utils import read_json, write_json
from scripts.common.paths import DATASET_NAMES, incremental_root
from scripts.common.runtime import create_rag, rebuild_communities


def build_records(rag, documents: list[str]) -> tuple[dict, dict]:
    full_docs = {
        compute_mdhash_id(text.strip(), prefix="doc-"): {"content": text.strip()}
        for text in documents
    }
    text_chunks = {}
    for doc_id, document in full_docs.items():
        chunks = chunking_by_token_size(
            document["content"],
            overlap_token_size=rag.chunk_overlap_token_size,
            max_token_size=rag.chunk_token_size,
            tiktoken_model=rag.tiktoken_model_name,
        )
        for chunk in chunks:
            chunk_id = compute_mdhash_id(chunk["content"], prefix="chunk-")
            text_chunks[chunk_id] = {**chunk, "full_doc_id": doc_id}
    return full_docs, text_chunks


def load_vector_ids(path: Path) -> set[str]:
    return {item["__id__"] for item in read_json(path).get("data", [])}


def default_chunking_config():
    fields = LightRAG.__dataclass_fields__
    return SimpleNamespace(
        chunk_overlap_token_size=fields["chunk_overlap_token_size"].default,
        chunk_token_size=fields["chunk_token_size"].default,
        tiktoken_model_name=fields["tiktoken_model_name"].default,
    )


def validate_recovery_point(
    batch: int,
    batch_ids: set[str],
    full_docs: dict,
    text_chunks: dict,
    knowledge_dir: Path,
    output_root: Path,
) -> tuple[dict, dict]:
    status_path = output_root / f"update-{batch:03d}_status.json"
    metrics_path = output_root / f"update-{batch:03d}_metrics.json"
    previous_path = output_root / f"update-{batch - 1:03d}_metrics.json"
    if metrics_path.exists():
        raise RuntimeError(f"Batch {batch} metrics already exist: {metrics_path}")
    failed_status = read_json(status_path)
    if failed_status.get("status") != "failed":
        raise RuntimeError(
            f"Batch {batch} must be failed, found {failed_status.get('status')!r}"
        )
    if set(full_docs) != batch_ids:
        raise RuntimeError("Reconstructed document IDs do not match the protocol")

    committed_docs = read_json(knowledge_dir / "kv_store_full_docs.json")
    committed_chunks = read_json(knowledge_dir / "kv_store_text_chunks.json")
    reports = read_json(knowledge_dir / "kv_store_community_reports.json")
    if batch_ids & set(committed_docs):
        raise RuntimeError("Some failed-batch documents are already committed")
    if set(text_chunks) & set(committed_chunks):
        raise RuntimeError("Some failed-batch chunks are already committed")
    if reports:
        raise RuntimeError("Community reports must be empty at this recovery point")
    missing_vectors = set(text_chunks) - load_vector_ids(
        knowledge_dir / "vdb_chunks.json"
    )
    if missing_vectors:
        raise RuntimeError(
            f"Missing {len(missing_vectors)} failed-batch chunk vectors"
        )
    return failed_status, read_json(previous_path)


async def finish_batch(rag, full_docs: dict, text_chunks: dict) -> dict:
    schema = await rebuild_communities(rag)
    report_ids = await rag.community_reports.all_keys()
    if len(report_ids) != len(schema):
        raise RuntimeError(
            f"Community reports incomplete: {len(report_ids)}/{len(schema)}"
        )
    # Commit documents only after every community report succeeds. Do not call
    # rag.insert here: the failed run already merged entities and relationships.
    await rag.full_docs.upsert(full_docs)
    await rag.text_chunks.upsert(text_chunks)
    await rag._insert_done()
    return schema


def main():
    parser = argparse.ArgumentParser(
        description="Finish a batch that failed while rebuilding communities"
    )
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--k", type=int, default=INCREMENTAL_K)
    parser.add_argument("--protocol", default=PROTOCOL_NAME)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error("--batch must be greater than zero")

    root = incremental_root(args.dataset, args.k, args.protocol)
    output_root = root / "incremental"
    knowledge_dir = output_root / "knowledge"
    batch_ids = set(
        read_json(root / "protocol" / f"batch-{args.batch:03d}_doc_ids.json")
    )
    documents = select_documents(args.dataset, sorted(batch_ids))
    full_docs, text_chunks = build_records(default_chunking_config(), documents)
    failed_status, previous_metrics = validate_recovery_point(
        args.batch,
        batch_ids,
        full_docs,
        text_chunks,
        knowledge_dir,
        output_root,
    )
    previous_stage = resolve_incremental_stage(
        args.dataset, args.k, args.protocol, args.batch - 1
    )
    committed_ids = set(read_json(knowledge_dir / "kv_store_full_docs.json"))
    if committed_ids != set(previous_stage.expected_document_ids):
        raise RuntimeError(
            f"Expected {len(previous_stage.expected_document_ids)} committed "
            f"documents from batch {args.batch - 1}, found {len(committed_ids)}"
        )

    current = graph_metrics(knowledge_dir)
    print(
        f"Validated partial batch {args.batch}: documents={len(full_docs)}, "
        f"chunks={len(text_chunks)}, graph={current['nodes']} nodes/"
        f"{current['edges']} edges, reports=0"
    )
    if not args.execute:
        print("Dry run only; add --execute to back up and recover this batch.")
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = output_root / "recovery-backups" / (
        f"update-{args.batch:03d}-{stamp}"
    )
    backup_dir.mkdir(parents=True)
    shutil.copytree(knowledge_dir, backup_dir / "knowledge")
    status_path = output_root / f"update-{args.batch:03d}_status.json"
    shutil.copy2(status_path, backup_dir / status_path.name)
    recovery_path = output_root / f"update-{args.batch:03d}_recovery.json"
    write_json(
        recovery_path,
        {"status": "running", "batch": args.batch, "backup": str(backup_dir)},
    )

    rag = create_rag(knowledge_dir, args.k)
    started = time.perf_counter()
    try:
        schema = asyncio.run(finish_batch(rag, full_docs, text_chunks))
    except Exception as error:
        write_json(
            recovery_path,
            {
                "status": "failed",
                "batch": args.batch,
                "backup": str(backup_dir),
                "error": str(error),
            },
        )
        raise
    recovery_elapsed = time.perf_counter() - started

    final_stage = resolve_incremental_stage(
        args.dataset, args.k, args.protocol, args.batch
    )
    final_ids = set(read_json(knowledge_dir / "kv_store_full_docs.json"))
    if final_ids != set(final_stage.expected_document_ids):
        raise RuntimeError(
            f"Recovery committed {len(final_ids)} documents; "
            f"expected {len(final_stage.expected_document_ids)}"
        )
    failed_elapsed = max(
        0.0, status_path.stat().st_mtime - status_path.stat().st_ctime
    )
    write_json(
        output_root / f"update-{args.batch:03d}_metrics.json",
        {
            "stage": f"update-{args.batch:03d}",
            "documents": len(full_docs),
            "elapsed_seconds": failed_elapsed + recovery_elapsed,
            "before": previous_metrics["after"],
            "after": graph_metrics(knowledge_dir),
            "recovery": {
                "recovered_from_partial_insert": True,
                "failed_attempt_elapsed_seconds": failed_elapsed,
                "recovery_elapsed_seconds": recovery_elapsed,
                "community_reports": len(schema),
                "backup": str(backup_dir),
                "original_error": failed_status.get("error"),
            },
        },
    )
    write_json(
        status_path,
        {
            "status": "complete",
            "batch": args.batch,
            "documents": len(full_docs),
            "recovered": True,
        },
    )
    write_json(
        recovery_path,
        {
            "status": "complete",
            "batch": args.batch,
            "backup": str(backup_dir),
            "community_reports": len(schema),
        },
    )
    print(
        f"Recovered batch {args.batch}: reports={len(schema)}, "
        f"committed_documents={len(final_ids)}"
    )


if __name__ == "__main__":
    main()
