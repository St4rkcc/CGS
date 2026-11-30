import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.incremental_config import INCREMENTAL_K, PROTOCOL_NAME
from scripts.build_incremental_initial import select_documents
from scripts.common.artifacts import graph_metrics, require_kg
from scripts.common.io_utils import read_json, write_json
from scripts.common.paths import DATASET_NAMES, incremental_root
from scripts.common.runtime import create_rag, insert_with_retries


def main():
    parser = argparse.ArgumentParser(
        description="Insert exactly one document batch and refresh HDRF/reports once"
    )
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--k", type=int, default=INCREMENTAL_K)
    parser.add_argument("--protocol", default=PROTOCOL_NAME)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = incremental_root(args.dataset, args.k, args.protocol)
    batch_path = root / "protocol" / f"batch-{args.batch:03d}_doc_ids.json"
    ids = read_json(batch_path)
    documents = select_documents(args.dataset, ids)
    output_root = root / "incremental"
    knowledge_dir = require_kg(output_root / "knowledge")
    metrics_path = output_root / f"update-{args.batch:03d}_metrics.json"
    status_path = output_root / f"update-{args.batch:03d}_status.json"
    if args.dry_run:
        print(
            f"dataset={args.dataset} batch={args.batch} documents={len(documents)} "
            f"k={args.k} knowledge={knowledge_dir}"
        )
        return
    if args.batch > 1:
        previous = output_root / f"update-{args.batch - 1:03d}_metrics.json"
        if not previous.exists():
            raise RuntimeError(
                f"Batch {args.batch - 1} must complete before batch {args.batch}: {previous}"
            )
    if metrics_path.exists():
        print(f"Batch already recorded; no API call made: {metrics_path}")
        return
    if status_path.exists():
        status = read_json(status_path)
        raise RuntimeError(
            f"Batch {args.batch} has an unfinished status {status.get('status')!r}. "
            "Inspect or restore the incremental knowledge directory before retrying."
        )

    before = graph_metrics(knowledge_dir)
    rag = create_rag(knowledge_dir, args.k)
    write_json(
        status_path,
        {"status": "running", "batch": args.batch, "documents": len(documents)},
    )
    try:
        elapsed = insert_with_retries(rag, documents)
    except Exception as error:
        write_json(
            status_path,
            {
                "status": "failed",
                "batch": args.batch,
                "documents": len(documents),
                "error": str(error),
            },
        )
        raise
    after = graph_metrics(knowledge_dir)
    write_json(
        metrics_path,
        {
            "stage": f"update-{args.batch:03d}",
            "documents": len(documents),
            "elapsed_seconds": elapsed,
            "before": before,
            "after": after,
        },
    )
    write_json(
        status_path,
        {"status": "complete", "batch": args.batch, "documents": len(documents)},
    )
    print(f"Incremental batch {args.batch} complete: {knowledge_dir}")


if __name__ == "__main__":
    main()
