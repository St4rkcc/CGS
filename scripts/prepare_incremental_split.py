import argparse
import math
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.incremental_config import (
    BATCH_RATIOS,
    INCREMENTAL_K,
    INITIAL_RATIO,
    PROTOCOL_NAME,
    SPLIT_SEED,
)
from scripts.common.io_utils import (
    document_id,
    load_documents,
    read_json,
    unique_documents,
    write_json,
)
from scripts.common.paths import DATASET_NAMES, incremental_root


def allocate_counts(total: int, ratios: list[float]) -> list[int]:
    exact = [total * ratio for ratio in ratios]
    counts = [math.floor(value) for value in exact]
    remainder = total - sum(counts)
    order = sorted(
        range(len(ratios)), key=lambda index: exact[index] - counts[index], reverse=True
    )
    for index in order[:remainder]:
        counts[index] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description="Create a fixed incremental arrival protocol")
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--k", type=int, default=INCREMENTAL_K)
    parser.add_argument("--protocol", default=PROTOCOL_NAME)
    parser.add_argument("--initial-ratio", type=float, default=INITIAL_RATIO)
    parser.add_argument("--batch-ratios", type=float, nargs="+", default=BATCH_RATIOS)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()

    total_ratio = args.initial_ratio + sum(args.batch_ratios)
    if abs(total_ratio - 1.0) > 1e-9:
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")
    documents, duplicates = unique_documents(load_documents(args.dataset))
    protocol_dir = incremental_root(args.dataset, args.k, args.protocol) / "protocol"
    manifest_path = protocol_dir / "split_manifest.json"
    requested = {
        "dataset": args.dataset,
        "k": args.k,
        "protocol": args.protocol,
        "seed": args.seed,
        "initial_ratio": args.initial_ratio,
        "batch_ratios": list(args.batch_ratios),
        "unique_documents": len(documents),
    }
    if manifest_path.exists():
        existing = read_json(manifest_path)
        mismatches = {
            key: (existing.get(key), value)
            for key, value in requested.items()
            if existing.get(key) != value
        }
        if mismatches:
            raise ValueError(
                f"Existing protocol differs from requested settings: {mismatches}. "
                "Use a new protocol name instead of overwriting it."
            )
        print(f"Incremental split already fixed: {protocol_dir}")
        return
    ids = [document_id(document) for document in documents]
    random.Random(args.seed).shuffle(ids)
    ratios = [args.initial_ratio, *args.batch_ratios]
    counts = allocate_counts(len(ids), ratios)
    initial_count = counts[0]
    cursor = initial_count
    batches = []
    for index, count in enumerate(counts[1:], start=1):
        next_cursor = cursor + count
        batches.append(ids[cursor:next_cursor])
        cursor = next_cursor

    write_json(protocol_dir / "initial_doc_ids.json", ids[:initial_count])
    for index, batch in enumerate(batches, start=1):
        write_json(protocol_dir / f"batch-{index:03d}_doc_ids.json", batch)
    write_json(protocol_dir / "arrival_order.json", ids)
    write_json(
        protocol_dir / "split_manifest.json",
        {
            "dataset": args.dataset,
            "k": args.k,
            "protocol": args.protocol,
            "seed": args.seed,
            "initial_ratio": args.initial_ratio,
            "batch_ratios": args.batch_ratios,
            "unique_documents": len(ids),
            "duplicate_documents_filtered": duplicates,
            "initial_documents": initial_count,
            "batch_documents": [len(batch) for batch in batches],
        },
    )
    print(f"Incremental split created: {protocol_dir}")


if __name__ == "__main__":
    main()
