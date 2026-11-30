import argparse
import json
import sys
from pathlib import Path

import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.incremental_config import INCREMENTAL_K, PROTOCOL_NAME
from scripts.common.artifacts import GRAPH_FILENAME, graph_metrics, require_kg
from scripts.common.io_utils import write_json
from scripts.common.paths import DATASET_NAMES, incremental_root


def edge_set(graph):
    return {tuple(sorted((str(source), str(target)))) for source, target in graph.edges()}


def ratio(intersection: int, union: int) -> float:
    return round(intersection / union, 6) if union else 1.0


def load_metric_files(incremental_root_path: Path) -> list[dict]:
    paths = [incremental_root_path / "initial_metrics.json"]
    paths.extend(sorted(incremental_root_path.glob("update-*_metrics.json")))
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths if path.exists()]


def main():
    parser = argparse.ArgumentParser(description="Compare final incremental and full-rebuild graphs")
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--k", type=int, default=INCREMENTAL_K)
    parser.add_argument("--protocol", default=PROTOCOL_NAME)
    args = parser.parse_args()

    root = incremental_root(args.dataset, args.k, args.protocol)
    incremental_dir = require_kg(root / "incremental" / "knowledge")
    reference = root / "full-rebuild" / "reference.json"
    if reference.exists():
        full_dir = require_kg(Path(json.loads(reference.read_text(encoding="utf-8"))["knowledge_dir"]))
    else:
        full_dir = require_kg(root / "full-rebuild" / "knowledge")

    incremental_graph = nx.read_graphml(incremental_dir / GRAPH_FILENAME)
    full_graph = nx.read_graphml(full_dir / GRAPH_FILENAME)
    incremental_nodes = set(map(str, incremental_graph.nodes()))
    full_nodes = set(map(str, full_graph.nodes()))
    incremental_edges = edge_set(incremental_graph)
    full_edges = edge_set(full_graph)
    common_nodes = incremental_nodes & full_nodes
    type_matches = sum(
        incremental_graph.nodes[node].get("entity_type")
        == full_graph.nodes[node].get("entity_type")
        for node in common_nodes
    )
    payload = {
        "dataset": args.dataset,
        "k": args.k,
        "protocol": args.protocol,
        "incremental": graph_metrics(incremental_dir),
        "full_rebuild": graph_metrics(full_dir),
        "node_jaccard": ratio(len(common_nodes), len(incremental_nodes | full_nodes)),
        "edge_jaccard": ratio(
            len(incremental_edges & full_edges), len(incremental_edges | full_edges)
        ),
        "common_entity_type_agreement": ratio(type_matches, len(common_nodes)),
    }
    evaluation_dir = root / "evaluation"
    write_json(evaluation_dir / "graph_metrics.json", payload)
    write_json(
        evaluation_dir / "community_metrics.json",
        {
            "dataset": args.dataset,
            "k": args.k,
            "incremental_nonempty_communities": payload["incremental"]["nonempty_communities"],
            "full_rebuild_nonempty_communities": payload["full_rebuild"]["nonempty_communities"],
            "incremental_isolated_nodes": payload["incremental"]["isolated_nodes"],
            "full_rebuild_isolated_nodes": payload["full_rebuild"]["isolated_nodes"],
        },
    )

    stage_metrics = load_metric_files(root / "incremental")
    initial_seconds = next(
        (item["elapsed_seconds"] for item in stage_metrics if item.get("stage") == "initial"),
        None,
    )
    update_seconds = sum(
        item["elapsed_seconds"]
        for item in stage_metrics
        if str(item.get("stage", "")).startswith("update-")
    )
    rebuild_path = root / "full-rebuild" / "rebuild_metrics.json"
    rebuild_seconds = None
    if rebuild_path.exists():
        rebuild_seconds = json.loads(rebuild_path.read_text(encoding="utf-8"))["elapsed_seconds"]
    efficiency = {
        "dataset": args.dataset,
        "k": args.k,
        "initial_build_seconds": initial_seconds,
        "online_incremental_update_seconds": update_seconds,
        "incremental_lifecycle_seconds": (
            initial_seconds + update_seconds if initial_seconds is not None else None
        ),
        "full_rebuild_seconds": rebuild_seconds,
        "online_update_speedup": (
            round(rebuild_seconds / update_seconds, 6)
            if rebuild_seconds is not None and update_seconds > 0
            else None
        ),
        "note": (
            "Full-rebuild timing unavailable when a k-experiment is referenced."
            if rebuild_seconds is None
            else None
        ),
    }
    write_json(evaluation_dir / "efficiency_metrics.json", efficiency)
    write_json(
        evaluation_dir / "summary.json",
        {"graph": payload, "efficiency": efficiency},
    )
    print(json.dumps({"graph": payload, "efficiency": efficiency}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
