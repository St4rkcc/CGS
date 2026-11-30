import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx

from configs.api_config import API_BASE, CHAT_MODEL, EMBEDDING_API_BASE, EMBEDDING_MODEL
from configs.dataset_config import PROJECT_ROOT
from configs.experiment_config import (
    EMBEDDING_DIM,
    EMBEDDING_MAX_TOKEN_SIZE,
    MAX_CONCURRENCY,
)
from scripts.common.io_utils import sha256_file, write_json


GRAPH_FILENAME = "graph_chunk_entity_relation.graphml"


def require_file(path: Path, description: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")
    return path


def require_kg(path: Path) -> Path:
    require_file(path / GRAPH_FILENAME, "knowledge graph")
    return path


def copy_knowledge(source: Path, target: Path) -> None:
    require_kg(source)
    target.mkdir(parents=True, exist_ok=True)
    if (target / GRAPH_FILENAME).exists():
        return
    for item in source.iterdir():
        if item.is_file():
            shutil.copy2(item, target / item.name)
        elif item.is_dir():
            shutil.copytree(item, target / item.name, dirs_exist_ok=True)


def graph_metrics(knowledge_dir: Path) -> dict:
    graph = nx.read_graphml(require_file(knowledge_dir / GRAPH_FILENAME, "graph"))
    partition_ids = set()
    for _, _, data in graph.edges(data=True):
        raw = data.get("partitions", [])
        if isinstance(raw, str):
            raw = [value for value in raw.split(",") if value]
        partition_ids.update(str(value) for value in raw)
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "isolated_nodes": nx.number_of_isolates(graph),
        "nonempty_communities": len(partition_ids),
    }


def parameter_snapshot(k: int, structure: str, mode: str | None = None) -> dict:
    snapshot = {
        "k": k,
        "community_report_content": structure,
        "api_base": API_BASE,
        "chat_model": CHAT_MODEL,
        "embedding_api_base": EMBEDDING_API_BASE,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "embedding_max_token_size": EMBEDDING_MAX_TOKEN_SIZE,
        "max_concurrency": MAX_CONCURRENCY,
        "prompt_sha256": sha256_file(PROJECT_ROOT / "lightrag" / "prompt.py"),
        "query_defaults_sha256": sha256_file(PROJECT_ROOT / "lightrag" / "base.py"),
        "llm_adapter_sha256": sha256_file(PROJECT_ROOT / "lightrag" / "llm.py"),
        "lightrag_sha256": sha256_file(PROJECT_ROOT / "lightrag" / "lightrag.py"),
        "operate_sha256": sha256_file(PROJECT_ROOT / "lightrag" / "operate.py"),
        "storage_sha256": sha256_file(PROJECT_ROOT / "lightrag" / "storage.py"),
    }
    if mode is not None:
        snapshot["query_mode"] = mode
    return snapshot


def write_manifest(path: Path, **payload) -> None:
    write_json(
        path,
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            **payload,
        },
    )
