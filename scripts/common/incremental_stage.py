from dataclasses import dataclass
from pathlib import Path

from scripts.common.io_utils import read_json
from scripts.common.paths import incremental_root


@dataclass(frozen=True)
class IncrementalStage:
    batch: int
    cumulative_percentage: int
    label: str
    expected_document_ids: frozenset[str]
    root: Path


def resolve_incremental_stage(
    dataset: str, k: int, protocol: str, batch: int
) -> IncrementalStage:
    root = incremental_root(dataset, k, protocol)
    protocol_dir = root / "protocol"
    manifest = read_json(protocol_dir / "split_manifest.json")
    batch_ratios = list(manifest["batch_ratios"])
    if batch < 0 or batch > len(batch_ratios):
        raise ValueError(
            f"batch must be between 0 and {len(batch_ratios)}, got {batch}"
        )

    document_ids = set(read_json(protocol_dir / "initial_doc_ids.json"))
    for batch_index in range(1, batch + 1):
        document_ids.update(
            read_json(protocol_dir / f"batch-{batch_index:03d}_doc_ids.json")
        )

    cumulative_ratio = float(manifest["initial_ratio"]) + sum(
        float(value) for value in batch_ratios[:batch]
    )
    percentage = round(cumulative_ratio * 100)
    suffix = "initial" if batch == 0 else f"update-{batch:03d}"
    return IncrementalStage(
        batch=batch,
        cumulative_percentage=percentage,
        label=f"stage-{percentage:03d}-{suffix}",
        expected_document_ids=frozenset(document_ids),
        root=root,
    )


def validate_incremental_stage_knowledge(stage: IncrementalStage) -> Path:
    knowledge_dir = stage.root / "incremental" / "knowledge"
    full_docs_path = knowledge_dir / "kv_store_full_docs.json"
    actual_document_ids = frozenset(read_json(full_docs_path).keys())
    if actual_document_ids != stage.expected_document_ids:
        raise RuntimeError(
            f"Incremental knowledge is not at {stage.cumulative_percentage}%: "
            f"expected {len(stage.expected_document_ids)} documents, found "
            f"{len(actual_document_ids)}. Earlier stages cannot be evaluated from "
            "a later knowledge state; start a new protocol run."
        )
    return knowledge_dir


def incremental_stage_output(stage: IncrementalStage) -> Path:
    return stage.root / "stage-evaluations" / stage.label


def incremental_stage_queries_path(stage: IncrementalStage) -> Path:
    return incremental_stage_output(stage) / "questions" / "queries.json"


def load_incremental_stage_queries(stage: IncrementalStage) -> list[str]:
    queries = read_json(incremental_stage_queries_path(stage))
    if not isinstance(queries, list) or not all(
        isinstance(query, str) and query.strip() for query in queries
    ):
        raise ValueError(f"Invalid stage query file: {incremental_stage_queries_path(stage)}")
    if len(queries) != 125:
        raise ValueError(
            f"Stage query file must contain 125 questions, found {len(queries)}: "
            f"{incremental_stage_queries_path(stage)}"
        )
    return queries
