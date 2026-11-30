from pathlib import Path

from configs.dataset_config import ARTIFACT_ROOT, DATASETS, PROJECT_ROOT


DATASET_NAMES = tuple(DATASETS)


def require_dataset(dataset: str) -> dict:
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {DATASET_NAMES}")
    return DATASETS[dataset]


def k_tag(k: int) -> str:
    if k <= 0:
        raise ValueError("HDRF k must be a positive integer; k=0 is Naive only")
    return f"k-{k:03d}"


def base_root(dataset: str) -> Path:
    return ARTIFACT_ROOT / dataset / "base"


def base_kg(dataset: str) -> Path:
    return base_root(dataset) / "kg"


def k_experiment_root(dataset: str, k: int) -> Path:
    return ARTIFACT_ROOT / dataset / "k-experiments" / k_tag(k)


def report_experiment_root(dataset: str, k: int, structure: str) -> Path:
    return (
        ARTIFACT_ROOT
        / dataset
        / "report-structure-experiments"
        / k_tag(k)
        / structure
    )


def incremental_root(dataset: str, k: int, protocol: str) -> Path:
    return (
        ARTIFACT_ROOT
        / dataset
        / "incremental-update-experiments"
        / k_tag(k)
        / protocol
    )
