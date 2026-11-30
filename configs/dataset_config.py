"""Dataset paths used by all experiment families."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts"

DATASETS = {
    name: {
        "documents": DATA_ROOT / name / "documents.json",
        # Keep the original question text format and extraction regex unchanged.
        "queries": DATA_ROOT / name / "queries.txt",
        "artifacts": ARTIFACT_ROOT / name,
    }
    for name in ("agriculture", "cs", "legal", "mix")
}
