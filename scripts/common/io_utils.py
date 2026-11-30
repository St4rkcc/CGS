import hashlib
import json
import re
from pathlib import Path

from configs.dataset_config import DATASETS
from lightrag.utils import compute_mdhash_id


QUESTION_PATTERN = re.compile(
    r"^\s*-\s*(?:\*\*)?Question\s+\d+(?:\*\*)?\s*:\s*(.+?)\s*$",
    re.MULTILINE,
)


def load_documents(dataset: str) -> list[str]:
    path = DATASETS[dataset]["documents"]
    with path.open("r", encoding="utf-8") as stream:
        documents = json.load(stream)
    if not isinstance(documents, list) or not all(
        isinstance(item, str) for item in documents
    ):
        raise ValueError(f"{path} must contain a JSON array of strings")
    return documents


def unique_documents(documents: list[str]) -> tuple[list[str], int]:
    unique = {}
    for document in documents:
        normalized = document.strip()
        unique.setdefault(compute_mdhash_id(normalized, prefix="doc-"), document)
    return list(unique.values()), len(documents) - len(unique)


def document_id(document: str) -> str:
    return compute_mdhash_id(document.strip(), prefix="doc-")


def load_queries(dataset: str) -> list[str]:
    path = DATASETS[dataset]["queries"]
    data = path.read_text(encoding="utf-8").replace("**", "")
    queries = QUESTION_PATTERN.findall(data)
    if not queries:
        raise ValueError(f"No questions matching the original format in {path}")
    return queries


def parse_queries(text: str) -> list[str]:
    return QUESTION_PATTERN.findall(text.replace("**", ""))


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
