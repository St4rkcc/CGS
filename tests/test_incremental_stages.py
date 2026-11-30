import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.common.incremental_stage import (
    incremental_stage_output,
    resolve_incremental_stage,
    validate_incremental_stage_knowledge,
)


class IncrementalStageTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.protocol_dir = self.root / "protocol"
        self.protocol_dir.mkdir(parents=True)
        self._write(
            self.protocol_dir / "split_manifest.json",
            {"initial_ratio": 0.5, "batch_ratios": [0.1] * 5},
        )
        self._write(self.protocol_dir / "initial_doc_ids.json", ["a", "b"])
        for index, doc_id in enumerate("cdefg", start=1):
            self._write(
                self.protocol_dir / f"batch-{index:03d}_doc_ids.json", [doc_id]
            )

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def _write(path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_stage_percentages_and_document_sets(self):
        with patch(
            "scripts.common.incremental_stage.incremental_root",
            return_value=self.root,
        ):
            initial = resolve_incremental_stage("cs", 50, "protocol", 0)
            final = resolve_incremental_stage("cs", 50, "protocol", 5)

        self.assertEqual(initial.cumulative_percentage, 50)
        self.assertEqual(initial.expected_document_ids, frozenset({"a", "b"}))
        self.assertEqual(final.cumulative_percentage, 100)
        self.assertEqual(len(final.expected_document_ids), 7)
        self.assertEqual(
            incremental_stage_output(final),
            self.root / "stage-evaluations" / "stage-100-update-005",
        )

    def test_later_knowledge_cannot_be_used_for_earlier_stage(self):
        knowledge = self.root / "incremental" / "knowledge"
        self._write(
            knowledge / "kv_store_full_docs.json",
            {doc_id: {} for doc_id in "abcdefg"},
        )
        with patch(
            "scripts.common.incremental_stage.incremental_root",
            return_value=self.root,
        ):
            stage = resolve_incremental_stage("cs", 50, "protocol", 1)
        with self.assertRaisesRegex(RuntimeError, "cannot be evaluated"):
            validate_incremental_stage_knowledge(stage)


if __name__ == "__main__":
    unittest.main()
