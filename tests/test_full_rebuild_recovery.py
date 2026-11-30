import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_full_rebuild import recover_incomplete_knowledge


class FullRebuildRecoveryTests(unittest.TestCase):
    def test_partial_graph_is_archived_and_safe_caches_are_reused(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            knowledge = root / "knowledge"
            knowledge.mkdir()
            (knowledge / "graph_chunk_entity_relation.graphml").write_text(
                "partial", encoding="utf-8"
            )
            (knowledge / "kv_store_llm_response_cache.json").write_text(
                json.dumps({"cached": True}), encoding="utf-8"
            )
            (knowledge / "vdb_chunks.json").write_text(
                json.dumps({"data": []}), encoding="utf-8"
            )

            archived = recover_incomplete_knowledge(root, knowledge)

            self.assertTrue((archived / "graph_chunk_entity_relation.graphml").exists())
            self.assertFalse((knowledge / "graph_chunk_entity_relation.graphml").exists())
            self.assertTrue((knowledge / "kv_store_llm_response_cache.json").exists())
            self.assertTrue((knowledge / "vdb_chunks.json").exists())
            recovery = json.loads((archived / "recovery.json").read_text())
            self.assertEqual(len(recovery["reused_files"]), 2)


if __name__ == "__main__":
    unittest.main()
