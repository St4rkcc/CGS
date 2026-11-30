import unittest

from scripts.recover_incremental_batch import build_records


class _ChunkingConfig:
    chunk_overlap_token_size = 100
    chunk_token_size = 1200
    tiktoken_model_name = "gpt-4o-mini"


class IncrementalBatchRecoveryTests(unittest.TestCase):
    def test_record_ids_are_deterministic(self):
        documents = ["alpha beta gamma", "delta epsilon zeta"]

        first_docs, first_chunks = build_records(_ChunkingConfig(), documents)
        second_docs, second_chunks = build_records(
            _ChunkingConfig(), list(reversed(documents))
        )

        self.assertEqual(first_docs, second_docs)
        self.assertEqual(first_chunks, second_chunks)
        self.assertEqual(len(first_docs), 2)
        self.assertEqual(len(first_chunks), 2)
        self.assertEqual(
            {chunk["full_doc_id"] for chunk in first_chunks.values()},
            set(first_docs),
        )


if __name__ == "__main__":
    unittest.main()
