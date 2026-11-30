import unittest

from scripts.generate_incremental_stage_queries import (
    DESCRIPTION_TOKEN_BUDGET,
    MAX_DOCUMENT_SUMMARY_TOKENS,
    document_summary_token_budget,
)


class IncrementalStageQueryBudgetTests(unittest.TestCase):
    def test_small_datasets_keep_original_per_document_budget(self):
        self.assertEqual(document_summary_token_budget(10), 6_000)
        self.assertEqual(document_summary_token_budget(12), 6_000)

    def test_large_datasets_stay_within_description_budget(self):
        for document_count in (61, 94):
            per_document = document_summary_token_budget(document_count)
            self.assertLessEqual(
                per_document * document_count,
                DESCRIPTION_TOKEN_BUDGET,
            )
            self.assertLess(per_document, MAX_DOCUMENT_SUMMARY_TOKENS)

    def test_budget_is_fixed_across_stages_of_one_protocol(self):
        full_dataset_documents = 61
        expected = document_summary_token_budget(full_dataset_documents)
        for arrived_documents in (31, 37, 43, 49, 55, 61):
            self.assertEqual(
                document_summary_token_budget(full_dataset_documents),
                expected,
            )
            self.assertLessEqual(arrived_documents * expected, DESCRIPTION_TOKEN_BUDGET)

    def test_empty_protocol_is_rejected(self):
        with self.assertRaises(ValueError):
            document_summary_token_budget(0)


if __name__ == "__main__":
    unittest.main()
