import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from configs.experiment_config import MAX_CONCURRENCY
from scripts.common.runtime import run_queries


class QueryParallelismTest(unittest.TestCase):
    def test_query_parallelism_uses_configured_limit(self):
        state = {"active": 0, "maximum": 0}

        async def fake_query(query, rag, mode):
            state["active"] += 1
            state["maximum"] = max(state["maximum"], state["active"])
            await asyncio.sleep(0.01)
            state["active"] -= 1
            return query

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("scripts.common.runtime.query_one", fake_query):
                result = run_queries(
                    object(),
                    [f"query-{index}" for index in range(25)],
                    "hybrid",
                    root / "answers.json",
                    root / "errors.jsonl",
                )

        self.assertEqual(MAX_CONCURRENCY, 8)
        self.assertEqual(state["maximum"], MAX_CONCURRENCY)
        self.assertEqual(result, {"completed": 25, "expected": 25, "errors": 0})


if __name__ == "__main__":
    unittest.main()
