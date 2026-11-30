import asyncio
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np

from lightrag.storage import NanoVectorDBStorage
from lightrag import operate
from scripts.common import runtime


class _TransientStatusError(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class _RecordingVectorClient:
    def __init__(self):
        self.datas = None

    def upsert(self, datas):
        self.datas = datas
        return datas

    def get(self, ids):
        return []


class _CommunityGraph:
    async def community_schema(self):
        return {"community-0": {"level": 0}}


class _CommunityKV:
    def __init__(self):
        self.data = None

    async def upsert(self, data):
        self.data = data


class EmbeddingResilienceTests(unittest.TestCase):
    def test_transient_499_retries_only_failed_embedding_request(self):
        calls = 0

        async def flaky_embedding(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise _TransientStatusError(499)
            return np.array([[1.0, 2.0]])

        with (
            patch.object(runtime, "APIStatusError", _TransientStatusError),
            patch.object(runtime, "openai_embedding", flaky_embedding),
            patch.object(runtime.asyncio, "sleep", AsyncMock()),
        ):
            result = asyncio.run(runtime.embedding_func(["text"]))

        self.assertEqual(calls, 2)
        np.testing.assert_array_equal(result, np.array([[1.0, 2.0]]))

    def test_concurrent_batches_keep_input_order(self):
        async def embedding(batch):
            value = int(batch[0])
            await asyncio.sleep((3 - value) * 0.01)
            return np.array([[float(value)]])

        storage = object.__new__(NanoVectorDBStorage)
        storage.namespace = "test"
        storage._max_batch_size = 1
        storage.embedding_func = embedding
        storage.meta_fields = set()
        storage._client = _RecordingVectorClient()

        data = {str(index): {"content": str(index)} for index in range(3)}
        asyncio.run(storage.upsert(data))

        vectors = [float(item["__vector__"][0]) for item in storage._client.datas]
        self.assertEqual(vectors, [0.0, 1.0, 2.0])

    def test_existing_chunk_vectors_are_reused_on_resume(self):
        calls = 0

        async def embedding(batch):
            nonlocal calls
            calls += 1
            return np.array([[1.0] for _ in batch])

        storage = object.__new__(NanoVectorDBStorage)
        storage.namespace = "chunks"
        storage._max_batch_size = 32
        storage.embedding_func = embedding
        storage.meta_fields = set()
        storage._client = _RecordingVectorClient()
        storage._client.get = lambda ids: [{"__id__": "existing"}]

        asyncio.run(
            storage.upsert(
                {
                    "existing": {"content": "same content"},
                    "new": {"content": "new content"},
                }
            )
        )

        self.assertEqual(calls, 1)
        self.assertEqual([item["__id__"] for item in storage._client.datas], ["new"])

    def test_invalid_community_report_is_retried_without_cache(self):
        calls = []

        async def llm_func(prompt, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return '{"title":"bad","findings":1}'
            return (
                '{"title":"good","summary":"ok","findings":'
                '[{"summary":"finding","explanation":"details"}]}'
            )

        community_kv = _CommunityKV()
        config = {
            "special_community_report_llm_kwargs": {},
            "llm_model_func": llm_func,
            "convert_response_to_json_func": __import__("json").loads,
            "llm_model_max_token_size": 100,
        }
        with (
            patch.object(
                operate,
                "_pack_single_community_describe",
                AsyncMock(return_value="description"),
            ),
            patch.dict(operate.PROMPTS, {"process_tickers": ["."]}),
        ):
            asyncio.run(
                operate.generate_community_report(
                    community_kv, _CommunityGraph(), config
                )
            )

        self.assertEqual(len(calls), 2)
        self.assertIsNone(calls[1]["hashing_kv"])
        self.assertEqual(
            community_kv.data["community-0"]["report_json"]["title"], "good"
        )


if __name__ == "__main__":
    unittest.main()
