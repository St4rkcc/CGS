import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    LengthFinishReasonError,
)
from tqdm import tqdm

from configs.api_config import (
    API_BASE,
    API_KEY,
    CHAT_MODEL,
    EMBEDDING_API_BASE,
    EMBEDDING_API_KEY,
    EMBEDDING_MODEL,
)
from configs.experiment_config import (
    EMBEDDING_DIM,
    EMBEDDING_MAX_TOKEN_SIZE,
    INSERT_MAX_RETRIES,
    INSERT_RETRY_DELAY_SECONDS,
    MAX_CONCURRENCY,
)
from lightrag import LightRAG, QueryParam
from lightrag.llm import (
    GPTKeywordExtractionFormat,
    openai_complete_if_cache,
    openai_embedding,
)
from lightrag.operate import generate_community_report
from lightrag.utils import EmbeddingFunc, locate_json_string_body_from_string


def convert_response_to_json_compatible(response: str) -> dict:
    json_str = locate_json_string_body_from_string(response)
    assert json_str is not None, f"Unable to parse JSON from response: {response}"
    try:
        return json.loads(json_str)
    except json.JSONDecodeError as error:
        if error.msg != "Invalid control character at":
            raise
        print(
            "LLM returned JSON containing an unescaped control character; "
            "parsing that response in compatibility mode"
        )
        return json.loads(json_str, strict=False)


async def llm_model_func(
    prompt, system_prompt=None, history_messages=[], keyword_extraction=False, **kwargs
) -> str:
    if keyword_extraction:
        kwargs["response_format"] = GPTKeywordExtractionFormat
    for attempt in range(1, 4):
        try:
            return await openai_complete_if_cache(
                model=CHAT_MODEL,
                prompt=prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                api_key=API_KEY,
                base_url=API_BASE,
                **kwargs,
            )
        except LengthFinishReasonError:
            if attempt == 3:
                raise
            delay = 2 ** (attempt + 1)
            print(
                f"LLM response reached the provider length limit; "
                f"retrying ({attempt}/3) in {delay}s"
            )
            await asyncio.sleep(delay)


async def embedding_func(texts: list[str]) -> np.ndarray:
    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        try:
            return await openai_embedding(
                texts,
                model=EMBEDDING_MODEL,
                api_key=EMBEDDING_API_KEY,
                base_url=EMBEDDING_API_BASE,
            )
        except (APIConnectionError, APITimeoutError) as caught_error:
            last_error = caught_error
            retryable = True
        except APIStatusError as caught_error:
            last_error = caught_error
            status_code = caught_error.status_code
            retryable = status_code in {408, 409, 429, 499} or status_code >= 500

        if not retryable or attempt == max_attempts:
            raise last_error
        delay = min(4 * (2 ** (attempt - 1)), 30)
        print(
            f"Embedding request failed transiently; retrying "
            f"({attempt}/{max_attempts}) in {delay}s, error: {last_error}"
        )
        await asyncio.sleep(delay)

    raise RuntimeError("Embedding retry loop exited unexpectedly")


def create_rag(
    working_dir: Path,
    k: int,
    community_report_content: str = "entity-relationship",
) -> LightRAG:
    working_dir.mkdir(parents=True, exist_ok=True)
    return LightRAG(
        working_dir=str(working_dir),
        graph_cluster_num=k,
        community_report_content=community_report_content,
        embedding_func_max_async=MAX_CONCURRENCY,
        llm_model_max_async=MAX_CONCURRENCY,
        llm_model_func=llm_model_func,
        convert_response_to_json_func=convert_response_to_json_compatible,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMBEDDING_DIM,
            max_token_size=EMBEDDING_MAX_TOKEN_SIZE,
            func=embedding_func,
        ),
    )


def insert_with_retries(rag: LightRAG, documents: list[str]) -> float:
    started = time.perf_counter()
    last_error = None
    for attempt in range(1, INSERT_MAX_RETRIES + 1):
        try:
            rag.insert(documents)
            return time.perf_counter() - started
        except Exception as error:
            last_error = error
            if attempt < INSERT_MAX_RETRIES:
                print(
                    f"Insertion failed, retrying ({attempt}/{INSERT_MAX_RETRIES}), "
                    f"error: {error}"
                )
                time.sleep(INSERT_RETRY_DELAY_SECONDS)
    raise RuntimeError(
        f"Insertion failed after {INSERT_MAX_RETRIES} attempts: {last_error}"
    )


async def rebuild_communities(rag: LightRAG) -> dict:
    await rag.community_reports.drop()
    await rag.chunk_entity_relation_graph.clustering(rag.graph_cluster_algorithm)
    await generate_community_report(
        rag.community_reports, rag.chunk_entity_relation_graph, asdict(rag)
    )
    schema = await rag.chunk_entity_relation_graph.community_schema()
    await rag._insert_done()
    return schema


async def query_one(query: str, rag: LightRAG, mode: str):
    return await rag.aquery(query, param=QueryParam(mode=mode))


def run_queries(
    rag: LightRAG,
    queries: list[str],
    mode: str,
    answers_path: Path,
    errors_path: Path,
) -> dict:
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = answers_path.with_suffix(".progress.jsonl")
    completed = {}
    if progress_path.exists():
        for line in progress_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                completed[item["index"]] = item

    async def run_pending() -> int:
        semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
        write_lock = asyncio.Lock()
        error_count = 0
        pending = [
            (index, query)
            for index, query in enumerate(queries, start=1)
            if index not in completed or completed[index].get("query") != query
        ]
        bar = tqdm(
            total=len(queries),
            initial=len(queries) - len(pending),
            desc="Processing queries",
            unit="query",
        )
        with progress_path.open("a", encoding="utf-8") as progress, errors_path.open(
            "a", encoding="utf-8"
        ) as error_stream:

            async def process(index: int, query: str) -> None:
                nonlocal error_count
                try:
                    async with semaphore:
                        result = await query_one(query, rag, mode)
                    record = {"index": index, "query": query, "result": result}
                    async with write_lock:
                        progress.write(json.dumps(record, ensure_ascii=False) + "\n")
                        progress.flush()
                        completed[index] = record
                        bar.update(1)
                except Exception as error:
                    record = {"index": index, "query": query, "error": str(error)}
                    async with write_lock:
                        error_count += 1
                        error_stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                        error_stream.flush()
                        bar.update(1)

            await asyncio.gather(*(process(index, query) for index, query in pending))
        bar.close()
        return error_count

    errors = asyncio.run(run_pending())

    ordered = [completed[index] for index in sorted(completed)]
    answers = [{"query": item["query"], "result": item["result"]} for item in ordered]
    answers_path.write_text(
        json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"completed": len(answers), "expected": len(queries), "errors": errors}
