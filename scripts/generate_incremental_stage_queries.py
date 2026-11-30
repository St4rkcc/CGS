import argparse
import asyncio
import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from transformers import GPT2Tokenizer

from configs.api_config import CHAT_MODEL
from configs.incremental_config import INCREMENTAL_K, PROTOCOL_NAME
from scripts.build_incremental_initial import select_documents
from scripts.common.incremental_stage import (
    incremental_stage_output,
    incremental_stage_queries_path,
    resolve_incremental_stage,
    validate_incremental_stage_knowledge,
)
from scripts.common.io_utils import parse_queries, read_json, write_json
from scripts.common.paths import DATASET_NAMES
from scripts.common.runtime import llm_model_func


DESCRIPTION_TOKEN_BUDGET = 80_000
MAX_DOCUMENT_SUMMARY_TOKENS = 6_000
MAX_PROMPT_TOKENS = 90_000


def document_summary_token_budget(total_documents: int) -> int:
    if total_documents <= 0:
        raise ValueError("The protocol must contain at least one document")
    return min(
        MAX_DOCUMENT_SUMMARY_TOKENS,
        DESCRIPTION_TOKEN_BUDGET // total_documents,
    )


def ordered_stage_document_ids(stage) -> list[str]:
    protocol_dir = stage.root / "protocol"
    document_ids = list(read_json(protocol_dir / "initial_doc_ids.json"))
    for batch_index in range(1, stage.batch + 1):
        document_ids.extend(
            read_json(protocol_dir / f"batch-{batch_index:03d}_doc_ids.json")
        )
    return document_ids


def get_summary(tokenizer, context: str, tot_tokens: int = 6000) -> str:
    # This is the same extraction rule used by datasets/Step_2.py in the
    # original LightRAG-Community project.
    tokens = tokenizer.tokenize(context)
    half_tokens = tot_tokens // 2
    start_tokens = tokens[1000 : 1000 + half_tokens]
    end_tokens = tokens[-(1000 + half_tokens) : -1000]
    return tokenizer.convert_tokens_to_string(start_tokens + end_tokens)


def build_prompt(total_description: str) -> str:
    # Keep the original question-generation prompt unchanged.
    return f"""
    Given the following description of a dataset:

    {total_description}

    Please identify 5 potential users who would engage with this dataset. For each user, list 5 tasks they would perform with this dataset. Then, for each (user, task) combination, generate 5 questions that require a high-level understanding of the entire dataset.

    Output the results in the following structure:
    - User 1: [user description]
        - Task 1: [task description]
            - Question 1:
            - Question 2:
            - Question 3:
            - Question 4:
            - Question 5:
        - Task 2: [task description]
            - Question 1:
            - Question 2:
            - Question 3:
            - Question 4:
            - Question 5:
        - Task 3: [task description]
            - Question 1:
            - Question 2:
            - Question 3:
            - Question 4:
            - Question 5:
        - Task 4: [task description]
            - Question 1:
            - Question 2:
            - Question 3:
            - Question 4:
            - Question 5:
        - Task 5: [task description]
            - Question 1:
            - Question 2:
            - Question 3:
            - Question 4:
            - Question 5:
    - User 2: [user description]
        ...
    - User 5: [user description]
        ...
    """


async def generate_valid_questions(prompt: str) -> tuple[str, list[str]]:
    last_count = 0
    for attempt in range(1, 4):
        response = await llm_model_func(prompt)
        queries = parse_queries(response)
        last_count = len(queries)
        if last_count == 125:
            return response, queries
        print(
            f"Question generation returned {last_count}/125 parseable questions; "
            f"retrying ({attempt}/3) with the same prompt"
        )
    raise RuntimeError(
        f"Question generation failed to return exactly 125 questions; last count={last_count}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate the original 125 questions from one incremental stage"
    )
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--k", type=int, default=INCREMENTAL_K)
    parser.add_argument("--protocol", default=PROTOCOL_NAME)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    stage = resolve_incremental_stage(args.dataset, args.k, args.protocol, args.batch)
    output_dir = incremental_stage_output(stage) / "questions"
    queries_path = incremental_stage_queries_path(stage)
    raw_path = output_dir / "questions.txt"
    manifest_path = output_dir / "manifest.json"
    document_ids = ordered_stage_document_ids(stage)
    documents = select_documents(args.dataset, document_ids)

    if args.dry_run:
        print(
            f"dataset={args.dataset} stage={stage.label} documents={len(documents)} "
            f"questions=125 output={queries_path}"
        )
        return
    if queries_path.exists() and raw_path.exists() and manifest_path.exists():
        queries = read_json(queries_path)
        if len(queries) == 125:
            print(f"Stage questions already exist; no API call made: {queries_path}")
            return

    # Only a missing/incomplete question artifact needs the live KG to be at
    # this exact stage. Completed stage questions remain valid after later
    # batches advance the shared incremental knowledge to 100%.
    validate_incremental_stage_knowledge(stage)

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2",  local_files_only=True)
    # GPT-2 is used only as the original extractive tokenization rule, not for
    # model inference. Prompt safety is enforced explicitly below.
    tokenizer.model_max_length = 10**30
    split_manifest = read_json(stage.root / "protocol" / "split_manifest.json")
    total_documents = split_manifest["unique_documents"]
    summary_token_budget = document_summary_token_budget(total_documents)
    summaries = [
        get_summary(tokenizer, document, summary_token_budget)
        for document in documents
    ]
    prompt = build_prompt("\n\n".join(summaries))
    prompt_token_count = len(tokenizer.tokenize(prompt))
    if prompt_token_count > MAX_PROMPT_TOKENS:
        raise RuntimeError(
            f"Question-generation prompt contains {prompt_token_count} GPT-2 tokens, "
            f"exceeding the safety limit of {MAX_PROMPT_TOKENS}"
        )
    print(
        f"Question-generation prompt: {prompt_token_count} GPT-2 tokens; "
        f"{summary_token_budget} tokens/document across "
        f"{len(documents)}/{total_documents} documents"
    )
    response, queries = asyncio.run(generate_valid_questions(prompt))
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(response, encoding="utf-8")
    write_json(queries_path, queries)
    write_json(
        manifest_path,
        {
            "dataset": args.dataset,
            "k": args.k,
            "protocol": args.protocol,
            "stage": stage.label,
            "batch": args.batch,
            "cumulative_percentage": stage.cumulative_percentage,
            "documents": len(documents),
            "total_protocol_documents": total_documents,
            "document_ids": document_ids,
            "question_count": len(queries),
            "model": CHAT_MODEL,
            "summary_tokenizer": "gpt2",
            "description_token_budget": DESCRIPTION_TOKEN_BUDGET,
            "per_document_summary_token_budget": summary_token_budget,
            "prompt_token_count": prompt_token_count,
            "prompt_token_limit": MAX_PROMPT_TOKENS,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        },
    )
    print(f"Generated {len(queries)} stage-specific questions: {queries_path}")


if __name__ == "__main__":
    main()
