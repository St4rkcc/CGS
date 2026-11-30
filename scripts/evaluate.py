import argparse
import asyncio
import hashlib
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from openai import AsyncOpenAI
from tqdm import tqdm

from configs.api_config import API_BASE, API_KEY, CHAT_MODEL
from configs.incremental_config import PROTOCOL_NAME
from configs.experiment_config import MAX_CONCURRENCY
from configs.report_structure_config import REPORT_STRUCTURES
from scripts.common.io_utils import load_queries
from scripts.common.incremental_stage import (
    incremental_stage_output,
    load_incremental_stage_queries,
    resolve_incremental_stage,
)
from scripts.common.paths import (
    DATASET_NAMES,
    base_root,
    incremental_root,
    k_experiment_root,
    report_experiment_root,
)


CRITERIA = (
    "Comprehensiveness",
    "Diversity",
    "Empowerment",
    "Overall Winner",
)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def extract_json_object(content: str) -> dict:
    cleaned = content.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Judge response does not contain a JSON object")
    return json.loads(cleaned[start : end + 1])


def make_fingerprint(query: str, answer_1: str, answer_2: str) -> str:
    value = json.dumps(
        [query, answer_1, answer_2], ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_completed(path: Path) -> dict[int, dict]:
    completed = {}
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                record = json.loads(line)
                completed[record["index"]] = record
    return completed


def validate_evaluation(evaluation: dict):
    for criterion in CRITERIA:
        winner = evaluation.get(criterion, {}).get("Winner")
        if winner not in {"Answer 1", "Answer 2"}:
            raise ValueError(f"Invalid winner for {criterion}: {winner!r}")


async def evaluate_one(client, model, item, semaphore):
    # Kept byte-for-byte equivalent in content to the verified evaluator prompt.
    prompt = f"""
You are evaluating two answers to the same question. Judge them independently on
Comprehensiveness, Diversity, and Empowerment, then select an Overall Winner.

- Comprehensiveness: coverage of relevant aspects and useful detail.
- Diversity: variety and richness of perspectives and insights.
- Empowerment: how well the answer enables understanding and informed judgment.

Question:
{item['query']}

Answer 1:
{item['answer_1']}

Answer 2:
{item['answer_2']}

Return only a JSON object in this exact structure:
{{
  "Comprehensiveness": {{"Winner": "Answer 1 or Answer 2", "Explanation": "..."}},
  "Diversity": {{"Winner": "Answer 1 or Answer 2", "Explanation": "..."}},
  "Empowerment": {{"Winner": "Answer 1 or Answer 2", "Explanation": "..."}},
  "Overall Winner": {{"Winner": "Answer 1 or Answer 2", "Explanation": "..."}}
}}
""".strip()

    last_error = None
    for attempt in range(1, 4):
        try:
            async with semaphore:
                response = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a rigorous and impartial answer evaluator.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0,
                )
            evaluation = extract_json_object(response.choices[0].message.content)
            validate_evaluation(evaluation)
            return {**item, "evaluation": evaluation}
        except Exception as error:
            last_error = error
            if attempt < 3:
                await asyncio.sleep(2**attempt)
    raise RuntimeError(f"Question {item['index']} failed after 3 attempts: {last_error}")


def calculate_metrics(records: list[dict]) -> dict:
    metrics = {}
    for criterion in CRITERIA:
        candidate_wins = sum(
            record["evaluation"][criterion]["Winner"]
            == record["candidate_position"]
            for record in records
        )
        valid = len(records)
        metrics[criterion] = {
            "candidate_wins": candidate_wins,
            "valid_evaluations": valid,
            "percentage": round(candidate_wins / valid * 100, 1) if valid else 0,
        }
    return metrics


def resolve_inputs(args):
    if args.experiment == "k":
        root = k_experiment_root(args.dataset, args.k)
        return (
            base_root(args.dataset) / "naive" / "answers.json",
            root / "hybrid" / "answers.json",
            root / "evaluation",
            "naive",
            "hybrid",
        )
    if args.experiment == "report":
        root = report_experiment_root(args.dataset, args.k, args.structure)
        return (
            base_root(args.dataset) / "naive" / "answers.json",
            root / "hybrid" / "answers.json",
            root / "evaluation",
            "naive",
            args.structure,
        )
    if args.experiment == "incremental-stage":
        stage = resolve_incremental_stage(
            args.dataset, args.k, args.protocol, args.batch
        )
        stage_root = incremental_stage_output(stage)
        return (
            stage_root / "naive" / "answers.json",
            stage_root / "hybrid" / "answers.json",
            stage_root / "evaluation",
            "naive",
            "hybrid",
        )
    root = incremental_root(args.dataset, args.k, args.protocol)
    return (
        root / "full-rebuild" / "final_answers.json",
        root / "incremental" / "final_answers.json",
        root / "evaluation",
        "full-rebuild",
        "incremental",
    )


async def run(args):
    baseline_path, candidate_path, output_dir, baseline_name, candidate_name = resolve_inputs(args)
    if args.dry_run:
        question_source = (
            incremental_stage_output(
                resolve_incremental_stage(
                    args.dataset, args.k, args.protocol, args.batch
                )
            )
            / "questions"
            / "queries.json"
            if args.experiment == "incremental-stage"
            else "fixed dataset queries"
        )
        print(
            f"dataset={args.dataset} experiment={args.experiment} "
            f"baseline={baseline_path} candidate={candidate_path} "
            f"questions={question_source} expected=125 output={output_dir}"
        )
        return
    if args.experiment == "incremental-stage":
        stage = resolve_incremental_stage(
            args.dataset, args.k, args.protocol, args.batch
        )
        queries = load_incremental_stage_queries(stage)
    else:
        queries = load_queries(args.dataset)
    baseline = load_json(baseline_path)
    candidate = load_json(candidate_path)
    if not (len(queries) == len(baseline) == len(candidate)):
        raise ValueError(
            f"Input lengths differ: questions={len(queries)}, "
            f"baseline={len(baseline)}, candidate={len(candidate)}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "pairwise.jsonl"
    metrics_path = output_dir / "metrics.json"

    items = []
    for index, (query, baseline_item, candidate_item) in enumerate(
        zip(queries, baseline, candidate), start=1
    ):
        #if baseline_item["query"] != query or candidate_item["query"] != query:
        if (
                baseline_item["query"].strip() != query.strip()
                or candidate_item["query"].strip() != query.strip()
        ):
            raise ValueError(f"Question alignment mismatch at item {index}")
        if index % 2 == 1:
            answer_1, answer_2 = baseline_item["result"], candidate_item["result"]
            candidate_position = "Answer 2"
        else:
            answer_1, answer_2 = candidate_item["result"], baseline_item["result"]
            candidate_position = "Answer 1"
        items.append(
            {
                "index": index,
                "query": query,
                "answer_1": answer_1,
                "answer_2": answer_2,
                "candidate_position": candidate_position,
                "fingerprint": make_fingerprint(query, answer_1, answer_2),
            }
        )

    completed = load_completed(records_path)
    completed = {
        index: record
        for index, record in completed.items()
        if index <= len(items)
        and record.get("fingerprint") == items[index - 1]["fingerprint"]
    }
    pending = [item for item in items if item["index"] not in completed]
    if args.limit is not None:
        pending = pending[: args.limit]
    client = AsyncOpenAI(
        api_key=API_KEY, base_url=API_BASE, timeout=120, max_retries=2
    )
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    progress = tqdm(total=len(items), initial=len(completed), unit="evaluation")
    write_lock = asyncio.Lock()

    async def evaluate_and_save(item):
        record = await evaluate_one(client, CHAT_MODEL, item, semaphore)
        async with write_lock:
            with records_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
            completed[item["index"]] = record
            progress.update(1)

    results = await asyncio.gather(
        *[evaluate_and_save(item) for item in pending], return_exceptions=True
    )
    progress.close()
    failures = [result for result in results if isinstance(result, Exception)]
    for failure in failures:
        print(f"ERROR: {failure}")
    ordered = [completed[index] for index in sorted(completed)]
    payload = {
        "dataset": args.dataset,
        "k": args.k,
        "experiment": args.experiment,
        "baseline": baseline_name,
        "candidate": candidate_name,
        "completed": len(ordered),
        "expected": len(items),
        "metrics": calculate_metrics(ordered),
    }
    if args.experiment == "incremental-stage":
        stage = resolve_incremental_stage(
            args.dataset, args.k, args.protocol, args.batch
        )
        payload["stage"] = stage.label
        payload["batch"] = args.batch
        payload["cumulative_percentage"] = stage.cumulative_percentage
    metrics_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if failures or len(ordered) != len(items):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description="Pairwise answer evaluation")
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument(
        "--experiment",
        choices=("k", "report", "incremental", "incremental-stage"),
        required=True,
    )
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--structure", choices=REPORT_STRUCTURES, default="entity-relationship")
    parser.add_argument("--protocol", default=PROTOCOL_NAME)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.experiment == "incremental-stage" and args.batch is None:
        parser.error("--batch is required for incremental-stage")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
