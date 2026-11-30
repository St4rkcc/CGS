# CGSRAG experiment workspace

This directory is the new experiment workspace. The existing
`LightRAG-Community` project remains unchanged.
![CGSRAG Overview](figures/CGSRAG_framework.png)
The workspace separates three experiment families:

- `k-experiments`: community-count experiments over the configured k list.
- `report-structure-experiments`: report-input ablations with an independent k.
- `incremental-update-experiments`: 80% initial build followed by two 10%
  update batches, with another independent k.

The `mix` artifact tree is repeated for `agriculture`, `cs`, and `legal`.
Generated outputs belong under `artifacts/<dataset>/`; source datasets belong
under `data/<dataset>/`.

The verified LightRAG source, original document collections, original question
files, and current hard-coded API configuration have been migrated. Generated
experiment artifacts are not copied from the old ad-hoc directories.

## Reproducibility guardrails

- `lightrag/prompt.py` and the core LightRAG files are exact copies of the
  verified source; manifests record their SHA-256 hashes.
- Chunking and retrieval settings remain LightRAG class defaults.
- Embeddings remain 1536-dimensional with an 8192-token function limit.
- LLM calls, embedding calls, question execution, and judge evaluation use the
  shared concurrency value 10.
- Queries instantiate `QueryParam(mode=...)` without overriding the remaining
  retrieval parameters.
- Incremental batches are inserted as lists, once per batch.
- Existing artifacts are skipped instead of silently overwritten.

## Commands

Run commands from this directory in the `lightrag` Conda environment.

```powershell
# Fixed KG and fixed Naive baseline
python .\scripts\build_kg.py --dataset mix
python .\scripts\run_naive.py --dataset mix

# One community-count experiment
python .\scripts\run_k_experiment.py --dataset mix --k 50

# Complete pipeline: k, report-structure, and incremental experiments
python .\scripts\run_pipeline.py --dataset mix

# Only selected k values during a pilot
python .\scripts\run_pipeline.py --dataset mix --experiments k --k-values 50 100

# Report-structure experiment with its independent k
python .\scripts\run_report_structure_experiment.py --dataset mix --k 50

# Simplified incremental experiment with its independent k
python .\scripts\run_incremental_pipeline.py --dataset mix --k 50
```

Add `--dry-run` to an orchestration command to print its stages without making
API calls. Add `--skip-evaluation` to postpone judge-model evaluation.

Run the migration integrity check at any time:

```powershell
python .\scripts\verify_migration.py
```
