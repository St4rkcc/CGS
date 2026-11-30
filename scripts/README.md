# Pipeline scripts

- `build_kg.py`: build the immutable full-dataset KG once.
- `run_naive.py`: generate the fixed Naive baseline once.
- `build_communities.py`: copy the fixed KG, run HDRF, and regenerate reports.
- `run_hybrid.py`: run Hybrid queries for any experiment family.
- `evaluate.py`: run the original four-criterion pairwise judge prompt.
- `run_pipeline.py`: base + Naive + configured community-count experiments.
- `run_report_structure_experiment.py`: report-input ablations with an
  independent k.
- `run_incremental_pipeline.py`: configured 50% initial build followed by five
  10% incremental updates, with an independent k. At each 50%-100% stage the
  original Step_2 prompt generates 125 questions only from the documents that
  have arrived at that stage. Naive and Hybrid both answer those same questions
  against that same stage knowledge, then the unchanged pairwise judge compares
  them. The original final incremental-versus-full-rebuild evaluation on the
  full fixed query set remains separate. Stage question generation uses an
  80,000-token description budget. The per-document excerpt size is fixed from
  the protocol's full document count, capped at the original 6,000 tokens, so a
  document's representation does not shrink as later batches arrive. The final
  prompt is rejected locally above 90,000 GPT-2 tokens before an API request.
  Stage metrics are combined into `stage-evaluations/metrics.json` and
  `metrics.csv`.
- `recover_incremental_batch.py`: validate and finish an incremental batch that
  already persisted chunks/entities/relationships but failed while rebuilding
  community reports. It performs a read-only validation by default; `--execute`
  first snapshots the knowledge directory, rebuilds reports without calling
  `rag.insert`, then commits the pending documents and chunks.

Shared API/RAG construction, path resolution, artifact handling, and resumable
query execution live in `scripts/common/`.
