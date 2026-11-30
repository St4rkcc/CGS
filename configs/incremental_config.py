"""Simplified incremental-update experiment configuration."""

# Independent from both K_VALUES and REPORT_STRUCTURE_K.
INCREMENTAL_K = 50
INITIAL_RATIO = 0.50
BATCH_RATIOS = (0.10, 0.10, 0.10, 0.10, 0.10)
SPLIT_SEED = 42

PROTOCOL_NAME = "p50-b10x5-s42-stage-localqa"

# One rag.insert(list_of_documents) call is made for each batch, so HDRF and
# community reports are refreshed once per batch, matching current behavior.
