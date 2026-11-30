"""Parameters copied from the verified experiment scripts."""

DEFAULT_QUERY_MODE = "hybrid"
NAIVE_SENTINEL_K = 0
BASE_BUILD_K = 50

EMBEDDING_DIM = 1536
EMBEDDING_MAX_TOKEN_SIZE = 8192
INSERT_MAX_RETRIES = 2
INSERT_RETRY_DELAY_SECONDS = 10
MAX_CONCURRENCY = 8

QUERY_MODES = ("hybrid", "naive", "local", "global")

# LightRAG chunking, retrieval, summary, and generation parameters are not
# overridden here. Their existing class defaults and prompt.py are authoritative.
