//! The command line's usage text, printed with every refusal.

pub const USAGE: &str = "usage: turbo-kserve --listen ADDR:PORT [--config FILE] [--model bundle=PATH|id=ID,device=cpu|BACKEND:N|INDEX|select,sessions=N\
[,name=NAME][,precision=PRECISION_MODEL|PRECISION_FASTEST|PRECISION_EXACT][,max_batch=N][,max_seq=N] ...] \
[--bundle-dir DIR [--bundle-device DEVICE]] [--accept-terms] [--max-message-bytes N] [--max-stream-bytes N] [--admin] [--search-snapshot-sync true|false] [--vocabulary-dir PATH] [--catalog-dir PATH [--catalog-index FILE] [--catalog-store URL | --catalog-data DIR] [--catalog-prefetch permissive] [--zoo]] \
[--training-dir PATH] [--sink-endpoint URI [--sink-queue-items N] [--sink-queue-bytes N] [--sink-documents] [--sink-search-projection [--sink-search-quality [--sink-search-quality-language TAG]]] \
[--sink-typed-offsets utf8|utf16|code-point [--sink-typed-view N]] [--sink-pii-output LIST]] \
[--pii-output-allow none|rewritten-text,full-text,detail] \
[--tls-cert PATH --tls-key PATH [--tls-client-ca PATH]] [--metrics-listen ADDR:PORT] [--http-listen ADDR:PORT] [--pii-policy PATH ...] \
[--batching [model=NAME,]max_queue_delay_us=N[,preferred_batch_sizes=A:B:C][,max_queued_rows=N] ...]\n\
environment: TURBO_KSERVE_LISTEN, TURBO_KSERVE_CONFIG, TURBO_KSERVE_MODELS (--model values separated by `;`), \
TURBO_KSERVE_BUNDLE_DIR, TURBO_KSERVE_BUNDLE_DEVICE, TURBO_KSERVE_MAX_MESSAGE_BYTES, TURBO_KSERVE_MAX_STREAM_BYTES, TURBO_KSERVE_ADMIN, TURBO_KSERVE_SEARCH_SNAPSHOT_SYNC, TURBO_KSERVE_VOCABULARY_DIR, \
TURBO_KSERVE_CATALOG_DIR, TURBO_KSERVE_CATALOG_INDEX, TURBO_KSERVE_CATALOG_STORE, TURBO_KSERVE_CATALOG_DATA, TURBO_KSERVE_CATALOG_PREFETCH, TURBO_KSERVE_ZOO, TURBO_KSERVE_TRAINING_DIR, TURBO_KSERVE_SINK_ENDPOINT, TURBO_KSERVE_SINK_QUEUE_ITEMS, \
TURBO_KSERVE_SINK_QUEUE_BYTES, TURBO_KSERVE_SINK_DOCUMENTS, TURBO_KSERVE_SINK_SEARCH_PROJECTION, TURBO_KSERVE_SINK_SEARCH_QUALITY, TURBO_KSERVE_SINK_SEARCH_QUALITY_LANGUAGE, TURBO_KSERVE_SINK_TYPED_OFFSETS, \
TURBO_KSERVE_SINK_TYPED_VIEW, TURBO_KSERVE_SINK_PII_OUTPUT, TURBO_KSERVE_PII_OUTPUT_ALLOW, TURBO_KSERVE_TLS_CERT, TURBO_KSERVE_TLS_KEY, TURBO_KSERVE_TLS_CLIENT_CA, \
TURBO_KSERVE_METRICS_LISTEN, TURBO_KSERVE_HTTP_LISTEN, TURBO_KSERVE_BATCHING (--batching values separated by `;`); \
a flag on the command line replaces its variable";
