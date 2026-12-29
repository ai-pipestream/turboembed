//! The command line's usage text, printed with every refusal. The light
//! build (docs/kserve-lite.md) has its own, which lists only the flags
//! and variables it accepts. Both are built from the same pieces, so the
//! part they share cannot drift.

/// The models, bundles, limits and the admin switch.
macro_rules! models {
    () => {
        "--listen ADDR:PORT [--config FILE] [--model bundle=PATH|id=ID,device=cpu|BACKEND:N|INDEX|select,sessions=N\
[,name=NAME][,precision=PRECISION_MODEL|PRECISION_FASTEST|PRECISION_EXACT][,max_batch=N][,max_seq=N] ...] \
[--bundle-dir DIR [--bundle-device DEVICE]] [--accept-terms] [--max-message-bytes N] [--max-stream-bytes N] [--admin] "
    };
}

/// The model catalog.
macro_rules! catalog {
    () => {
        "[--catalog-dir PATH [--catalog-index FILE] [--catalog-store URL | --catalog-data DIR] [--catalog-prefetch permissive] [--zoo]] [--catalog-user USER] "
    };
}

/// What ProjectChunks may answer, transport security and the other
/// listeners.
macro_rules! listeners {
    () => {
        "[--pii-output-allow none|rewritten-text,full-text,detail] \
[--tls-cert PATH --tls-key PATH [--tls-client-ca PATH]] [--metrics-listen ADDR:PORT] [--http-listen ADDR:PORT] "
    };
}

/// Dynamic batching, then the start of the variables, up to the admin switch.
macro_rules! batching {
    () => {
        "[--batching [model=NAME,]max_queue_delay_us=N[,preferred_batch_sizes=A:B:C][,max_queued_rows=N] ...]\n\
environment: TURBO_KSERVE_LISTEN, TURBO_KSERVE_CONFIG, TURBO_KSERVE_MODELS (--model values separated by `;`), \
TURBO_KSERVE_BUNDLE_DIR, TURBO_KSERVE_BUNDLE_DEVICE, TURBO_KSERVE_MAX_MESSAGE_BYTES, TURBO_KSERVE_MAX_STREAM_BYTES, TURBO_KSERVE_ADMIN, "
    };
}

/// The catalog's variables.
macro_rules! catalog_env {
    () => {
        "TURBO_KSERVE_CATALOG_DIR, TURBO_KSERVE_CATALOG_INDEX, TURBO_KSERVE_CATALOG_STORE, TURBO_KSERVE_CATALOG_DATA, \
TURBO_KSERVE_CATALOG_PREFETCH, TURBO_KSERVE_CATALOG_USER, TURBO_KSERVE_ZOO, "
    };
}

/// The listeners' variables, then the closing note.
macro_rules! listeners_env {
    () => {
        "TURBO_KSERVE_PII_OUTPUT_ALLOW, TURBO_KSERVE_TLS_CERT, TURBO_KSERVE_TLS_KEY, TURBO_KSERVE_TLS_CLIENT_CA, \
TURBO_KSERVE_METRICS_LISTEN, TURBO_KSERVE_HTTP_LISTEN, TURBO_KSERVE_BATCHING (--batching values separated by `;`); \
a flag on the command line replaces its variable"
    };
}

/// The workbench listener and its variables; nothing in a build without it.
#[cfg(feature = "workbench")]
macro_rules! workbench {
    () => {
        "[--learn] [--workbench-listen ADDR:PORT [--workbench-allow METHOD ...] [--workbench-token-file PATH] [--workbench-user NAME] \
[--workbench-server-tls-ca PATH [--workbench-server-tls-cert PATH --workbench-server-tls-key PATH] [--workbench-server-tls-name NAME]] \
[--workbench-manual-dir DIR]] "
    };
}
#[cfg(all(feature = "full", not(feature = "workbench")))]
macro_rules! workbench {
    () => {
        ""
    };
}
#[cfg(feature = "workbench")]
macro_rules! workbench_env {
    () => {
        "TURBO_KSERVE_WORKBENCH_LISTEN, TURBO_KSERVE_WORKBENCH_ALLOW (--workbench-allow values separated by `,`), \
TURBO_KSERVE_WORKBENCH_TOKEN_FILE, TURBO_KSERVE_WORKBENCH_TOKEN, TURBO_KSERVE_WORKBENCH_USER, \
TURBO_KSERVE_WORKBENCH_SERVER_TLS_CA, TURBO_KSERVE_WORKBENCH_SERVER_TLS_CERT, TURBO_KSERVE_WORKBENCH_SERVER_TLS_KEY, \
TURBO_KSERVE_WORKBENCH_SERVER_TLS_NAME, TURBO_KSERVE_WORKBENCH_MANUAL_DIR, "
    };
}
#[cfg(all(feature = "full", not(feature = "workbench")))]
macro_rules! workbench_env {
    () => {
        ""
    };
}

#[cfg(feature = "full")]
pub const USAGE: &str = concat!(
    "usage: turbo-kserve ",
    models!(),
    "[--search-snapshot-sync true|false] [--vocabulary-dir PATH] ",
    catalog!(),
    "[--training-dir PATH] [--ontology-trainer-sink] [--ontology-trainer-dir PATH] [--sink-endpoint URI [--sink-queue-items N] [--sink-queue-bytes N] [--sink-documents] \
[--sink-search-projection [--sink-search-quality [--sink-search-quality-language TAG]]] \
[--sink-typed-offsets utf8|utf16|code-point [--sink-typed-view N]] [--sink-pii-output LIST]] ",
    listeners!(),
    workbench!(),
    "[--pii-policy PATH ...] [--exchange-rates PATH] ",
    batching!(),
    "TURBO_KSERVE_SEARCH_SNAPSHOT_SYNC, TURBO_KSERVE_VOCABULARY_DIR, TURBO_KSERVE_EXCHANGE_RATES, ",
    catalog_env!(),
    "TURBO_KSERVE_TRAINING_DIR, TURBO_KSERVE_ONTOLOGY_TRAINER_SINK, TURBO_KSERVE_ONTOLOGY_TRAINER_DIR, \
TURBO_KSERVE_SINK_ENDPOINT, TURBO_KSERVE_SINK_QUEUE_ITEMS, \
TURBO_KSERVE_SINK_QUEUE_BYTES, TURBO_KSERVE_SINK_DOCUMENTS, TURBO_KSERVE_SINK_SEARCH_PROJECTION, TURBO_KSERVE_SINK_SEARCH_QUALITY, \
TURBO_KSERVE_SINK_SEARCH_QUALITY_LANGUAGE, TURBO_KSERVE_SINK_TYPED_OFFSETS, \
TURBO_KSERVE_SINK_TYPED_VIEW, TURBO_KSERVE_SINK_PII_OUTPUT, ",
    workbench_env!(),
    listeners_env!(),
);

/// The light build names itself first, and lists the bearer token and
/// trace export flags it reads too.
#[cfg(not(feature = "full"))]
pub const USAGE: &str = concat!(
    "usage: turbo-kserve (the kserve-lite build: KServe v2, Health, the Catalog and ProjectChunks; docs/kserve-lite.md) ",
    models!(),
    catalog!(),
    listeners!(),
    "[--bearer-token TOKEN | --bearer-token-file PATH ...] [--admin-bearer-token TOKEN | --admin-bearer-token-file PATH ...] \
[--otlp-endpoint URL [--otlp-protocol grpc|http/protobuf]] ",
    batching!(),
    catalog_env!(),
    "TURBO_KSERVE_BEARER_TOKENS, TURBO_KSERVE_ADMIN_BEARER_TOKENS, OTEL_EXPORTER_OTLP_ENDPOINT, OTEL_SERVICE_NAME, ",
    listeners_env!(),
);
