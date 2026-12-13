//! The environment variables the server reads, each what the flag of
//! the same name is when the flag is absent.

/// The variable `--admin` reads when absent.
pub const ENV_ADMIN: &str = "TURBO_KSERVE_ADMIN";

/// The variable `--catalog-prefetch` reads when absent.
pub const ENV_CATALOG_PREFETCH: &str = "TURBO_KSERVE_CATALOG_PREFETCH";

/// The variable `--zoo` reads when absent.
pub const ENV_ZOO: &str = "TURBO_KSERVE_ZOO";

/// The variable `--bundle-dir` reads when absent.
pub const ENV_BUNDLE_DIR: &str = "TURBO_KSERVE_BUNDLE_DIR";

/// The variable `--bundle-device` reads when absent.
pub const ENV_BUNDLE_DEVICE: &str = "TURBO_KSERVE_BUNDLE_DEVICE";

/// The environment variables, each what the flag of the same name is when
/// the flag is absent. `TURBO_KSERVE_MODELS` holds `--model` values
/// separated by `;`, and is read only when no `--model` is given.
pub const ENV_LISTEN: &str = "TURBO_KSERVE_LISTEN";
pub const ENV_MODELS: &str = "TURBO_KSERVE_MODELS";
pub const ENV_MAX_MESSAGE_BYTES: &str = "TURBO_KSERVE_MAX_MESSAGE_BYTES";
pub const ENV_MAX_STREAM_BYTES: &str = "TURBO_KSERVE_MAX_STREAM_BYTES";
pub const ENV_SEARCH_SNAPSHOT_SYNC: &str = "TURBO_KSERVE_SEARCH_SNAPSHOT_SYNC";
pub const ENV_VOCABULARY_DIR: &str = "TURBO_KSERVE_VOCABULARY_DIR";
pub const ENV_CATALOG_DIR: &str = "TURBO_KSERVE_CATALOG_DIR";
pub const ENV_CATALOG_INDEX: &str = "TURBO_KSERVE_CATALOG_INDEX";
pub const ENV_CATALOG_STORE: &str = "TURBO_KSERVE_CATALOG_STORE";
pub const ENV_CATALOG_DATA: &str = "TURBO_KSERVE_CATALOG_DATA";
pub const ENV_TRAINING_DIR: &str = "TURBO_KSERVE_TRAINING_DIR";
pub const ENV_TLS_CERT: &str = "TURBO_KSERVE_TLS_CERT";
pub const ENV_TLS_KEY: &str = "TURBO_KSERVE_TLS_KEY";
pub const ENV_TLS_CLIENT_CA: &str = "TURBO_KSERVE_TLS_CLIENT_CA";
pub const ENV_METRICS_LISTEN: &str = "TURBO_KSERVE_METRICS_LISTEN";
pub const ENV_HTTP_LISTEN: &str = "TURBO_KSERVE_HTTP_LISTEN";
