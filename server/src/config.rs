//! The server's configuration (docs/kserve.md, Serving a bundle), from the
//! command line and the environment: one `--model` per model,
//! `bundle=PATH,device=cpu|BACKEND:N|INDEX|select,sessions=N[,name=NAME][,precision=P][,max_batch=N][,max_seq=N]`.

use std::net::SocketAddr;
use std::path::PathBuf;

pub use crate::auth::AuthConfig;
pub use crate::tls::TlsConfig;
pub use auth::{ENV_ADMIN_BEARER_TOKENS, ENV_BEARER_TOKENS};
pub use batching::{BatchingConfig, DEFAULT_MAX_QUEUED_ROWS, ENV_BATCHING, distinct as distinct_batching};
pub use file::{ENV_CONFIG, FileConfig};
#[cfg(not(feature = "full"))]
use lite::profiles;
pub use model::{Device, ModelConfig, names, names_with};
#[cfg(feature = "full")]
pub(crate) use profiles::check_list as check_profiles;
#[cfg(feature = "full")]
pub use profiles::{ModelSlot, ProfileConfig, ProfileStep};
use refused::SWITCH;
pub(crate) use refused::refused;

/// The command line. The light build refuses every flag and variable of
/// a service it does not serve (`lite.rs`), so what they set stays empty.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Args {
    pub listen: SocketAddr,
    /// Binary `RedactionPolicy` files, each served by its id
    /// (`--pii-policy PATH`, repeatable), loaded and converted at start.
    pub pii_policies: Vec<PathBuf>,
    pub models: Vec<ModelConfig>,
    /// The largest request message gRPC reads.
    pub max_message_bytes: usize,
    /// The most bytes one call's request carries in all.
    pub max_stream_bytes: u64,
    /// Whether the admin calls, LoadBundle and UnloadBundle, are served.
    pub admin: bool,
    /// Optional startup override for the snapshot syncs, which are off by default.
    pub search_snapshot_sync: Option<bool>,
    /// The vocabulary store's directory, made when absent.
    pub vocabulary_dir: Option<String>,
    /// Where completed analysis documents are forwarded, and the queue's
    /// bounds.
    #[cfg(feature = "full")]
    pub sink: Option<crate::sink::SinkConfig>,
    /// Optional one-pass search projection on sink document items
    /// (`--sink-search-projection`), measuring its per-view quality
    /// summaries with `--sink-search-quality`.
    #[cfg(feature = "full")]
    pub sink_search_projection: Option<crate::sink::SinkSearch>,
    /// What a request's PiiOutputOptions may turn on (`--pii-output-allow`).
    pub pii_output: crate::results::disclosure::PiiOutputPolicy,
    /// PII value release to granted services (`--pii-grant`, #1909).
    #[cfg(feature = "full")]
    pub pii_release: Option<crate::release::ReleaseConfig>,
    /// `--pii-encryption-key` without a grant (#2111): the keys of the
    /// redaction policies' AES-256-GCM and FF1 arms. With a grant they are
    /// `pii_release`'s and this is empty.
    #[cfg(feature = "full")]
    pub pii_encryption_keys: Vec<crate::release::keys::TokenKeyFile>,
    /// The model catalog's zoo home, and the index it serves when not the
    /// built-in one.
    pub catalog_dir: Option<String>,
    pub catalog_index: Option<String>,
    /// The store the catalog reads first and fills: `file:///dir` or
    /// `s3://bucket/prefix`.
    pub catalog_store: Option<String>,
    /// The data directory, in place of a store, that also holds the acceptances.
    pub catalog_data: Option<String>,
    /// Zoo mode: any user records their own acceptance and installs what
    /// they are permitted, a read fetches a permitted artifact not yet in
    /// the cache, and the server may start with no model.
    pub zoo: bool,
    /// `--catalog-prefetch permissive`: install every permissive artifact
    /// in the background at start.
    pub catalog_prefetch: bool,
    /// The directory static models are trained into, made when absent.
    pub training_dir: Option<String>,
    /// Optional TLS and mutual-TLS (mTLS) certificates for the gRPC listener.
    pub tls: Option<TlsConfig>,
    /// Optional constant-time bearer token gates (`#2346`).
    pub auth: Option<AuthConfig>,
    /// Optional HTTP listener serving Prometheus `/metrics`.
    pub metrics_listen: Option<SocketAddr>,
    /// Optional listener of the external HTTP/JSON edge (docs/http-json.md).
    pub http_listen: Option<SocketAddr>,
    /// Which models gather concurrent `ModelInfer` calls into one device
    /// batch (`--batching`, repeatable); none is no batching.
    pub batching: Vec<BatchingConfig>,
    /// Optional OTLP trace export configuration (`--otlp-endpoint` /
    /// `OTEL_EXPORTER_OTLP_*`); off when `None`.
    pub otlp: Option<crate::otel::OtlpConfig>,
    /// Optional declarative JSON model configuration file (`--config FILE`).
    pub config_file: Option<PathBuf>,
    /// The analysis profiles the config file defines (`profiles`, #3523),
    /// checked against the loaded models when the server loads them.
    #[cfg(feature = "full")]
    pub profiles: Vec<ProfileConfig>,
}

/// `--max-message-bytes` when absent: 64 MiB.
pub const DEFAULT_MAX_MESSAGE_BYTES: usize = 64 << 20;

/// `--max-stream-bytes` when absent: 2 GiB, the most one call's request
/// carries in all, frames and their prefixes included. Past one message's
/// limit, a request arrives as a client stream of frames.
pub const DEFAULT_MAX_STREAM_BYTES: u64 = 2 << 30;

/// The payload one frame of a large client-streaming upload should carry
/// (`IndexDocuments`, `ImportDictionary`, `LearnVocabulary`,
/// `AnalyzeStream`, `StreamDocuments`): well under the message limit, and
/// what the server holds of a stream at a time.
pub const FRAME_BYTES: usize = 4 << 20;

/// The largest reply message sent: 256 MiB, or the request limit when
/// that is larger. One reply can outgrow its request (a typed document or
/// formatted document for a long text, a large inference batch); every
/// limit stays under protobuf's 2 GiB.
pub fn max_reply_bytes(max_message_bytes: usize) -> usize {
    max_message_bytes.max(256 << 20)
}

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
pub use pii::ENV_PII_OUTPUT_ALLOW;
#[cfg(feature = "full")]
pub use release::{
    ENV_PII_AUDIT_ENDPOINT, ENV_PII_AUDIT_TIMEOUT_MS, ENV_PII_GRANTS, ENV_PII_REQUIRE_RECORDED_POLICY,
    ENV_PII_TOKEN_KEY_ACTIVE, ENV_PII_TOKEN_KEYS,
};
#[cfg(feature = "full")]
pub use sink::{
    ENV_SINK_DOCUMENTS, ENV_SINK_ENDPOINT, ENV_SINK_PII_OUTPUT, ENV_SINK_QUEUE_BYTES, ENV_SINK_QUEUE_ITEMS,
    ENV_SINK_TYPED_OFFSETS, ENV_SINK_TYPED_VIEW,
};
pub const ENV_TLS_CERT: &str = "TURBO_KSERVE_TLS_CERT";
pub const ENV_TLS_KEY: &str = "TURBO_KSERVE_TLS_KEY";
pub const ENV_TLS_CLIENT_CA: &str = "TURBO_KSERVE_TLS_CLIENT_CA";
pub const ENV_METRICS_LISTEN: &str = "TURBO_KSERVE_METRICS_LISTEN";
pub const ENV_HTTP_LISTEN: &str = "TURBO_KSERVE_HTTP_LISTEN";

pub const USAGE: &str = "usage: turbo-kserve --listen ADDR:PORT [--config FILE] [--model bundle=PATH,device=cpu|BACKEND:N|INDEX|select,sessions=N\
[,name=NAME][,precision=PRECISION_MODEL|PRECISION_FASTEST|PRECISION_EXACT][,max_batch=N][,max_seq=N] ...] \
[--bundle-dir DIR [--bundle-device DEVICE]] [--max-message-bytes N] [--max-stream-bytes N] [--admin] [--search-snapshot-sync true|false] [--vocabulary-dir PATH] [--catalog-dir PATH [--catalog-index FILE] [--catalog-store URL | --catalog-data DIR] [--catalog-prefetch permissive] [--zoo]] \
[--training-dir PATH] [--sink-endpoint URI [--sink-queue-items N] [--sink-queue-bytes N] [--sink-documents] [--sink-search-projection [--sink-search-quality]] \
[--sink-typed-offsets utf8|utf16|code-point [--sink-typed-view N]] [--sink-pii-output LIST]] \
[--pii-output-allow none|rewritten-text,full-text,detail] \
[--tls-cert PATH --tls-key PATH [--tls-client-ca PATH]] [--metrics-listen ADDR:PORT] [--http-listen ADDR:PORT] [--pii-policy PATH ...] \
[--batching [model=NAME,]max_queue_delay_us=N[,preferred_batch_sizes=A:B:C][,max_queued_rows=N] ...]\n\
environment: TURBO_KSERVE_LISTEN, TURBO_KSERVE_CONFIG, TURBO_KSERVE_MODELS (--model values separated by `;`), \
TURBO_KSERVE_BUNDLE_DIR, TURBO_KSERVE_BUNDLE_DEVICE, TURBO_KSERVE_MAX_MESSAGE_BYTES, TURBO_KSERVE_MAX_STREAM_BYTES, TURBO_KSERVE_ADMIN, TURBO_KSERVE_SEARCH_SNAPSHOT_SYNC, TURBO_KSERVE_VOCABULARY_DIR, \
TURBO_KSERVE_CATALOG_DIR, TURBO_KSERVE_CATALOG_INDEX, TURBO_KSERVE_CATALOG_STORE, TURBO_KSERVE_CATALOG_DATA, TURBO_KSERVE_CATALOG_PREFETCH, TURBO_KSERVE_ZOO, TURBO_KSERVE_TRAINING_DIR, TURBO_KSERVE_SINK_ENDPOINT, TURBO_KSERVE_SINK_QUEUE_ITEMS, \
TURBO_KSERVE_SINK_QUEUE_BYTES, TURBO_KSERVE_SINK_DOCUMENTS, TURBO_KSERVE_SINK_TYPED_OFFSETS, \
TURBO_KSERVE_SINK_TYPED_VIEW, TURBO_KSERVE_SINK_PII_OUTPUT, TURBO_KSERVE_PII_OUTPUT_ALLOW, TURBO_KSERVE_TLS_CERT, TURBO_KSERVE_TLS_KEY, TURBO_KSERVE_TLS_CLIENT_CA, \
TURBO_KSERVE_METRICS_LISTEN, TURBO_KSERVE_HTTP_LISTEN, TURBO_KSERVE_BATCHING (--batching values separated by `;`); \
a flag on the command line replaces its variable";

/// Sets a path flag's value, given once and not empty.
fn path_once(flag: &str, v: String, slot: &mut Option<String>) -> Result<(), String> {
    if v.is_empty() || slot.replace(v).is_some() {
        return Err(format!("{flag} needs a path and may be given once"));
    }
    Ok(())
}

/// A flag's value, given once.
fn once(flag: &str, v: String, slot: &mut Option<String>) -> Result<(), String> {
    if v.is_empty() || slot.replace(v).is_some() {
        return Err(format!("{flag} needs a value and may be given once"));
    }
    Ok(())
}

fn switch_value(name: &str, value: &str) -> Result<bool, String> {
    match value {
        "1" | "true" | "yes" => Ok(true),
        "0" | "false" | "no" => Ok(false),
        _ => Err(refused(name, value, SWITCH)),
    }
}

impl Args {
    /// The command line, with the process environment filling in what it
    /// leaves out.
    pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Args, String> {
        Args::parse_with(args, |k| std::env::var(k).ok())
    }

    /// `parse` with `env` as the environment.
    pub fn parse_with(
        args: impl IntoIterator<Item = String>,
        env: impl Fn(&str) -> Option<String>,
    ) -> Result<Args, String> {
        let (mut listen, mut metrics_listen, mut http_listen) = (None, None, None);
        let (mut otlp_endpoint, mut otlp_protocol) = (None, None);
        let (mut max_message_bytes, mut max_stream_bytes) = (None, None);
        let (mut admin, mut zoo, mut search_snapshot_sync) = (None, None, None);
        let (mut vocabulary_dir, mut training_dir, mut bundle_dir) = (None, None, None);
        #[cfg(feature = "full")]
        let (mut sink_flags, mut release_flags) = (sink::SinkFlags::default(), release::ReleaseFlags::default());
        let mut auth_flags = auth::AuthFlags::default();
        let (mut catalog_dir, mut catalog_index, mut catalog_store, mut catalog_data) = (None, None, None, None);
        let (mut catalog_prefetch, mut pii_output_allow) = (None, None);
        let (mut tls_cert, mut tls_key, mut tls_client_ca) = (None, None, None);
        let (mut models, mut pii_policies, mut bundle_device) = (Vec::new(), Vec::new(), None);
        let mut config_file = None;
        let mut batching = Vec::new();
        let mut it = args.into_iter();
        while let Some(a) = it.next() {
            let (flag, inline) = match a.split_once('=') {
                Some((f, v)) if f.starts_with("--") => (f.to_string(), Some(v.to_string())),
                _ => (a.clone(), None),
            };
            let mut value = || inline.clone().or_else(|| it.next()).ok_or_else(|| format!("{flag} needs a value"));
            #[cfg(not(feature = "full"))]
            lite::refuse_flag(&flag)?;
            #[cfg(feature = "full")]
            if sink_flags.take(&flag, inline.is_some(), &mut value)?
                || release_flags.take(&flag, inline.is_some(), &mut value)?
            {
                continue;
            }
            if auth_flags.take(&flag, &mut value)? {
                continue;
            }
            match flag.as_str() {
                "--listen" => {
                    let v = value()?;
                    let addr = v.parse().map_err(|_| refused("--listen", &v, "ADDR:PORT"))?;
                    if listen.replace(addr).is_some() {
                        return Err("--listen given twice".into());
                    }
                }
                "--config" => path_once(&flag, value()?, &mut config_file)?,
                "--model" => models.push(ModelConfig::parse(&value()?)?),
                "--pii-policy" => pii_policies.push(pii::policy_path(value()?)?),
                "--batching" => batching.push(BatchingConfig::parse(&value()?)?),
                "--bundle-dir" => {
                    let v = value()?;
                    if v.is_empty() {
                        return Err("--bundle-dir: path is empty".into());
                    }
                    if bundle_dir.replace(v).is_some() {
                        return Err("--bundle-dir given twice".into());
                    }
                }
                "--bundle-device" => once(&flag, value()?, &mut bundle_device)?,
                "--admin" => {
                    if inline.is_some() || admin.replace(true).is_some() {
                        return Err("--admin takes no value and may be given once".into());
                    }
                }
                "--search-snapshot-sync" => {
                    if search_snapshot_sync.replace(switch_value(&flag, &value()?)?).is_some() {
                        return Err("--search-snapshot-sync given twice".into());
                    }
                }
                "--zoo" => {
                    if inline.is_some() || zoo.replace(true).is_some() {
                        return Err("--zoo takes no value and may be given once".into());
                    }
                }
                "--vocabulary-dir" => path_once(&flag, value()?, &mut vocabulary_dir)?,
                "--catalog-dir" => path_once(&flag, value()?, &mut catalog_dir)?,
                "--catalog-index" => path_once(&flag, value()?, &mut catalog_index)?,
                "--catalog-store" => once(&flag, value()?, &mut catalog_store)?,
                "--catalog-data" => path_once(&flag, value()?, &mut catalog_data)?,
                "--catalog-prefetch" => once(&flag, value()?, &mut catalog_prefetch)?,
                "--training-dir" => path_once(&flag, value()?, &mut training_dir)?,
                "--pii-output-allow" => once(&flag, value()?, &mut pii_output_allow)?,
                "--tls-cert" => path_once(&flag, value()?, &mut tls_cert)?,
                "--tls-key" => path_once(&flag, value()?, &mut tls_key)?,
                "--tls-client-ca" => path_once(&flag, value()?, &mut tls_client_ca)?,
                "--metrics-listen" => {
                    let v = value()?;
                    let addr = v.parse().map_err(|_| refused("--metrics-listen", &v, "ADDR:PORT"))?;
                    if metrics_listen.replace(addr).is_some() {
                        return Err("--metrics-listen given twice".into());
                    }
                }
                "--http-listen" => {
                    let v = value()?;
                    let addr = v.parse().map_err(|_| refused("--http-listen", &v, "ADDR:PORT"))?;
                    if http_listen.replace(addr).is_some() {
                        return Err("--http-listen given twice".into());
                    }
                }
                "--otlp-endpoint" => once(&flag, value()?, &mut otlp_endpoint)?,
                "--otlp-protocol" => once(&flag, value()?, &mut otlp_protocol)?,
                "--max-message-bytes" => {
                    let v = value()?;
                    let n: usize = v.parse().map_err(|_| refused("--max-message-bytes", &v, "a byte count"))?;
                    if max_message_bytes.replace(n).is_some() {
                        return Err("--max-message-bytes given twice".into());
                    }
                }
                "--max-stream-bytes" => {
                    let v = value()?;
                    let n: u64 = v.parse().map_err(|_| refused("--max-stream-bytes", &v, "a byte count"))?;
                    if max_stream_bytes.replace(n).is_some() {
                        return Err("--max-stream-bytes given twice".into());
                    }
                }
                _ => return Err(unknown::unknown_argument(&flag, inline.is_some())),
            }
        }
        #[cfg(not(feature = "full"))]
        lite::refuse_env(&env)?;
        let from_env = |slot: Option<String>, k: &str| slot.or_else(|| env(k).filter(|v| !v.is_empty()));
        if listen.is_none()
            && let Some(v) = env(ENV_LISTEN).filter(|v| !v.is_empty())
        {
            listen = Some(v.parse().map_err(|_| refused(ENV_LISTEN, &v, "ADDR:PORT"))?);
        }
        if models.is_empty()
            && let Some(v) = env(ENV_MODELS)
        {
            for m in v.split(';').map(str::trim).filter(|m| !m.is_empty()) {
                models.push(ModelConfig::parse(m).map_err(|e| format!("{ENV_MODELS}: {e}"))?);
            }
        }
        bundle_dir = from_env(bundle_dir, ENV_BUNDLE_DIR);
        bundle_device = from_env(bundle_device, ENV_BUNDLE_DEVICE);
        if max_message_bytes.is_none()
            && let Some(v) = env(ENV_MAX_MESSAGE_BYTES).filter(|v| !v.is_empty())
        {
            max_message_bytes = Some(v.parse().map_err(|_| refused(ENV_MAX_MESSAGE_BYTES, &v, "a byte count"))?);
        }
        let max_message_bytes = max_message_bytes.unwrap_or(DEFAULT_MAX_MESSAGE_BYTES);
        if max_stream_bytes.is_none()
            && let Some(v) = env(ENV_MAX_STREAM_BYTES).filter(|v| !v.is_empty())
        {
            max_stream_bytes = Some(v.parse().map_err(|_| refused(ENV_MAX_STREAM_BYTES, &v, "a byte count"))?);
        }
        let max_stream_bytes = max_stream_bytes.unwrap_or(DEFAULT_MAX_STREAM_BYTES);
        if max_stream_bytes < max_message_bytes as u64 {
            return Err(format!("max stream bytes {max_stream_bytes} is under max message bytes {max_message_bytes}"));
        }
        let switch = |slot: Option<bool>, k: &str| match slot {
            Some(on) => Ok(Some(on)),
            None => env(k).filter(|v| !v.is_empty()).map(|v| switch_value(k, &v)).transpose(),
        };
        let admin = switch(admin, ENV_ADMIN)?.unwrap_or(false);
        let zoo = switch(zoo, ENV_ZOO)?.unwrap_or(false);
        let search_snapshot_sync = switch(search_snapshot_sync, ENV_SEARCH_SNAPSHOT_SYNC)?;
        vocabulary_dir = from_env(vocabulary_dir, ENV_VOCABULARY_DIR);
        catalog_dir = from_env(catalog_dir, ENV_CATALOG_DIR);
        catalog_index = from_env(catalog_index, ENV_CATALOG_INDEX);
        training_dir = from_env(training_dir, ENV_TRAINING_DIR);
        catalog_store = from_env(catalog_store, ENV_CATALOG_STORE);
        catalog_data = from_env(catalog_data, ENV_CATALOG_DATA);
        let catalog_prefetch = match from_env(catalog_prefetch, ENV_CATALOG_PREFETCH) {
            None => false,
            Some(v) if v == "permissive" => true,
            Some(v) => return Err(refused("--catalog-prefetch", &v, "permissive, the one mode")),
        };
        let needs_dir = [
            ("--catalog-index", catalog_index.is_some()),
            ("--catalog-store", catalog_store.is_some()),
            ("--catalog-data", catalog_data.is_some()),
            ("--catalog-prefetch", catalog_prefetch),
            ("--zoo", zoo),
        ];
        if let Some((flag, _)) = needs_dir.iter().find(|(_, set)| *set && catalog_dir.is_none()) {
            return Err(format!("{flag} needs --catalog-dir"));
        }
        if catalog_store.is_some() && catalog_data.is_some() {
            return Err("--catalog-store and --catalog-data are two stores; give one".into());
        }
        #[cfg(feature = "full")]
        let (sink, sink_search_projection) = sink_flags.resolve(&env)?;
        let pii_output = pii::resolve(pii_output_allow, &env)?;
        #[cfg(feature = "full")]
        if let Some(s) = &sink
            && !pii_output.allows(&s.pii_output)
        {
            return Err("--sink-pii-output asks for more than --pii-output-allow allows".into());
        }
        tls_cert = from_env(tls_cert, ENV_TLS_CERT);
        tls_key = from_env(tls_key, ENV_TLS_KEY);
        tls_client_ca = from_env(tls_client_ca, ENV_TLS_CLIENT_CA);
        let tls = match (tls_cert, tls_key, tls_client_ca) {
            (None, None, None) => None,
            (Some(cert), Some(key), ca) => {
                Some(TlsConfig { cert: PathBuf::from(cert), key: PathBuf::from(key), client_ca: ca.map(PathBuf::from) })
            }
            (None, None, Some(_)) => return Err("--tls-client-ca needs --tls-cert and --tls-key".into()),
            _ => return Err("--tls-cert and --tls-key must be given together".into()),
        };
        #[cfg(feature = "full")]
        let (pii_release, pii_encryption_keys) = release_flags.resolve(&env, tls.as_ref())?;
        let auth = auth_flags.resolve(&env)?;
        if metrics_listen.is_none()
            && let Some(v) = env(ENV_METRICS_LISTEN).filter(|v| !v.is_empty())
        {
            metrics_listen = Some(v.parse().map_err(|_| refused(ENV_METRICS_LISTEN, &v, "ADDR:PORT"))?);
        }
        if http_listen.is_none()
            && let Some(v) = env(ENV_HTTP_LISTEN).filter(|v| !v.is_empty())
        {
            http_listen = Some(v.parse().map_err(|_| refused(ENV_HTTP_LISTEN, &v, "ADDR:PORT"))?);
        }
        let bundle_device = match bundle_device {
            Some(_) if bundle_dir.is_none() => return Err("--bundle-device needs --bundle-dir".into()),
            Some(v) => Device::parse(&v).map_err(|e| e.replace("--model device", "--bundle-device"))?,
            None => Device::Position(0),
        };
        let mut batching = batching::resolve(batching, &env)?;
        let config_file = from_env(config_file, ENV_CONFIG).map(PathBuf::from);
        #[cfg(feature = "full")]
        let mut profiles = Vec::new();
        if let Some(path) = &config_file {
            #[cfg_attr(not(feature = "full"), allow(unused_mut))]
            let mut loaded = file::load(path, max_message_bytes)?;
            #[cfg(feature = "full")]
            {
                profiles = std::mem::take(&mut loaded.profiles);
            }
            file::merge_into(loaded, &mut models, &mut batching)?;
        }
        if let Some(dir) = &bundle_dir {
            bundles::discover(dir, bundle_device, &mut models)?;
        }
        let listen = listen.ok_or("--listen is required")?;
        names_with(&models, admin || zoo)?;
        batching::distinct(&batching)?;
        let otlp = crate::otel::OtlpConfig::resolve(otlp_endpoint, otlp_protocol, &env)?;
        Ok(Args {
            listen,
            models,
            max_message_bytes,
            max_stream_bytes,
            admin,
            search_snapshot_sync,
            vocabulary_dir,
            #[cfg(feature = "full")]
            sink,
            #[cfg(feature = "full")]
            sink_search_projection,
            pii_output,
            #[cfg(feature = "full")]
            pii_release,
            #[cfg(feature = "full")]
            pii_encryption_keys,
            catalog_dir,
            catalog_index,
            catalog_store,
            catalog_data,
            zoo,
            catalog_prefetch,
            training_dir,
            tls,
            auth,
            metrics_listen,
            http_listen,
            pii_policies,
            batching,
            otlp,
            config_file,
            #[cfg(feature = "full")]
            profiles,
        })
    }
}

mod auth;
mod batching;
mod bundles;
pub mod file;
#[cfg(not(feature = "full"))]
mod lite;
mod model;
mod pii;
#[cfg(feature = "full")]
mod profiles;
mod refused;
#[cfg(feature = "full")]
mod release;
#[cfg(feature = "full")]
mod sink;
mod unknown;

#[cfg(all(test, feature = "full"))]
mod tests;
