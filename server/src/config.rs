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
#[cfg(not(feature = "full"))]
pub(crate) use lite::refusal as lite_refusal;
pub use model::{Device, ModelById, ModelConfig, names, names_with};
#[cfg(feature = "full")]
pub(crate) use profiles::check_list as check_profiles;
#[cfg(feature = "full")]
pub use profiles::{ModelSlot, ProfileConfig, ProfileStep};
use refused::SWITCH;
pub(crate) use refused::refused;
pub use reload::Reload;
pub use usage::USAGE;
pub use workbench::{
    ENV_WORKBENCH_ALLOW, ENV_WORKBENCH_LISTEN, ENV_WORKBENCH_MANUAL_DIR, ENV_WORKBENCH_SERVER_TLS_CA,
    ENV_WORKBENCH_SERVER_TLS_CERT, ENV_WORKBENCH_SERVER_TLS_KEY, ENV_WORKBENCH_SERVER_TLS_NAME, ENV_WORKBENCH_TOKEN,
    ENV_WORKBENCH_TOKEN_FILE, ENV_WORKBENCH_USER,
};

/// The command line. The light build refuses every flag and variable of
/// a service it does not serve (`lite.rs`), so what they set stays empty.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Args {
    /// Expansion of the loopback tutorial preset, when requested.
    #[cfg(feature = "workbench")]
    pub learn: Option<learn::Learn>,
    pub listen: SocketAddr,
    /// Binary `RedactionPolicy` files, each served by its id
    /// (`--pii-policy PATH`, repeatable), loaded and converted at start.
    pub pii_policies: Vec<PathBuf>,
    /// The history of the European Central Bank's reference rates
    /// (`--exchange-rates PATH`), loaded at start.
    pub exchange_rates: Option<PathBuf>,
    pub models: Vec<ModelConfig>,
    /// The models named by id (`id=`), each one of `models` by its name,
    /// whose bundle the start fills in (catalog::by_id).
    pub by_id: Vec<ModelById>,
    /// `--accept-terms`: record missing accept-first terms for the start
    /// user in the catalog or zoo home at startup. No variable.
    pub accept_terms: bool,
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
    /// Optional user whose licence acceptances in the catalog or zoo home
    /// govern startup models (`--catalog-user USER`).
    pub catalog_user: Option<String>,
    /// The directory static models are trained into, made when absent.
    pub training_dir: Option<String>,
    /// Whether the ontology trainer's evidence store is fed over the
    /// document sink, and where it is kept (`--ontology-trainer-*`).
    #[cfg(feature = "full")]
    pub ontology: OntologyConfig,
    /// Optional TLS and mutual-TLS (mTLS) certificates for the gRPC listener.
    pub tls: Option<TlsConfig>,
    /// Optional constant-time bearer token gates (`#2346`).
    pub auth: Option<AuthConfig>,
    /// Optional HTTP listener serving Prometheus `/metrics`.
    pub metrics_listen: Option<SocketAddr>,
    /// Optional listener of the external HTTP/JSON edge (docs/http-json.md).
    pub http_listen: Option<SocketAddr>,
    /// Optional browser workbench on a port of its own
    /// (`--workbench-listen` and its options, docs/demo.md).
    #[cfg(feature = "workbench")]
    pub workbench: Option<crate::workbench::Workbench>,
    /// Which models gather concurrent `ModelInfer` calls into one device
    /// batch (`--batching`, repeatable); none is no batching.
    pub batching: Vec<BatchingConfig>,
    /// Optional OTLP trace export configuration (`--otlp-endpoint` /
    /// `OTEL_EXPORTER_OTLP_*`); off when `None`.
    pub otlp: Option<crate::otel::OtlpConfig>,
    /// Optional declarative JSON model configuration file (`--config FILE`).
    pub config_file: Option<PathBuf>,
    /// That file as the start read it, for SIGHUP and `ReloadConfig`.
    pub reload: Option<Reload>,
    /// The analysis profiles the config file defines (`profiles`, #3523),
    /// checked against the loaded models when the server loads them.
    #[cfg(feature = "full")]
    pub profiles: Vec<ProfileConfig>,
}

/// `--max-message-bytes` when absent: 64 MiB.
pub const DEFAULT_MAX_MESSAGE_BYTES: usize = 64 << 20;

/// The most `--max-message-bytes` may be: 2 GiB, the most one protobuf
/// message may be in every implementation, so a limit over it admits a
/// message a caller's own protobuf library cannot build or read. It holds
/// one message only: a stream's frames are messages of their own, so
/// `--max-stream-bytes`, which counts them all, may pass it.
pub const PROTOBUF_CEILING: u64 = 2 << 30;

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

#[cfg(feature = "full")]
pub use ontology::{ENV_ONTOLOGY_TRAINER_DIR, ENV_ONTOLOGY_TRAINER_SINK, OntologyConfig};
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
pub use vars::*;

/// The variable `--bundle-dir` reads when absent (kept here: the pin check exempts this file).
pub const ENV_BUNDLE_DIR: &str = "TURBO_KSERVE_BUNDLE_DIR";

/// The variable `--bundle-device` reads when absent.
pub const ENV_BUNDLE_DEVICE: &str = "TURBO_KSERVE_BUNDLE_DEVICE";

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

/// One parsed `--model`: its entry, and its id when it names one.
fn push_model(parsed: (ModelConfig, Option<String>), models: &mut Vec<ModelConfig>, by_id: &mut Vec<ModelById>) {
    let (model, id) = parsed;
    if let (Some(id), Some(name)) = (id, model.name()) {
        by_id.push(ModelById { name: name.to_owned(), id });
    }
    models.push(model);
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
        Self::parse_os(args, |k| std::env::var_os(k))
    }

    /// `parse` with `env` as the environment.
    pub fn parse_with(
        args: impl IntoIterator<Item = String>,
        env: impl Fn(&str) -> Option<String>,
    ) -> Result<Args, String> {
        Self::parse_os(args, |k| env(k).map(Into::into))
    }

    fn parse_os(
        args: impl IntoIterator<Item = String>,
        vars: impl Fn(&str) -> Option<std::ffi::OsString>,
    ) -> Result<Args, String> {
        // Zoo home paths need not be UTF-8. All server settings are text.
        let env = |k: &str| vars(k)?.into_string().ok();
        let (mut listen, mut metrics_listen, mut http_listen) = (None, None, None);
        let (mut otlp_endpoint, mut otlp_protocol) = (None, None);
        let (mut max_message_bytes, mut max_stream_bytes) = (None, None);
        let (mut admin, mut search_snapshot_sync) = (None, None);
        let (mut vocabulary_dir, mut training_dir, mut bundle_dir) = (None, None, None);
        #[cfg(feature = "full")]
        let (mut sink_flags, mut release_flags) = (sink::SinkFlags::default(), release::ReleaseFlags::default());
        #[cfg(feature = "full")]
        let mut ontology_flags = ontology::OntologyFlags::default();
        let mut auth_flags = auth::AuthFlags::default();
        let mut workbench_flags = workbench::WorkbenchFlags::default();
        let mut catalog_flags = catalog::CatalogFlags::default();
        let (mut pii_output_allow, mut exchange_rates) = (None, None);
        let (mut tls_cert, mut tls_key, mut tls_client_ca) = (None, None, None);
        let (mut models, mut pii_policies, mut bundle_device) = (Vec::new(), Vec::new(), None);
        let (mut config_file, mut by_id, mut accept_terms) = (None, Vec::new(), false);
        let mut batching = Vec::new();
        #[cfg(feature = "workbench")]
        let (mut preset, mut learn) = (learn::Flags::default(), None);
        let mut it: std::collections::VecDeque<_> = args.into_iter().collect();
        loop {
            #[cfg(feature = "workbench")]
            if it.is_empty() && learn.is_none() {
                learn = preset.expand(&mut it)?;
            }
            let Some(a) = it.pop_front() else { break };
            let (flag, inline) = match a.split_once('=') {
                Some((f, v)) if f.starts_with("--") => (f.to_string(), Some(v.to_string())),
                _ => (a.clone(), None),
            };
            #[cfg(feature = "workbench")]
            if preset.take(&flag, inline.is_some())? {
                continue;
            }
            let mut value = || inline.clone().or_else(|| it.pop_front()).ok_or_else(|| format!("{flag} needs a value"));
            #[cfg(not(feature = "full"))]
            lite::refuse_flag(&flag)?;
            #[cfg(feature = "full")]
            if sink_flags.take(&flag, inline.is_some(), &mut value)?
                || release_flags.take(&flag, inline.is_some(), &mut value)?
                || ontology_flags.take(&flag, inline.is_some(), &mut value)?
            {
                continue;
            }
            if auth_flags.take(&flag, &mut value)?
                || workbench_flags.take(&flag, &mut value)?
                || catalog_flags.take(&flag, inline.is_some(), &mut value)?
            {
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
                "--model" => push_model(ModelConfig::parse_any(&value()?)?, &mut models, &mut by_id),
                "--accept-terms" => {
                    if inline.is_some() || std::mem::replace(&mut accept_terms, true) {
                        return Err("--accept-terms takes no value and may be given once".into());
                    }
                }
                "--pii-policy" => pii_policies.push(pii::policy_path(value()?)?),
                "--exchange-rates" => path_once(&flag, value()?, &mut exchange_rates)?,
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
                "--vocabulary-dir" => path_once(&flag, value()?, &mut vocabulary_dir)?,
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
        // A local lesson must not load the deployment's models or write
        // to its store. Explicit flags still go through the usual parser.
        #[cfg(feature = "workbench")]
        let env = |key: &str| {
            if learn.is_some()
                && matches!(
                    key,
                    ENV_CONFIG
                        | ENV_MODELS
                        | ENV_BUNDLE_DIR
                        | ENV_BUNDLE_DEVICE
                        | ENV_CATALOG_DATA
                        | ENV_CATALOG_STORE
                        | ENV_CATALOG_INDEX
                        | ENV_CATALOG_PREFETCH
                )
            {
                None
            } else {
                env(key)
            }
        };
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
                push_model(
                    ModelConfig::parse_any(m).map_err(|e| format!("{ENV_MODELS}: {e}"))?,
                    &mut models,
                    &mut by_id,
                );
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
        if max_message_bytes as u64 > PROTOBUF_CEILING {
            return Err(format!(
                "--max-message-bytes {max_message_bytes} is over protobuf's {PROTOBUF_CEILING}-byte ceiling (2 GiB)"
            ));
        }
        if max_stream_bytes < max_message_bytes as u64 {
            return Err(format!("max stream bytes {max_stream_bytes} is under max message bytes {max_message_bytes}"));
        }
        let switch = |slot: Option<bool>, k: &str| match slot {
            Some(on) => Ok(Some(on)),
            None => env(k).filter(|v| !v.is_empty()).map(|v| switch_value(k, &v)).transpose(),
        };
        let admin = switch(admin, ENV_ADMIN)?.unwrap_or(false);
        let search_snapshot_sync = switch(search_snapshot_sync, ENV_SEARCH_SNAPSHOT_SYNC)?;
        vocabulary_dir = from_env(vocabulary_dir, ENV_VOCABULARY_DIR);
        training_dir = from_env(training_dir, ENV_TRAINING_DIR);
        let exchange_rates = from_env(exchange_rates, ENV_EXCHANGE_RATES).map(PathBuf::from);
        let cat = catalog_flags.resolve(&env, || turbo_zoo::Home::from_vars(&vars).is_some())?;
        let zoo = cat.zoo;
        #[cfg(feature = "full")]
        let (sink, sink_search_projection) = sink_flags.resolve(env)?;
        #[cfg(feature = "full")]
        let ontology = ontology_flags.resolve(env)?;
        let pii_output = pii::resolve(pii_output_allow, env)?;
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
        let (pii_release, pii_encryption_keys) = release_flags.resolve(env, tls.as_ref())?;
        let auth = auth_flags.resolve(&env)?;
        #[cfg(feature = "workbench")]
        let workbench = workbench_flags.resolve(&env, tls.as_ref())?;
        #[cfg(not(feature = "workbench"))]
        workbench_flags.refuse_env(&env)?;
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
        let lists = (&mut models, &mut batching, &mut by_id);
        let read =
            config_file.as_deref().map(|p| Reload::read(p, max_message_bytes, accept_terms, admin || zoo, lists));
        let (reload, profiles) = read.transpose()?.unzip();
        #[cfg(feature = "full")]
        let profiles = profiles.unwrap_or_default();
        #[cfg(not(feature = "full"))]
        let _ = profiles;
        if let Some(dir) = &bundle_dir {
            bundles::discover(dir, bundle_device, &mut models)?;
        }
        let listen = listen.ok_or("--listen is required")?;
        names_with(&models, admin || zoo)?;
        batching::distinct(&batching)?;
        let otlp = crate::otel::OtlpConfig::resolve(otlp_endpoint, otlp_protocol, env)?;
        let parsed = Args {
            #[cfg(feature = "workbench")]
            learn,
            listen,
            models,
            by_id,
            accept_terms,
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
            catalog_dir: cat.dir,
            catalog_index: cat.index,
            catalog_store: cat.store,
            catalog_data: cat.data,
            zoo,
            catalog_prefetch: cat.prefetch,
            catalog_user: cat.user,
            training_dir,
            #[cfg(feature = "full")]
            ontology,
            tls,
            auth,
            metrics_listen,
            http_listen,
            #[cfg(feature = "workbench")]
            workbench,
            pii_policies,
            exchange_rates,
            batching,
            otlp,
            config_file,
            reload,
            #[cfg(feature = "full")]
            profiles,
        };
        #[cfg(feature = "workbench")]
        if parsed.learn.is_some() {
            learn::Learn::check(&parsed)?;
        }
        Ok(parsed)
    }
}

mod auth;
mod batching;
mod bundles;
mod catalog;
pub mod file;
#[cfg(feature = "workbench")]
mod learn;
#[cfg(not(feature = "full"))]
mod lite;
mod model;
#[cfg(feature = "full")]
mod ontology;
mod pii;
#[cfg(feature = "full")]
mod profiles;
mod refused;
#[cfg(feature = "full")]
mod release;
mod reload;
#[cfg(feature = "full")]
mod sink;
mod unknown;
mod usage;
mod vars;
mod workbench;

#[cfg(all(test, feature = "full"))]
mod tests;
