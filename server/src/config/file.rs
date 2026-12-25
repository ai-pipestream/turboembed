//! Declarative JSON model configuration (`--config FILE`, `TURBO_KSERVE_CONFIG`).
//!
//! Reads a strict RFC 8259 JSON document using `crate::edge::json::Reader`
//! with no external JSON crate. The file is read at startup, and again on
//! SIGHUP or `ReloadConfig` ([`super::Reload`]), and held to
//! `--max-message-bytes`, the same bound a JSON request body is held to
//! before that reader sees it. Unknown keys, duplicate keys, invalid values,
//! and model or batching collisions with CLI flags are refused at parse time.
//! The optional `profiles` array defines analysis profiles (#3523), read in
//! `super::profiles`.

use std::io::Read as _;
use std::path::Path;

use super::batching::BatchingConfig;
use super::model::{Device, ModelById, ModelConfig, default_model_name, model_id, parse_precision};
use super::profiles::{self, ProfileConfig};
use crate::edge::json::{Bad, Read, Reader};

/// The environment variable `--config` reads when absent.
pub const ENV_CONFIG: &str = "TURBO_KSERVE_CONFIG";

/// The keys a config file may hold, and the refusal of a file with no
/// models. The light build refuses `profiles` by name, so neither of its
/// messages points at that key.
#[cfg(feature = "full")]
const KEYS: &str = "`models`, `batching` or `profiles`";
#[cfg(not(feature = "full"))]
const KEYS: &str = "`models` or `batching`";
#[cfg(feature = "full")]
const MODELS_REQUIRED: &str = "`models` is required (or `profiles`, when the flags name the models)";
#[cfg(not(feature = "full"))]
const MODELS_REQUIRED: &str = "`models` is required";

/// The parsed contents of one `--config FILE` document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileConfig {
    pub models: Vec<ModelConfig>,
    /// The models the file names by `id`, each one of `models` by name.
    pub by_id: Vec<ModelById>,
    pub batching: Vec<BatchingConfig>,
    /// The operator's analysis profiles, in file order.
    pub profiles: Vec<ProfileConfig>,
}

/// Reads and parses a declarative JSON model configuration file from disk.
///
/// `limit` is `--max-message-bytes`. A longer file is refused before the
/// rest of its bytes are parsed. A directory or other non-file is refused
/// before it is read.
pub fn load(path: &Path, limit: usize) -> Result<FileConfig, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("--config {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("--config {}: not a regular file", path.display()));
    }
    if meta.len() > limit as u64 {
        return Err(format!(
            "--config {}: file is {} bytes, over the limit of {limit} bytes",
            path.display(),
            meta.len()
        ));
    }
    let file = std::fs::File::open(path).map_err(|e| format!("--config {}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    // One past the limit, so a file that grew after the metadata check is
    // still refused without reading the rest.
    let cap = (limit as u64).saturating_add(1);
    file.take(cap).read_to_end(&mut bytes).map_err(|e| format!("--config {}: {e}", path.display()))?;
    if bytes.len() > limit {
        return Err(format!("--config {}: file is over the limit of {limit} bytes", path.display()));
    }
    parse(&bytes).map_err(|e| format!("--config {}: {e}", path.display()))
}

/// Parses a declarative JSON model configuration from UTF-8 bytes.
pub fn parse(bytes: &[u8]) -> Result<FileConfig, String> {
    let mut r = Reader::new(bytes).map_err(|Bad(m)| m)?;
    let mut models: Option<Vec<FileModel>> = None;
    let mut default_batching: Option<BatchingConfig> = None;
    let mut profile_list: Option<Vec<ProfileConfig>> = None;

    r.object(|r, key| match key {
        "models" => {
            let mut list = Vec::new();
            r.array(|r| {
                list.push(read_model(r)?);
                Ok(())
            })?;
            models = Some(list);
            Ok(())
        }
        "batching" => {
            default_batching = Some(read_batching(r, None)?);
            Ok(())
        }
        "profiles" => {
            profile_list = Some(profiles::read(r)?);
            Ok(())
        }
        other => Err(Bad(format!("unknown key `{other}` (expected {KEYS})"))),
    })
    .and_then(|()| r.end())
    .map_err(|Bad(m)| m)?;

    // A file that only defines profiles serves the models the flags name.
    let raw_models = match (models, &profile_list) {
        (Some(m), _) => m,
        (None, Some(_)) => Vec::new(),
        (None, None) => return Err(MODELS_REQUIRED.into()),
    };
    let mut out_models = Vec::with_capacity(raw_models.len());
    let (mut out_batching, mut by_id) = (Vec::new(), Vec::new());
    if let Some(b) = default_batching {
        out_batching.push(b);
    }

    let mut seen_names: Vec<String> = Vec::with_capacity(raw_models.len());
    for (cfg, id, batch) in raw_models {
        let name = cfg.name().ok_or_else(|| format!("bundle {}: the path names no bundle", cfg.bundle))?.to_owned();
        if seen_names.iter().any(|n| n == &name) {
            return Err(format!("duplicate model `{name}`"));
        }
        seen_names.push(name.clone());
        if let Some(id) = id {
            by_id.push(ModelById { name: name.clone(), id });
        }
        if let Some(mut b) = batch {
            b.model = Some(name);
            out_batching.push(b);
        }
        out_models.push(cfg);
    }

    Ok(FileConfig { models: out_models, by_id, batching: out_batching, profiles: profile_list.unwrap_or_default() })
}

/// Merges file-declared models and batching into CLI/env lists, refusing any
/// model name or batching target defined in both places.
pub(super) fn merge_into(
    file: FileConfig,
    models: &mut Vec<ModelConfig>,
    batching: &mut Vec<BatchingConfig>,
) -> Result<(), String> {
    for cfg in &file.models {
        let name = cfg.name().ok_or_else(|| format!("bundle {}: the path names no bundle", cfg.bundle))?;
        if models.iter().any(|m| m.name() == Some(name)) {
            return Err(format!("--config: model `{name}` is also given by --model"));
        }
    }
    join_batching(batching, file.batching)?;
    models.extend(file.models);
    Ok(())
}

/// Adds the file's batching entries to the flags' `batching`, refusing a
/// target both name. A reload joins a new reading of the file the same way.
pub(super) fn join_batching(batching: &mut Vec<BatchingConfig>, file: Vec<BatchingConfig>) -> Result<(), String> {
    for b in &file {
        if batching.iter().any(|existing| existing.model == b.model) {
            return Err(match &b.model {
                Some(m) => format!("--config: batching for model `{m}` is also given by --batching"),
                None => "--config: default batching is also given by --batching".into(),
            });
        }
    }
    batching.extend(file);
    Ok(())
}

fn read_u32(r: &mut Reader<'_>, field: &str) -> Read<u32> {
    let n = r.integer()?;
    u32::try_from(n).map_err(|_| Bad(format!("`{field}` must be an integer from 0 to {}", u32::MAX)))
}

/// One `models` entry: the model, its id when it names one, its batching.
type FileModel = (ModelConfig, Option<String>, Option<BatchingConfig>);

fn read_model(r: &mut Reader<'_>) -> Read<FileModel> {
    let (mut bundle, mut id, mut name, mut device, mut sessions) = (None, None, None, None, None);
    let (mut precision, mut max_batch, mut max_seq, mut batching) = (None, None, None, None);

    r.object(|r, key| match key {
        "bundle" => {
            let v = r.string()?;
            if v.is_empty() {
                return Err(Bad("`bundle` must not be empty".into()));
            }
            bundle = Some(v);
            Ok(())
        }
        "id" => {
            let v = r.string()?;
            id = Some(model_id(&v).map_err(|e| Bad(e.replace("--model id", "`id`")))?);
            Ok(())
        }
        "name" => {
            let v = r.string()?;
            if v.is_empty() {
                return Err(Bad("`name` must not be empty".into()));
            }
            name = Some(v);
            Ok(())
        }
        "device" => {
            let v = r.string()?;
            let d = Device::parse(&v).map_err(|e| Bad(e.replace("--model device", "`device`")))?;
            device = Some(d);
            Ok(())
        }
        "precision" => {
            let v = r.string()?;
            precision = Some(parse_precision("`precision`", &v).map_err(Bad)?);
            Ok(())
        }
        "max_batch" => {
            max_batch = Some(read_u32(r, "max_batch")?);
            Ok(())
        }
        "max_seq" => {
            max_seq = Some(read_u32(r, "max_seq")?);
            Ok(())
        }
        "sessions" => {
            let n = read_u32(r, "sessions")?;
            if n == 0 {
                return Err(Bad("`sessions` must be at least 1".into()));
            }
            sessions = Some(n);
            Ok(())
        }
        "batching" => {
            batching = Some(read_batching(r, None)?);
            Ok(())
        }
        other => Err(Bad(format!(
            "unknown model key `{other}` (expected bundle, id, name, device, precision, max_batch, max_seq, sessions or batching)"
        ))),
    })?;

    let bundle = match (bundle, &id) {
        (Some(_), Some(_)) => return Err(Bad("model `bundle` and `id` each name the model; give one".into())),
        (Some(b), None) => b,
        (None, Some(i)) => {
            name = name.or_else(|| Some(default_model_name(i).to_owned()));
            i.clone()
        }
        (None, None) => return Err(Bad("model `bundle` is required (or `id`)".into())),
    };
    let cfg = ModelConfig {
        bundle,
        name,
        device: device.ok_or_else(|| Bad("model `device` is required".into()))?,
        precision: precision.unwrap_or(0),
        max_batch: max_batch.unwrap_or(0),
        max_seq: max_seq.unwrap_or(0),
        sessions: sessions.ok_or_else(|| Bad("model `sessions` is required".into()))?,
    };
    Ok((cfg, id, batching))
}

fn read_batching(r: &mut Reader<'_>, model: Option<String>) -> Read<BatchingConfig> {
    let (mut delay, mut preferred, mut queued) = (None, None, None);

    r.object(|r, key| match key {
        "max_queue_delay_us" => {
            delay = Some(read_u32(r, "max_queue_delay_us")?);
            Ok(())
        }
        "preferred_batch_sizes" => {
            let mut sizes = Vec::new();
            r.array(|r| {
                let n = read_u32(r, "preferred_batch_sizes")?;
                if n == 0 {
                    return Err(Bad("`preferred_batch_sizes` values must be at least 1".into()));
                }
                sizes.push(n);
                Ok(())
            })?;
            sizes.sort_unstable();
            sizes.dedup();
            preferred = Some(sizes);
            Ok(())
        }
        "max_queued_rows" => {
            queued = Some(read_u32(r, "max_queued_rows")?);
            Ok(())
        }
        other => Err(Bad(format!(
            "unknown batching key `{other}` (expected max_queue_delay_us, preferred_batch_sizes or max_queued_rows)"
        ))),
    })?;

    Ok(BatchingConfig {
        model,
        max_queue_delay_us: delay.ok_or_else(|| Bad("batching `max_queue_delay_us` is required".into()))?,
        preferred_batch_sizes: preferred.unwrap_or_default(),
        max_queued_rows: queued.unwrap_or(0),
    })
}

#[cfg(test)]
#[path = "file_tests.rs"]
mod tests;
