//! `--model` configuration parsing and model-name validation.

use super::refused::{MODEL_SETTINGS, number, refused};
use crate::api::names;

/// Where the model runs (crate::device::resolve).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// A runtime index the server already resolved, used as it is.
    Index(u32),
    /// A runtime index as the caller wrote it (`device=N`): refused when
    /// a backend linked ahead of its device lists none, as it has moved.
    Position(u32),
    /// A device by its backend and its ordinal there (`cuda:0`, `cpu`).
    Named(crate::device::Named),
    /// The index turbo_runtime_select gives for the bundle's task.
    Select,
}

impl Device {
    /// One `device=` value: `select`, a device name or a runtime index.
    pub fn parse(v: &str) -> Result<Device, String> {
        if v == "select" {
            return Ok(Device::Select);
        }
        if let Some(n) = crate::device::Named::parse(v) {
            return Ok(Device::Named(n));
        }
        if !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()) {
            return number("device", v).map(Device::Position);
        }
        Err(refused("--model device", v, crate::device::ACCEPTED))
    }
}

/// A model the configuration names by id (`id=ID`) rather than by its
/// bundle path: `name` is its served name, the name of its entry among
/// the configured models, whose `bundle` holds the id until the server
/// resolves it to the cached bundle directory before it starts
/// (catalog::by_id, docs/kserve.md, Serving a model by id).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelById {
    pub name: String,
    pub id: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelConfig {
    pub bundle: String,
    /// The model name a request uses; None is the bundle's directory name.
    pub name: Option<String>,
    pub device: Device,
    /// turbo_session_desc.precision, TURBO_PRECISION_*.
    pub precision: u32,
    /// turbo_session_desc.max_batch; 0 is the model's.
    pub max_batch: u32,
    /// turbo_session_desc.max_seq; 0 is the model's.
    pub max_seq: u32,
    /// How many sessions turbo_session_create makes; at least 1.
    pub sessions: u32,
}

pub(super) fn parse_precision(ctx: &str, v: &str) -> Result<u32, String> {
    names::PRECISION
        .iter()
        .find(|(_, n)| *n == v)
        .map(|(p, _)| *p)
        .ok_or_else(|| refused(ctx, v, "PRECISION_MODEL, PRECISION_FASTEST or PRECISION_EXACT"))
}

impl ModelConfig {
    /// The model name: the `name` setting, or the last component of the
    /// bundle path, exactly as it is spelled. None for a path whose last
    /// component is empty, `.` or `..`, which names no bundle.
    pub fn name(&self) -> Option<&str> {
        if let Some(n) = &self.name {
            return Some(n);
        }
        let last = self.bundle.rsplit(std::path::is_separator).next().unwrap_or("");
        (!matches!(last, "" | "." | "..")).then_some(last)
    }

    /// One `--model` value that names its bundle by path. A value naming
    /// a model by id is refused: only the server's start resolves an id
    /// ([`ModelConfig::parse_any`]).
    pub fn parse(s: &str) -> Result<ModelConfig, String> {
        match ModelConfig::parse_any(s)? {
            (m, None) => Ok(m),
            (_, Some(_)) => Err("--model: id names a model the server resolves at start; give bundle=PATH".into()),
        }
    }

    /// One `--model` value, with the model id when it names its model by
    /// `id` in place of `bundle`. The entry's `bundle` is then the id and
    /// its name, when the value gives none, the id's last `/` component.
    pub fn parse_any(s: &str) -> Result<(ModelConfig, Option<String>), String> {
        let (mut bundle, mut id, mut name, mut device, mut sessions) = (None, None, None, None, None);
        let (mut precision, mut max_batch, mut max_seq) = (None, None, None);
        for part in s.split(',') {
            let (k, v) = part
                .split_once('=')
                .ok_or_else(|| format!("--model: a setting ({} bytes, not shown) is not key=value", part.len()))?;
            let seen = match k {
                "bundle" => bundle.replace(v.to_string()).is_some(),
                "id" => id.replace(model_id(v)?).is_some(),
                "name" => {
                    if v.is_empty() {
                        return Err("--model: name is empty".into());
                    }
                    name.replace(v.to_string()).is_some()
                }
                "device" => device.replace(Device::parse(v)?).is_some(),
                "precision" => precision.replace(parse_precision("--model precision", v)?).is_some(),
                "max_batch" => max_batch.replace(number(k, v)?).is_some(),
                "max_seq" => max_seq.replace(number(k, v)?).is_some(),
                "sessions" => sessions.replace(number(k, v)?).is_some(),
                _ => return Err(format!("--model: a setting ({} bytes, not shown) is not {MODEL_SETTINGS}", k.len())),
            };
            if seen {
                return Err(format!("--model: {k} given twice"));
            }
        }
        let sessions = sessions.ok_or("--model: sessions is required")?;
        if sessions == 0 {
            return Err("--model: sessions must be at least 1".into());
        }
        let bundle = match (bundle, &id) {
            (Some(_), Some(_)) => return Err("--model: bundle and id each name the model; give one".into()),
            (Some(b), None) => b,
            (None, Some(i)) => {
                name = name.or_else(|| Some(default_model_name(i).to_owned()));
                i.clone()
            }
            (None, None) => return Err("--model: bundle is required (or id)".into()),
        };
        let model = ModelConfig {
            bundle,
            name,
            device: device.ok_or("--model: device is required")?,
            precision: precision.unwrap_or(0),
            max_batch: max_batch.unwrap_or(0),
            max_seq: max_seq.unwrap_or(0),
            sessions,
        };
        Ok((model, id))
    }
}

/// Default served model name for a `--model id=` value: strips any `@...`
/// version/revision pin first, then takes the last `/` component.
pub(super) fn default_model_name(id: &str) -> &str {
    let base = id.split('@').next().unwrap_or(id);
    base.rsplit('/').next().unwrap_or(base)
}

/// A model id as `id=` takes it: a zoo artifact id or `@`-pinned zoo
/// artifact reference, a model id such as `BAAI/bge-small-en-v1.5`, or its
/// last component. ASCII letters, digits, `.`, `_` and `-` in components
/// joined by single `/`, none of them `.` or `..`, or a valid
/// [`turbo_zoo::ArtifactRef`]. The error never repeats the value (refused.rs).
pub(super) fn model_id(v: &str) -> Result<String, String> {
    if v.contains('@') {
        if v.len() <= 256 && v.parse::<turbo_zoo::ArtifactRef>().is_ok() {
            return Ok(v.to_owned());
        }
        return Err(refused(
            "--model id",
            v,
            "a zoo artifact reference (<id>@<version>, <id>@<version>-revision-<YYYY-MM-DD>, or <id>@<version>-no-revision)",
        ));
    }
    let ok_char = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-');
    let ok = v.len() <= 256 && v.split('/').all(|c| !c.is_empty() && c != "." && c != ".." && c.bytes().all(ok_char));
    if ok {
        Ok(v.to_owned())
    } else {
        Err(refused("--model id", v, "a model id: A-Z a-z 0-9 . _ - in components joined by /"))
    }
}

/// Every model's name, refusing an empty model list, zero sessions, a path
/// that names no bundle, and two models of one name.
pub fn names(models: &[ModelConfig]) -> Result<Vec<String>, String> {
    names_with(models, false)
}

/// Every model's name, allowing an empty model list when `empty_ok` is true:
/// an admin server starts empty and accepts LoadBundle calls, and a zoo
/// serves only its catalog.
pub fn names_with(models: &[ModelConfig], empty_ok: bool) -> Result<Vec<String>, String> {
    if models.is_empty() && !empty_ok {
        return Err("at least one --model is required".into());
    }
    let mut out: Vec<String> = Vec::new();
    for m in models {
        let name = m.name().ok_or_else(|| format!("bundle {}: the path names no bundle", m.bundle))?;
        if m.sessions == 0 {
            return Err(format!("bundle {}: sessions must be at least 1", m.bundle));
        }
        if out.iter().any(|n| n == name) {
            return Err(format!("bundle {}: a model named {name} is already served", m.bundle));
        }
        out.push(name.to_string());
    }
    Ok(out)
}

#[cfg(test)]
#[path = "model_tests.rs"]
mod tests;
