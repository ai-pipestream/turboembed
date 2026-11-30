//! Serving `TASK_EMBED` sparse/token-vector outputs, `TASK_RERANK`, and
//! `TASK_EXTRACTIVE_QA` bundles over gRPC.

pub(crate) mod embed;
mod multires;
mod qa;
mod rerank;

use crate::api::Failure;
use std::path::Path;
use turbo::{TURBO_TASK_EMBED, TURBO_TASK_EXTRACTIVE_QA, TURBO_TASK_RERANK};

pub use embed::EmbedModel;
pub(crate) use qa::infer_qa;
pub use qa::{QaModel, qa_options};
pub use rerank::rerank_options;
pub(crate) use rerank::{infer_rerank, score_rerank_batches};

/// Peeks at a bundle directory's manifest task before runtime creation,
/// so the device is selected for the bundle's own task. A manifest that
/// cannot be read fails with the bundle's error: the model load reads the
/// same manifest and would fail the same way, and a default task would
/// select a device for a task the bundle may not have (#2517).
pub fn peek_task(bundle_path: &str) -> Result<u32, Failure> {
    let bundle =
        turbo::bundle::Bundle::open(Path::new(bundle_path)).map_err(|e| Failure::new(e.code, e.field, e.message))?;
    Ok(match bundle.manifest.task.as_str() {
        "TASK_RERANK" => TURBO_TASK_RERANK,
        "TASK_EXTRACTIVE_QA" => TURBO_TASK_EXTRACTIVE_QA,
        _ => TURBO_TASK_EMBED,
    })
}

/// The tokens a text keeps under `TURBO_TRUNCATE_MODEL` when a request
/// names no `max_tokens` (`Manifest::truncate_seq`): for a `TASK_EMBED`
/// model the bundle's own length, read from the manifest the model was
/// loaded from; for every other task the session's `max_seq`.
pub fn truncate_seq(bundle_path: &str, info: &turbo::turbo_model_info, session_max_seq: u32) -> Result<u32, Failure> {
    if info.task != TURBO_TASK_EMBED {
        return Ok(session_max_seq);
    }
    let bundle =
        turbo::bundle::Bundle::open(Path::new(bundle_path)).map_err(|e| Failure::new(e.code, e.field, e.message))?;
    let expected = crate::api::field(&info.manifest_sha256);
    if bundle.manifest_sha256 != expected {
        let msg = format!(
            "manifest.json: SHA-256 is {}, the loaded model was created from {expected}",
            bundle.manifest_sha256
        );
        return Err(Failure::new(crate::api::TURBO_E_BUNDLE_INTEGRITY, 0, msg));
    }
    Ok(bundle.manifest.truncate_seq())
}
