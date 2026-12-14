//! Serving `TASK_EMBED` sparse/token-vector outputs, `TASK_RERANK`, and
//! `TASK_EXTRACTIVE_QA` bundles over gRPC.

// The light build reaches only part of this module (lib.rs).
#![cfg_attr(not(feature = "full"), allow(dead_code, unused_imports))]

pub(crate) mod embed;
#[cfg(feature = "full")]
mod multires;
mod qa;
mod rerank;
mod rerank_batched;

use crate::api::Failure;
use std::path::Path;
use turbo::{TURBO_TASK_EMBED, TURBO_TASK_EXTRACTIVE_QA, TURBO_TASK_RERANK};

pub use embed::EmbedModel;
pub use qa::{QaModel, qa_options};
pub(crate) use qa::{answer as answer_qa, infer_qa};
pub use rerank::rerank_options;
pub(crate) use rerank::{infer_rerank, rerank_request, score_rerank_batches};
pub(crate) use rerank_batched::rerank_members;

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

/// The default token budget of an embedding text row, used when a
/// request names no `max_tokens` (`Manifest::truncate_seq`): the bundle's
/// own length, read from the manifest the model was loaded from. 0 for
/// tasks without embedding text rows.
pub fn truncate_seq(bundle_path: &str, info: &turbo::turbo_model_info) -> Result<u32, Failure> {
    if info.task != TURBO_TASK_EMBED {
        return Ok(0);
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
