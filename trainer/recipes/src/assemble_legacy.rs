//! Receipts written before #1804, which count `best_epoch` from 0 (#4461).

use std::path::Path;

use crate::Result;
use crate::assemble::{parse_safetensors_header, verify_output};
use crate::receipt::Receipt;
use crate::run::{CHECKPOINT_DEV, CHECKPOINT_EPOCH};

/// `receipt.json` as `verify_run` reads it. A receipt written before #1804
/// may also name the machine it ran on, a string field `host` that #1804
/// retired: it is dropped here, as `summarize` and the prior reader drop
/// it, and never reaches a bundle. Any other field the receipt does not
/// know is refused with serde's own message.
pub(crate) fn receipt(bytes: &[u8]) -> std::result::Result<Receipt, String> {
    let first = match serde_json::from_slice::<Receipt>(bytes) {
        Ok(r) => return Ok(r),
        Err(e) => e.to_string(),
    };
    let Ok(serde_json::Value::Object(mut fields)) = serde_json::from_slice(bytes) else { return Err(first) };
    if !matches!(fields.remove("host"), Some(serde_json::Value::String(_))) {
        return Err(first);
    }
    serde_json::from_value(serde_json::Value::Object(fields)).map_err(|e| e.to_string())
}

/// The verified `head.safetensors` of `run_dir`, and the epoch its
/// checkpoint metadata must name: the receipt's `best_epoch` as written.
///
/// Receipts written before #1804 count `best_epoch` from 0, and so does the
/// metadata of the head written beside them. Such a receipt is moved to
/// today's count, from 1, only when the head's own epoch and dev score name
/// the receipt's `best_epoch` as an index from 0 and not the index before it,
/// and that dev score is the run's first highest, the epoch training keeps
/// (`turbo_trainer::fit`). Every other receipt is left as it is.
pub(crate) fn head_weights(run_dir: &Path, receipt: &mut Receipt) -> Result<(Vec<u8>, usize)> {
    let weights = verify_output(run_dir, receipt, "head.safetensors")?;
    let Some(training) = receipt.training.as_mut() else { return Ok((weights, 0)) };
    let written = training.best_epoch;
    if counts_from_zero(&weights, written, &training.dev) {
        training.best_epoch = written + 1;
    }
    Ok((weights, written))
}

fn counts_from_zero(weights: &[u8], best_epoch: usize, dev: &[f64]) -> bool {
    let Ok((meta, _)) = parse_safetensors_header(weights) else { return false };
    let epoch = meta.get(CHECKPOINT_EPOCH).and_then(|e| e.parse::<usize>().ok());
    let Some(score) = meta.get(CHECKPOINT_DEV).and_then(|d| d.parse::<f64>().ok()) else { return false };
    let names = |i: Option<usize>| i.and_then(|i| dev.get(i)).is_some_and(|d| (d - score).abs() <= 1e-12);
    let Some(&kept) = dev.get(best_epoch) else { return false };
    let first_highest = dev[..best_epoch].iter().all(|&d| d < kept) && dev[best_epoch..].iter().all(|&d| d <= kept);
    epoch == Some(best_epoch) && names(Some(best_epoch)) && !names(best_epoch.checked_sub(1)) && first_highest
}
