//! Convert and verify GLiNER2 packages (`config.json`, `added_tokens.json`,
//! `spm.model`, `model.safetensors`, `encoder/`, `encoder-bundle/`,
//! `encoder-seal.json`).

use std::{fs, path::Path};

use serde_json::Value;
use turbo::deberta::package::PackageManifest;
use turbo::safetensors::{Dtype, File};
use turbo::sentencepiece::SentencePiece;

use crate::Result;
use crate::deberta::{from_huggingface, verify_core_package, write_core_bundle, write_package};

const REQUIRED_TOKENS: [&str; 4] = ["[SEP_STRUCT]", "[SEP_TEXT]", "[P]", "[R]"];

fn read_limited(path: &Path, limit: u64) -> Result<Vec<u8>> {
    turbo_gliner::package::read(path, limit)
}

fn check_gliner2_config(bytes: &[u8]) -> Result<()> {
    let v: Value = serde_json::from_slice(bytes).map_err(|e| format!("gliner2 config.json: {e}"))?;
    if v.get("counting_layer").and_then(Value::as_str) != Some("count_lstm_v2") {
        return Err("gliner2 config.json: counting_layer must be count_lstm_v2".into());
    }
    if v.get("token_pooling").and_then(Value::as_str).is_some_and(|p| p != "first") {
        return Err("gliner2 config.json: token_pooling must be first".into());
    }
    let width = v.get("max_width").and_then(Value::as_u64).unwrap_or(8);
    if width == 0 || width > 64 {
        return Err(format!("gliner2 config.json: max_width {width} must be in 1..=64"));
    }
    Ok(())
}

fn check_added_tokens(bytes: &[u8], vocab_size: usize) -> Result<()> {
    let v: Value = serde_json::from_slice(bytes).map_err(|e| format!("added_tokens.json: {e}"))?;
    let map = v.as_object().ok_or("added_tokens.json: expected object")?;
    for key in REQUIRED_TOKENS {
        let id = map.get(key).and_then(Value::as_u64).ok_or_else(|| format!("added_tokens.json: missing {key}"))?;
        if id as usize >= vocab_size {
            return Err(format!("added_tokens.json: {key} id {id} >= vocab_size {vocab_size}"));
        }
    }
    Ok(())
}

fn check_finite_weights(bytes: &[u8]) -> Result<()> {
    let file = File::parse("gliner2 model.safetensors", bytes).map_err(|e| e.message)?;
    for (name, t) in file.iter() {
        if t.dtype == Dtype::F32 && t.data.as_chunks::<4>().0.iter().any(|b| !f32::from_le_bytes(*b).is_finite()) {
            return Err(format!("gliner2 {name}: non-finite weight"));
        }
    }
    Ok(())
}

/// Convert a GLiNER2 checkpoint into a self-contained package directory with
/// `encoder/` and sealed `encoder-bundle/`.
#[allow(clippy::too_many_arguments)]
pub fn convert_files(
    encoder_config: &Path,
    gliner2_config: &Path,
    checkpoint: &Path,
    added_tokens: &Path,
    spm: &Path,
    source: (&str, &str, &str),
    out: &Path,
) -> Result<()> {
    let mut ec: Value = serde_json::from_slice(&read_limited(encoder_config, 65536)?).map_err(|e| e.to_string())?;
    let gc_bytes = read_limited(gliner2_config, 65536)?;
    check_gliner2_config(&gc_bytes)?;
    let weights_bytes = read_limited(checkpoint, 2 << 30)?;
    check_finite_weights(&weights_bytes)?;
    let f = File::parse("gliner2 checkpoint", &weights_bytes).map_err(|e| e.message)?;
    let emb = f.get("encoder.embeddings.word_embeddings.weight", Dtype::F32, 2).map_err(|e| e.message)?;
    ec["vocab_size"] = emb.shape[0].into();
    let encoder = from_huggingface(&ec)?;

    let added_bytes = read_limited(added_tokens, 65536)?;
    check_added_tokens(&added_bytes, encoder.vocabulary)?;

    let spm_bytes = read_limited(spm, 16 << 20)?;
    let parsed_spm = SentencePiece::parse(&spm_bytes).map_err(|e| e.message)?;
    if parsed_spm.len() > encoder.vocabulary {
        return Err(format!(
            "gliner2 spm.model has {} pieces, over vocabulary {}",
            parsed_spm.len(),
            encoder.vocabulary
        ));
    }
    let enc_weights = crate::deberta::convert(&encoder, &weights_bytes, "encoder.")?;

    fs::create_dir(out).map_err(|e| format!("gliner2 output directory must be new: {e}"))?;
    write_package(encoder.clone(), &weights_bytes, "encoder.", source, &out.join("encoder"))?;
    write_core_bundle(&encoder, &enc_weights, &spm_bytes, source, out)?;
    fs::write(out.join("config.json"), &gc_bytes).map_err(|e| e.to_string())?;
    fs::write(out.join("added_tokens.json"), &added_bytes).map_err(|e| e.to_string())?;
    fs::write(out.join("spm.model"), &spm_bytes).map_err(|e| e.to_string())?;
    fs::write(out.join("model.safetensors"), &weights_bytes).map_err(|e| e.to_string())?;
    verify_package(out)
}

/// Verify a GLiNER2 package, including its `encoder/`, `encoder-bundle/`,
/// and `encoder-seal.json`.
pub fn verify_package(dir: &Path) -> Result<()> {
    let (enc_meta, encoder) = PackageManifest::load(&dir.join("encoder")).map_err(|e| e.message)?;
    let gc_bytes = read_limited(&dir.join("config.json"), 65536)?;
    check_gliner2_config(&gc_bytes)?;
    let added_bytes = read_limited(&dir.join("added_tokens.json"), 65536)?;
    check_added_tokens(&added_bytes, enc_meta.config.vocabulary)?;
    let spm_bytes = read_limited(&dir.join("spm.model"), 16 << 20)?;
    SentencePiece::parse(&spm_bytes).map_err(|e| e.message)?;
    let weights_bytes = read_limited(&dir.join("model.safetensors"), 2 << 30)?;
    check_finite_weights(&weights_bytes)?;
    drop(weights_bytes);
    turbo_relation::Gliner2Relations::load_with(
        encoder.into(),
        dir,
        &enc_meta.source_repository,
        &enc_meta.source_revision,
    )?;
    verify_core_package(dir)
}
