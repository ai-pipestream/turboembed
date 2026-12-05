//! Pure-Rust sealing of a `FAMILY_DEBERTA_V2` core encoder bundle inside a
//! GLiNER, GLiNER2, or GLiREL package directory (`encoder-bundle/` +
//! `encoder-seal.json` beside `encoder/`).

use std::fs;
use std::path::Path;

use serde_json::{Value, json};
use turbo::bundle::Bundle;
use turbo::deberta::package::{
    CORE_BUNDLE_SUBDIR, ENCODER_SEAL_FILE, ENCODER_SUBDIR, verify_core_bundle, write_package_seal,
};
use turbo::deberta::{Config, Encoder};
use turbo::manifest::{PromptRole, Truncation};
use turbo::sentencepiece::{Algorithm, SentencePiece};
use turbo::tokenizer::{Encode, Tokenizer};

use crate::Result;
use crate::static_reference::{Rows, safetensors_file};

const REFERENCE_CASES: [&str; 4] = [
    "The quick brown fox jumps over the lazy dog.",
    "Café naïve RÉSUMÉ",
    "东京是日本的首都。",
    "emoji 🙂 and tabs\tand\nnewlines",
];

fn tensor_names() -> Value {
    json!({
        "word_embeddings": "embeddings.word_embeddings.weight",
        "embeddings_ln_weight": "embeddings.LayerNorm.weight",
        "embeddings_ln_bias": "embeddings.LayerNorm.bias",
        "relative_embeddings": "encoder.rel_embeddings.weight",
        "relative_ln_weight": "encoder.LayerNorm.weight",
        "relative_ln_bias": "encoder.LayerNorm.bias",
        "q_weight": "encoder.layer.{layer}.attention.self.query_proj.weight",
        "q_bias": "encoder.layer.{layer}.attention.self.query_proj.bias",
        "k_weight": "encoder.layer.{layer}.attention.self.key_proj.weight",
        "k_bias": "encoder.layer.{layer}.attention.self.key_proj.bias",
        "v_weight": "encoder.layer.{layer}.attention.self.value_proj.weight",
        "v_bias": "encoder.layer.{layer}.attention.self.value_proj.bias",
        "attn_out_weight": "encoder.layer.{layer}.attention.output.dense.weight",
        "attn_out_bias": "encoder.layer.{layer}.attention.output.dense.bias",
        "attn_ln_weight": "encoder.layer.{layer}.attention.output.LayerNorm.weight",
        "attn_ln_bias": "encoder.layer.{layer}.attention.output.LayerNorm.bias",
        "ffn_in_weight": "encoder.layer.{layer}.intermediate.dense.weight",
        "ffn_in_bias": "encoder.layer.{layer}.intermediate.dense.bias",
        "ffn_out_weight": "encoder.layer.{layer}.output.dense.weight",
        "ffn_out_bias": "encoder.layer.{layer}.output.dense.bias",
        "ffn_ln_weight": "encoder.layer.{layer}.output.LayerNorm.weight",
        "ffn_ln_bias": "encoder.layer.{layer}.output.LayerNorm.bias"
    })
}

fn tokenizer_manifest(sp: &SentencePiece) -> Result<Value> {
    let algorithm = match sp.algorithm() {
        Algorithm::Unigram => "unigram",
        Algorithm::Bpe => "bpe",
    };
    let unk_id = sp.unk_id();
    let unk_piece = sp.piece(unk_id).ok_or("SentencePiece model has no unknown piece")?;
    let mut specials = vec![json!({ "role": "SPECIAL_UNK", "content": unk_piece, "id": unk_id })];
    if let Some(pad_id) = sp.id("[PAD]").or_else(|| sp.id("<pad>")).filter(|&id| id != unk_id) {
        let content = sp.piece(pad_id).ok_or("SentencePiece pad piece missing")?;
        specials.push(json!({ "role": "SPECIAL_PAD", "content": content, "id": pad_id }));
    }
    let template = if let Some((bos_id, eos_id)) =
        sp.id("[CLS]").zip(sp.id("[SEP]")).or_else(|| sp.id("<s>").zip(sp.id("</s>")))
    {
        let bos = sp.piece(bos_id).ok_or("SentencePiece bos piece missing")?;
        let eos = sp.piece(eos_id).ok_or("SentencePiece eos piece missing")?;
        specials.push(json!({ "role": "SPECIAL_BOS", "content": bos, "id": bos_id }));
        specials.push(json!({ "role": "SPECIAL_EOS", "content": eos, "id": eos_id }));
        json!([bos, "$TEXT", eos])
    } else {
        json!(["$TEXT"])
    };
    Ok(json!({
        "file": "spm.model",
        "sentencepiece": { "algorithm": algorithm },
        "special_tokens": specials,
        "template": template,
        "truncation": "TRUNCATE_RIGHT"
    }))
}

fn build_manifest(
    config: &Config,
    sp: &SentencePiece,
    source: (&str, &str, &str),
    long_text: &str,
    produced_by: &Value,
) -> Result<Value> {
    let mut cases: Vec<Value> =
        REFERENCE_CASES.iter().map(|text| json!({ "text": text, "prompt_role": "PROMPT_NONE" })).collect();
    cases.push(json!({ "text": long_text, "prompt_role": "PROMPT_NONE" }));
    Ok(json!({
        "bundle_version": 1,
        "model": {
            "id": source.0,
            "revision": source.1,
            "source": {
                "repository": source.0,
                "commit": source.1
            },
            "license": source.2
        },
        "task": "TASK_EMBED",
        "embed": {
            "dim": config.hidden,
            "pooling": "POOLING_MEAN",
            "normalize": "NORMALIZE_NONE",
            "max_seq": config.max_sequence,
            "max_batch": 8
        },
        "tokenizer": tokenizer_manifest(sp)?,
        "architecture": {
            "family": "FAMILY_DEBERTA_V2",
            "layers": config.layers,
            "hidden": config.hidden,
            "heads": config.heads,
            "intermediate": config.intermediate,
            "activation": "ACTIVATION_GELU_ERF",
            "layer_norm_eps": config.layer_norm_eps,
            "position_embedding": "POSITION_RELATIVE",
            "max_positions": config.max_sequence,
            "token_types": 0,
            "vocab_size": config.vocabulary,
            "relative": {
                "position_buckets": config.position_buckets,
                "max_relative_positions": config.max_relative_positions
            }
        },
        "artifacts": [{
            "name": "weights-f32",
            "format": "FORMAT_SAFETENSORS",
            "files": ["weights/model.safetensors"],
            "backends": ["cuda", "metal", "levelzero", "cpu"],
            "graph_input": "INPUT_TOKEN_IDS",
            "graph_output": "OUTPUT_HIDDEN_STATES",
            "tensor_names": tensor_names()
        }],
        "reference": {
            "file": "reference/reference.safetensors",
            "cases": cases,
            "produced_by": produced_by
        }
    }))
}

fn mean_pool(states: &[f32], tokens: usize, hidden: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; hidden];
    for row in states.chunks_exact(hidden).take(tokens) {
        for (dst, &val) in out.iter_mut().zip(row) {
            *dst += val;
        }
    }
    let inv = 1.0 / tokens.max(1) as f32;
    for dst in &mut out {
        *dst *= inv;
    }
    out
}

fn compute_reference(config: &Config, weights: &[u8], tok: &Tokenizer, cases: &[&str]) -> Result<Rows> {
    let encoder = Encoder::from_safetensors(config.clone(), weights).map_err(|e| e.message)?;
    let opts = Encode {
        add_special_tokens: true,
        truncation: Truncation::Right,
        max_tokens: config.max_sequence as u32,
        prompt: PromptRole::None,
    };
    let mut out = Rows { ids: Vec::with_capacity(cases.len()), vectors: Vec::with_capacity(cases.len()) };
    for &text in cases {
        let ids = tok.encode(text, opts).map_err(|e| e.message)?;
        let u32_ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        let mask = vec![true; u32_ids.len()];
        let hidden = encoder.encode(&u32_ids, &mask).map_err(|e| e.message)?;
        out.vectors.push(mean_pool(hidden.data(), u32_ids.len(), config.hidden));
        out.ids.push(ids);
    }
    Ok(out)
}

/// Write the bundle's weights. When the package's native weights hold the
/// same bytes, the bundle's file is a hard link to them, so a load reads one
/// file. A filesystem without hard links gets a copy.
fn write_weights(native: &Path, bundle_dir: &Path, bytes: &[u8]) -> Result<()> {
    let dest = bundle_dir.join("weights/model.safetensors");
    let same = fs::symlink_metadata(native).is_ok_and(|m| m.is_file() && m.len() == bytes.len() as u64)
        && fs::read(native).map_err(|e| format!("{}: {e}", native.display()))? == bytes;
    if same {
        fs::create_dir_all(bundle_dir.join("weights")).map_err(|e| format!("{}: {e}", bundle_dir.display()))?;
        if fs::hard_link(native, &dest).is_ok() {
            return Ok(());
        }
    }
    crate::fetch::write_atomic(&dest, bytes)
}

/// Write and seal the `FAMILY_DEBERTA_V2` core encoder bundle in
/// `package_dir/encoder-bundle` and write `package_dir/encoder-seal.json`.
/// Matching native weights in a regular file share storage via a hard link
/// when the filesystem supports it. In-place edits then affect both paths.
pub fn write_core_bundle(
    config: &Config,
    weights_bytes: &[u8],
    spm_bytes: &[u8],
    source: (&str, &str, &str),
    package_dir: &Path,
) -> Result<()> {
    let sp = SentencePiece::parse(spm_bytes).map_err(|e| e.message)?;
    let bundle_dir = package_dir.join(CORE_BUNDLE_SUBDIR);
    fs::create_dir(&bundle_dir).map_err(|e| format!("core bundle directory must be new: {e}"))?;
    crate::fetch::write_atomic(&bundle_dir.join("spm.model"), spm_bytes)?;
    write_weights(&package_dir.join(ENCODER_SUBDIR).join("weights.safetensors"), &bundle_dir, weights_bytes)?;

    let produced_by = json!({
        "tool": "turbo-bundle",
        "tool_version": format!("{} (libturbo {})", env!("CARGO_PKG_VERSION"), crate::distill::turbo_version()),
        "container": "host",
        "args": ["deberta core bundle", "ids: the core tokenizer", "vectors: turbo::deberta::Encoder"],
        "reproducible": true,
    });

    let mut long_text = "the quick brown fox jumps over the lazy dog. ".repeat((config.max_sequence / 4).max(16));
    let draft = build_manifest(config, &sp, source, &long_text, &produced_by)?;
    let manifest_path = bundle_dir.join("manifest.json");
    crate::seal::write_manifest(&draft, &bundle_dir, Some("reference/reference.safetensors"))?;
    let tok = {
        let b = Bundle::open(&bundle_dir).map_err(|e| e.message)?;
        Tokenizer::unchecked(&b).map_err(|e| e.message)?
    };
    while tok.count(&long_text, PromptRole::None) <= config.max_sequence {
        long_text.push_str(&long_text.clone());
    }
    let _ = fs::remove_file(&manifest_path);

    let manifest = build_manifest(config, &sp, source, &long_text, &produced_by)?;
    let mut case_texts: Vec<&str> = REFERENCE_CASES.to_vec();
    case_texts.push(&long_text);
    let rows = compute_reference(config, weights_bytes, &tok, &case_texts)?;
    crate::fetch::write_atomic(
        &bundle_dir.join("reference/reference.safetensors"),
        &safetensors_file(&rows, tok.pad_id, config.hidden),
    )?;
    crate::seal::seal_manifest(manifest, &bundle_dir)?;
    write_package_seal(package_dir).map_err(|e| e.message)?;
    verify_core_package(package_dir)
}

/// Verify `package_dir/encoder-bundle` as a sealed core bundle and bind it to
/// `package_dir/encoder` via `encoder-seal.json` and tensor comparison.
pub fn verify_core_package(package_dir: &Path) -> Result<()> {
    let bundle_dir = package_dir.join(CORE_BUNDLE_SUBDIR);
    crate::seal::verify(&bundle_dir)?;
    verify_core_bundle(&package_dir.join(ENCODER_SUBDIR), &bundle_dir, Some(&package_dir.join(ENCODER_SEAL_FILE)))
        .map(|_| ())
        .map_err(|e| e.message)
}
