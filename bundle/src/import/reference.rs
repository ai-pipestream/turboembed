//! An imported bundle's reference, made by this library on its CPU
//! device, since no upstream framework runs here: the ids are the core
//! tokenizer's and the vectors the CPU backend's, at F32. Its
//! `produced_by` says so, so the file is read as this library's own
//! answer, never as a claim of parity with the upstream pipeline.

use std::fs;
use std::path::Path;

use serde_json::{Value, json};
use turbo::bundle::Bundle;
use turbo::manifest::PromptRole;
use turbo::tokenizer::{Encode, Tokenizer};

use crate::Result;
use crate::static_reference::{Rows, safetensors_file};

/// The cases every encoder recipe carries (all-minilm-l6-v2's): scripts,
/// accents, emoji, prompts, and long texts past 512 tokens.
const CASES_FROM: &str = include_str!("../../recipes/all-minilm-l6-v2.json");

/// The reference cases: the standard ones, and when none of them is
/// longer than `max_seq` tokens a longer one is added by `long_case`.
pub fn cases() -> Value {
    let r: Value = serde_json::from_str(CASES_FROM).expect("the MiniLM recipe is JSON");
    r["manifest"]["reference"]["cases"].clone()
}

/// What the reference was made by.
pub fn produced_by(sources: &[(String, String)]) -> Value {
    let mut args = vec![
        "import reference".to_owned(),
        "ids: the core tokenizer".to_owned(),
        "vectors: this library's cpu device at F32, not the upstream framework".to_owned(),
    ];
    args.extend(sources.iter().map(|(path, sha)| format!("source {path} sha256={sha}")));
    json!({
        "tool": "turbo-bundle import",
        "tool_version": format!("{} (libturbo {})", env!("CARGO_PKG_VERSION"), crate::distill::turbo_version()),
        "container": "host",
        "args": args,
        // F32 on a CPU is not bit-identical across CPUs and builds.
        "reproducible": false,
    })
}

/// Write the reference of the bundle staged in `bundle`, whose manifest is
/// `m` without `files`: add a long case when the cases do not reach past
/// `max_seq`, write the ids, then run each case alone on the CPU device.
/// The caller seals the bundle.
pub fn write(m: &mut Value, bundle: &Path) -> Result<()> {
    let file = m["reference"]["file"].as_str().ok_or("manifest.reference.file: missing")?.to_owned();
    crate::check_rel(&file)?;
    crate::seal::write_manifest(m, bundle, Some(&file))?;
    let (tok, max_seq) = tokenizer(bundle)?;
    if let Some(text) = long_case(m, &tok, max_seq)? {
        m["reference"]["cases"]
            .as_array_mut()
            .expect("cases")
            .push(json!({ "text": text, "prompt_role": "PROMPT_NONE" }));
        crate::seal::write_manifest(m, bundle, Some(&file))?;
    }
    let b = Bundle::open(bundle).map_err(|e| e.message)?;
    let opts = Encode {
        add_special_tokens: true,
        truncation: b.manifest.tokenizer.truncation,
        max_tokens: max_seq,
        prompt: PromptRole::None,
    };
    let dim = b.manifest.embed().dim as usize;
    let mut rows = Rows { ids: Vec::new(), vectors: Vec::new() };
    for c in &b.manifest.reference.cases {
        rows.ids.push(tok.encode(&c.text, Encode { prompt: c.prompt_role, ..opts }).map_err(|e| e.message)?);
        rows.vectors.push(vec![0.0; dim]);
    }
    // The ids first: the library loads a bundle only once its tokenizer
    // gives the reference's ids.
    crate::fetch::write_atomic(&bundle.join(&file), &safetensors_file(&rows, tok.pad_id, dim))?;
    crate::seal::write_manifest(m, bundle, None)?;
    rows.vectors = vectors(bundle, &b.manifest.reference.cases, dim)?;
    crate::fetch::write_atomic(&bundle.join(&file), &safetensors_file(&rows, tok.pad_id, dim))?;
    let _ = fs::remove_file(bundle.join("manifest.json"));
    Ok(())
}

fn tokenizer(bundle: &Path) -> Result<(Tokenizer, u32)> {
    let b = Bundle::open(bundle).map_err(|e| e.message)?;
    let tok = Tokenizer::unchecked(&b).map_err(|e| e.message)?;
    Ok((tok, b.manifest.truncate_seq()))
}

/// A text longer than `max_seq` tokens when no case is: the longest case
/// repeated until it is.
fn long_case(m: &Value, tok: &Tokenizer, max_seq: u32) -> Result<Option<String>> {
    let cases = m["reference"]["cases"].as_array().ok_or("manifest.reference.cases: missing")?;
    let role = |c: &Value| match c["prompt_role"].as_str() {
        Some("PROMPT_QUERY") => PromptRole::Query,
        Some("PROMPT_DOCUMENT") => PromptRole::Document,
        _ => PromptRole::None,
    };
    let text = |c: &Value| c["text"].as_str().unwrap_or_default().to_owned();
    if cases.iter().any(|c| tok.count(&text(c), role(c)) > max_seq as usize) {
        return Ok(None);
    }
    let base = cases.iter().map(text).max_by_key(String::len).filter(|t| !t.is_empty()).ok_or("no case to repeat")?;
    let mut long = base.clone();
    while tok.count(&long, PromptRole::None) <= max_seq as usize {
        long.push(' ');
        long.push_str(&base);
    }
    Ok(Some(long))
}

/// Each case's vector, the case run alone through the library on its CPU
/// device, at TURBO_PRECISION_EXACT.
fn vectors(bundle: &Path, cases: &[turbo::manifest::Case], dim: usize) -> Result<Vec<Vec<f32>>> {
    let rt = crate::api::Runtime::create()?;
    let ctx = rt.cpu()?;
    let model = ctx.load(bundle)?;
    let info = model.info()?;
    let session = model.session(1, info.max_seq)?;
    let o = crate::api::options(0, 0);
    let mut out = Vec::with_capacity(cases.len());
    for c in cases {
        let prompt_role = match c.prompt_role {
            PromptRole::None => 0,
            PromptRole::Query => turbo::TURBO_PROMPT_QUERY,
            PromptRole::Document => turbo::TURBO_PROMPT_DOCUMENT,
        };
        let mut v = vec![0f32; dim];
        session.texts(&[c.text.as_str()], &turbo::turbo_embed_options { prompt_role, ..o }, &mut v)?;
        out.push(v);
    }
    Ok(out)
}
