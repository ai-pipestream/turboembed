//! The `tokenizer` block of a DeBERTa-v2 checkpoint from its spm.model:
//! the SentencePiece model DeBERTa's own tokenizer runs, read as
//! `turbo-bundle deberta-convert` reads it (deberta/core_bundle.rs) and
//! carried unchanged. Published DeBERTa-v3 checkpoints ship only this
//! file, and the tokenizer.json transformers converts from it strips the
//! text before the character map, an order SentencePiece does not run, so
//! a DeBERTa-v2 checkpoint's spm.model is read whenever it has one.
//!
//! What DeBERTa's tokenizer does besides SentencePiece is refused by name:
//! lowercasing, splitting off punctuation, a role token the model's pieces
//! do not hold, and an added token that is not one of its pieces. Only the
//! mask token may be missing from the pieces: an embedding never writes it.

use serde_json::Value;
use turbo::sentencepiece::SentencePiece;

use super::Dir;
use super::tokenizer::named;
use crate::Result;

/// The role tokens the tokenizer files name, and the role each has in the
/// block.
const ROLES: [(&str, &str); 4] = [
    ("unk_token", "SPECIAL_UNK"),
    ("pad_token", "SPECIAL_PAD"),
    ("cls_token", "SPECIAL_BOS"),
    ("sep_token", "SPECIAL_EOS"),
];

/// The tokenizer block of the spm.model in `dir`, checked against what
/// tokenizer_config.json, special_tokens_map.json and added_tokens.json say
/// DeBERTa's tokenizer does.
pub fn tokenizer(dir: &Dir) -> Result<Value> {
    let bytes = dir.bytes("spm.model")?.ok_or("the checkpoint has no spm.model")?;
    let sp = SentencePiece::parse(&bytes).map_err(|e| format!("spm.model: {}", e.message))?;
    let config = dir.json("tokenizer_config.json")?;
    let map = dir.json("special_tokens_map.json")?;
    for (key, what) in [("do_lower_case", "lowercases the text"), ("split_by_punct", "splits off punctuation")] {
        if config.as_ref().is_some_and(|c| c[key] == true) {
            return Err(format!(
                "tokenizer_config.json: {key} is true: DeBERTa's tokenizer then {what} before SentencePiece, \
                 which the core does not"
            ));
        }
    }
    let block = crate::deberta::tokenizer_manifest(&sp)?;
    let held = |role: &str| {
        let specials = block["special_tokens"].as_array().into_iter().flatten();
        specials.into_iter().find(|s| s["role"] == role).and_then(|s| s["content"].as_str())
    };
    // Each file that names a token is held to it, whichever one
    // transformers would let win.
    let files = [("tokenizer_config.json", config.as_ref()), ("special_tokens_map.json", map.as_ref())];
    let named_in = |key: &str| -> Vec<(&str, String)> {
        files.iter().filter_map(|(from, f)| named(*f, key).map(|c| (*from, c))).collect()
    };
    for (key, role) in ROLES {
        for (from, c) in named_in(key) {
            if held(role) != Some(c.as_str()) {
                return Err(format!(
                    "{from}: {key} is {c:?}, and spm.model's {role} piece is {:?}",
                    held(role).unwrap_or("absent")
                ));
            }
        }
    }
    let mut masks: Vec<String> = named_in("mask_token").into_iter().map(|(_, c)| c).collect();
    if masks.is_empty() {
        masks.push("[MASK]".to_owned());
    }
    for (from, c) in added(config.as_ref(), map.as_ref(), dir.json("added_tokens.json")?.as_ref()) {
        if sp.id(&c).is_none() && !masks.contains(&c) {
            return Err(format!(
                "{from}: added token {c:?} is not a piece of spm.model, and the core's SentencePiece tokenizer \
                 matches only its pieces"
            ));
        }
    }
    Ok(block)
}

/// Every added token the files name, with the file that names it.
fn added(config: Option<&Value>, map: Option<&Value>, table: Option<&Value>) -> Vec<(&'static str, String)> {
    let content = |v: &Value| v.as_str().or_else(|| v["content"].as_str()).map(str::to_owned);
    let mut out = Vec::new();
    if let Some(d) = config.and_then(|c| c["added_tokens_decoder"].as_object()) {
        out.extend(d.values().filter_map(content).map(|c| ("tokenizer_config.json", c)));
    }
    for (from, file) in [("tokenizer_config.json", config), ("special_tokens_map.json", map)] {
        let extra = file.and_then(|f| f["additional_special_tokens"].as_array()).into_iter().flatten();
        out.extend(extra.filter_map(content).map(|c| (from, c)));
    }
    if let Some(t) = table.and_then(Value::as_object) {
        out.extend(t.keys().map(|c| ("added_tokens.json", c.clone())));
    }
    out
}
