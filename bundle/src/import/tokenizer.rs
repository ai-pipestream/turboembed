//! The `tokenizer` block from a checkpoint's tokenizer files. Each field is
//! read from the place in tokenizer.json the core's loader checks it
//! against (core/src/tokenizer/load.rs, unigram/parse.rs, bpe.rs), so the
//! loader confirms every value at seal. The role tokens are the ones
//! tokenizer_config.json or special_tokens_map.json names, under the ids
//! and flags tokenizer.json gives them.

use serde_json::{Map, Value, json};

use crate::Result;

/// Where the role tokens are named, besides tokenizer.json itself.
#[derive(Default, Clone, Copy)]
pub struct Named<'a> {
    /// tokenizer_config.json.
    pub config: Option<&'a Value>,
    /// special_tokens_map.json.
    pub map: Option<&'a Value>,
    /// config.json, whose `pad_token_id` names the padding token when no
    /// tokenizer file does (checkpoints saved before special_tokens_map).
    pub model: Option<&'a Value>,
    /// `--mask-token`, for a checkpoint whose files name no mask token.
    pub mask: Option<&'a str>,
}

/// The tokenizer block for `tok` (tokenizer.json), with the role tokens
/// the checkpoint's other files (or the command line) name.
pub fn tokenizer(tok: &Value, files: Named<'_>) -> Result<Value> {
    let Named { config, map, .. } = files;
    let model = &tok["model"];
    let kind = match model["type"].as_str() {
        Some(k) => k,
        None if model["vocab"].is_array() => "Unigram",
        None if model.get("merges").is_some() => "BPE",
        None => return Err("tokenizer.json: model.type is missing".into()),
    };
    let mut t = Map::new();
    t.insert("file".into(), "tokenizer.json".into());
    let unk = match kind {
        "WordPiece" => {
            let (normalizer, wordpiece) = wordpiece(tok)?;
            t.insert("normalizer".into(), normalizer);
            t.insert("wordpiece".into(), wordpiece);
            model["unk_token"].as_str().map(str::to_owned)
        }
        "Unigram" => {
            t.insert("unigram".into(), unigram(tok)?);
            let id = model["unk_id"].as_u64().ok_or("tokenizer.json: model.unk_id is missing")?;
            Some(content_of(tok, id, "tokenizer.json model.unk_id")?)
        }
        "BPE" => {
            t.insert("bpe".into(), bpe(tok)?);
            model["unk_token"].as_str().map(str::to_owned)
        }
        k => return Err(format!("tokenizer.json: model.type {k:?} is not WordPiece, Unigram or BPE")),
    };
    let template = template(&tok["post_processor"])?;
    let named = |key: &str| named(config, key).or_else(|| named(map, key));
    let (bos, eos) = ends(&template)?;
    let pad = named("pad_token").or_else(|| tok["padding"]["pad_token"].as_str().map(str::to_owned));
    let mut roles: Vec<(&str, Option<String>)> = vec![
        ("SPECIAL_UNK", unk.or_else(|| named("unk_token"))),
        ("SPECIAL_PAD", padding(tok, pad, files.model)?),
        ("SPECIAL_MASK", mask(named("mask_token"), files.mask)?),
    ];
    roles.push(("SPECIAL_BOS", bos));
    roles.push(("SPECIAL_EOS", eos));
    let mut out = Vec::new();
    for (role, content) in roles {
        let Some(content) = content else { continue };
        out.push(special(tok, role, &content)?);
    }
    out.sort_by_key(|s| s["id"].as_u64());
    t.insert("special_tokens".into(), Value::Array(out));
    t.insert("template".into(), json!(template));
    t.insert("truncation".into(), truncation(tok, config)?.into());
    Ok(Value::Object(t))
}

/// BOS and EOS: the special token before `$TEXT` and the one after it,
/// each only when the template has one on that side. The manifest names
/// one of each, so a second special on a side is refused by the template.
fn ends(template: &[String]) -> Result<(Option<String>, Option<String>)> {
    let refused = |why: &str| format!("tokenizer.json: post_processor template {template:?} {why}");
    let at = template.iter().position(|s| s == "$TEXT").ok_or_else(|| refused("has no $TEXT"))?;
    let (before, after) = (&template[..at], &template[at + 1..]);
    if after.iter().any(|s| s == "$TEXT") {
        return Err(refused("has $TEXT twice"));
    }
    for (side, specials, role) in [("before", before, "BOS"), ("after", after, "EOS")] {
        if specials.len() > 1 {
            return Err(refused(&format!(
                "has {} special tokens {side} $TEXT; the manifest names one {role}",
                specials.len()
            )));
        }
    }
    Ok((before.first().cloned(), after.first().cloned()))
}

/// The padding token: the one a tokenizer file names, or the token
/// config.json's `pad_token_id` is; both given, they must be one token.
fn padding(tok: &Value, named: Option<String>, model: Option<&Value>) -> Result<Option<String>> {
    let id = model.and_then(|m| m["pad_token_id"].as_u64());
    match (named, id) {
        (Some(p), Some(id)) => match added(tok).find(|a| a["content"] == p.as_str()).and_then(|a| a["id"].as_u64()) {
            Some(named_id) if named_id != id => Err(format!(
                "the tokenizer's pad token {p:?} is id {named_id}, config.json's pad_token_id is {id}; they must agree"
            )),
            _ => Ok(Some(p)),
        },
        (Some(p), None) => Ok(Some(p)),
        (None, Some(id)) => content_of(tok, id, "config.json pad_token_id").map(Some),
        (None, None) => Ok(None),
    }
}

/// The mask token the files name, or `--mask-token`; both given, the same.
fn mask(named: Option<String>, flag: Option<&str>) -> Result<Option<String>> {
    match (named, flag) {
        (Some(n), Some(f)) if n != f => Err(format!("--mask-token {f:?}, but the tokenizer files name {n:?}")),
        (n, f) => Ok(n.or_else(|| f.map(str::to_owned))),
    }
}

/// A role token: its id and flags as tokenizer.json's added_tokens give
/// them, each flag written only when true.
fn special(tok: &Value, role: &str, content: &str) -> Result<Value> {
    let entry = added(tok).find(|a| a["content"] == content).ok_or_else(|| {
        format!("tokenizer.json: {content:?} ({role}) is not one of added_tokens, which the loader matches")
    })?;
    let id = entry["id"].as_u64().ok_or_else(|| format!("tokenizer.json: added token {content:?} has no id"))?;
    let mut s = json!({ "role": role, "content": content, "id": id });
    for flag in ["lstrip", "normalized", "single_word", "rstrip"] {
        if entry[flag] == true {
            s[flag] = true.into();
        }
    }
    Ok(s)
}

fn added(tok: &Value) -> impl Iterator<Item = &Value> {
    tok["added_tokens"].as_array().into_iter().flatten()
}

/// The text of the token with `id`, which `what` names: an added token,
/// or the Unigram piece.
fn content_of(tok: &Value, id: u64, what: &str) -> Result<String> {
    if let Some(a) = added(tok).find(|a| a["id"] == id) {
        return a["content"]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| format!("tokenizer.json: token {id}: no content"));
    }
    tok["model"]["vocab"][id as usize][0]
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| format!("{what} {id} is not one of tokenizer.json's added_tokens or Unigram pieces"))
}

/// The token a tokenizer_config.json or special_tokens_map.json key names:
/// a string, or an object with `content`.
pub(super) fn named(file: Option<&Value>, key: &str) -> Option<String> {
    let v = file?.get(key)?;
    v.as_str().or_else(|| v["content"].as_str()).map(str::to_owned)
}

/// BertNormalizer's switches and the WordPiece model's.
fn wordpiece(tok: &Value) -> Result<(Value, Value)> {
    let n = &tok["normalizer"];
    if n["type"] != "BertNormalizer" {
        return Err(format!("tokenizer.json: normalizer {} is not BertNormalizer", n["type"]));
    }
    if tok["pre_tokenizer"]["type"] != "BertPreTokenizer" {
        return Err(format!("tokenizer.json: pre_tokenizer {} is not BertPreTokenizer", tok["pre_tokenizer"]["type"]));
    }
    let flag = |key: &str| n[key].as_bool().ok_or_else(|| format!("tokenizer.json: normalizer.{key} is not a boolean"));
    let lowercase = flag("lowercase")?;
    // Null strips accents exactly when the text is lowercased.
    let strip_accents = if n["strip_accents"].is_null() { lowercase } else { flag("strip_accents")? };
    let normalizer = json!({
        "clean_text": flag("clean_text")?,
        "lowercase": lowercase,
        "strip_accents": strip_accents,
        "split_cjk": flag("handle_chinese_chars")?,
        "unicode_form": "UNICODE_NONE",
    });
    let m = &tok["model"];
    let prefix = m["continuing_subword_prefix"].as_str().ok_or("tokenizer.json: model.continuing_subword_prefix")?;
    let max = m["max_input_chars_per_word"].as_u64().ok_or("tokenizer.json: model.max_input_chars_per_word")?;
    Ok((normalizer, json!({ "continuing_prefix": prefix, "max_chars_per_word": max })))
}

/// Byte-level BPE: a ByteLevel pre-tokenizer with GPT-2's pattern, or a
/// Split with one of the patterns the core matches (Llama-3's, Qwen2's,
/// GPT-OSS's) before a ByteLevel that splits nothing; its prefix space,
/// an NFC normalizer or none, and `ignore_merges`.
fn bpe(tok: &Value) -> Result<Value> {
    let (pre, pattern) = split_then_byte_level(&tok["pre_tokenizer"])?;
    if pre["type"] != "ByteLevel" {
        return Err(format!("tokenizer.json: pre_tokenizer {} is not ByteLevel", pre["type"]));
    }
    if pattern.is_none() && pre["use_regex"] == false {
        return Err("tokenizer.json: pre_tokenizer.use_regex is false; the core splits with GPT-2's pattern".into());
    }
    let add_prefix_space = pre["add_prefix_space"].as_bool().unwrap_or(true);
    let nfc = match &tok["normalizer"] {
        Value::Null => false,
        n if n["type"] == "NFC" => true,
        n => return Err(format!("tokenizer.json: normalizer {} is not NFC or absent", n["type"])),
    };
    let mut b = json!({ "add_prefix_space": add_prefix_space });
    if let Some(p) = pattern {
        b["pattern"] = p;
    }
    if tok["model"]["ignore_merges"] == true {
        b["ignore_merges"] = true.into();
    }
    if nfc {
        b["nfc"] = true.into();
    }
    Ok(b)
}

/// The ByteLevel step of a pre-tokenizer and the manifest's name for the
/// Split pattern before it: none for a ByteLevel alone, which splits with
/// GPT-2's; a Sequence of a Split (Isolated, not inverted) with a pattern
/// the core matches and a ByteLevel without `use_regex`.
fn split_then_byte_level(pre: &Value) -> Result<(&Value, Option<Value>)> {
    if pre["type"] != "Sequence" {
        return Ok((pre, None));
    }
    let steps = pre["pretokenizers"].as_array().map(Vec::as_slice).unwrap_or_default();
    let [split, byte_level] = steps else {
        return Err("tokenizer.json: pre_tokenizer is a Sequence, not of a Split and a ByteLevel".into());
    };
    if split["type"] != "Split" || split["behavior"] != "Isolated" || split["invert"] != false {
        return Err("tokenizer.json: pre_tokenizer's first step is not a Split, Isolated and not inverted".into());
    }
    if byte_level["type"] != "ByteLevel" || byte_level["use_regex"] != false {
        return Err("tokenizer.json: pre_tokenizer's Split is not followed by a ByteLevel without use_regex".into());
    }
    use turbo::manifest::BpePattern::{Llama3, O200k, Qwen2};
    let regex = &split["pattern"]["Regex"];
    let pattern = [Llama3, Qwen2, O200k]
        .into_iter()
        .find(|&p| turbo::bpe::split_regex(p).is_some_and(|r| regex == r))
        .ok_or_else(|| format!("tokenizer.json: pre_tokenizer's Split pattern {regex} is not one the core matches"))?;
    Ok((byte_level, Some(serde_json::to_value(pattern).map_err(|e| e.to_string())?)))
}

/// SentencePiece's Unigram as tokenizers runs it: the normalizer steps in
/// the core's order, and a Metaspace pre-tokenizer, alone or after a
/// WhitespaceSplit.
fn unigram(tok: &Value) -> Result<Value> {
    let mut steps = Vec::new();
    let mut pending = match &tok["normalizer"] {
        Value::Null => Vec::new(),
        n => vec![n],
    };
    while let Some(n) = pending.pop() {
        match n["normalizers"].as_array() {
            Some(children) if n["type"] == "Sequence" => pending.extend(children.iter().rev()),
            _ => steps.push(n),
        }
    }
    let mut u = json!({ "precompiled_charsmap": false, "collapse_spaces": false });
    let mut punctuation = 0;
    for n in steps {
        let regex = |p: &str| n["type"] == "Replace" && n["pattern"]["Regex"] == p && n["content"] == " ";
        if n["type"] == "Precompiled" {
            u["precompiled_charsmap"] = true.into();
        } else if regex(" {2,}") {
            u["collapse_spaces"] = true.into();
        } else if regex("\\s+") {
            u["collapse_whitespace"] = true.into();
        } else if n["type"] == "Strip" && n["strip_left"] == true && n["strip_right"] == true {
            u["strip"] = true.into();
        } else if n["type"] == "Replace" && n["pattern"]["String"].as_str().is_some_and(|p| p.len() == 1) {
            punctuation += 1;
        } else {
            return Err(format!("tokenizer.json: normalizer step {} is not one the core runs", n["type"]));
        }
    }
    if punctuation > 0 {
        u["space_punctuation"] = true.into();
    }
    let mut pre = &tok["pre_tokenizer"];
    if let Some([split, metaspace]) = pre["pretokenizers"].as_array().map(Vec::as_slice)
        && pre["type"] == "Sequence"
        && split["type"] == "WhitespaceSplit"
    {
        u["whitespace_split"] = true.into();
        pre = metaspace;
    }
    if pre["type"] != "Metaspace" {
        return Err(format!("tokenizer.json: pre_tokenizer {} is not Metaspace", pre["type"]));
    }
    u["metaspace"] = pre["replacement"].as_str().ok_or("tokenizer.json: pre_tokenizer.replacement")?.into();
    u["add_prefix_space"] = match pre["prepend_scheme"].as_str() {
        Some("always") => true,
        Some("never") => false,
        Some(s) => return Err(format!("tokenizer.json: pre_tokenizer.prepend_scheme {s:?} is not always or never")),
        None => pre["add_prefix_space"].as_bool().unwrap_or(true),
    }
    .into();
    if pre["split"] == false {
        u["whole_text"] = true.into();
    }
    Ok(u)
}

/// The single-sequence template: TemplateProcessing's `single`, or the
/// cls and sep of BertProcessing and RobertaProcessing; inside a
/// Sequence, its one template step.
fn template(post: &Value) -> Result<Vec<String>> {
    let step = match post["type"].as_str() {
        Some("Sequence") => {
            let steps = post["processors"].as_array().ok_or("tokenizer.json: post_processor.processors")?;
            let mut t = steps.iter().filter(|p| p["type"] != "ByteLevel");
            match (t.next(), t.next()) {
                (Some(one), None) => one,
                _ => return Err("tokenizer.json: post_processor has no single template step".into()),
            }
        }
        _ => post,
    };
    let token = |v: &Value, what: &str| {
        v[0].as_str().map(str::to_owned).ok_or_else(|| format!("tokenizer.json: post_processor.{what} has no token"))
    };
    match step["type"].as_str() {
        Some("TemplateProcessing") => {
            let single = step["single"].as_array().ok_or("tokenizer.json: post_processor.single is missing")?;
            single
                .iter()
                .map(|p| match (&p["SpecialToken"]["id"], &p["Sequence"]["id"]) {
                    (Value::String(s), _) => Ok(s.clone()),
                    (_, Value::String(a)) if a == "A" => Ok("$TEXT".to_owned()),
                    _ => Err(format!("tokenizer.json: post_processor.single entry {p} is not a token or A")),
                })
                .collect()
        }
        Some("BertProcessing" | "RobertaProcessing") => {
            Ok(vec![token(&step["cls"], "cls")?, "$TEXT".to_owned(), token(&step["sep"], "sep")?])
        }
        Some(t) => Err(format!("tokenizer.json: post_processor {t:?} is not a template the core reads")),
        None => Err("tokenizer.json: post_processor is missing, so the template is not known".into()),
    }
}

/// TRUNCATE_LEFT when the file or its config truncates on the left.
fn truncation(tok: &Value, config: Option<&Value>) -> Result<&'static str> {
    let file = tok["truncation"]["direction"].as_str();
    let side = config.and_then(|c| c["truncation_side"].as_str());
    let left = match (file, side) {
        (Some(d), Some(s)) if d.eq_ignore_ascii_case(s) => d.eq_ignore_ascii_case("left"),
        (Some(d), Some(s)) => {
            return Err(format!(
                "tokenizer.json truncation.direction {d:?} and tokenizer_config.json truncation_side {s:?} disagree"
            ));
        }
        (Some(d), None) | (None, Some(d)) => d.eq_ignore_ascii_case("left"),
        (None, None) => false,
    };
    Ok(if left { "TRUNCATE_LEFT" } else { "TRUNCATE_RIGHT" })
}

#[cfg(test)]
#[path = "tokenizer_tests.rs"]
mod tests;
