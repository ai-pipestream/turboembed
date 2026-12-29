//! The `embed` block: pooling and normalization from the
//! sentence-transformers files (modules.json, the Pooling module's
//! config.json) or, without them, from the command line, never a silent
//! default; prompt prefixes from config_sentence_transformers.json or the
//! command line; the row length from sentence_bert_config.json, the
//! command line, or the longest row the positions hold.

use serde_json::{Value, json};

use super::{Dir, Options};
use crate::Result;

/// The rows a batch holds at most, and the tokens it holds at most when
/// rows are long: 64 rows of 512 tokens, 8 of 8192.
const MAX_BATCH: u64 = 64;
const BATCH_TOKENS: u64 = 65536;

/// The embed block for the checkpoint in `dir` with `arch`, its
/// architecture block, and `tokenizer`, its tokenizer block.
pub fn embed(dir: &Dir, opts: &Options, arch: &Value, tokenizer: &Value) -> Result<Value> {
    let hidden = arch["hidden"].as_u64().ok_or("architecture.hidden: missing")?;
    let (pooling, normalize) = match dir.json("modules.json")? {
        Some(modules) => from_modules(dir, &modules, hidden, opts)?,
        None => match (&opts.pooling, &opts.normalize) {
            (Some(p), Some(n)) => (pooling_flag(p)?, normalize_flag(n)?),
            _ => {
                return Err("the checkpoint has no modules.json, so its pooling and normalization are not stated: \
                            give --pooling cls|mean|last and --normalize l2|none"
                    .into());
            }
        },
    };
    let positions = arch["max_positions"].as_u64().ok_or("architecture.max_positions: missing")?;
    let offset = arch["position_offset"].as_u64().unwrap_or(0);
    let limit = positions
        .checked_sub(offset)
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("architecture.position_offset {offset} leaves no row of max_positions {positions}"))?;
    let st = dir.json("sentence_bert_config.json")?;
    if let Some(st) = &st
        && st["do_lower_case"] == true
        && tokenizer["normalizer"]["lowercase"] != true
    {
        return Err("sentence_bert_config.json: do_lower_case is true and the tokenizer does not lowercase; the \
                    core lowercases only in the tokenizer"
            .into());
    }
    let model_max = dir.json("tokenizer_config.json")?.and_then(|c| c["model_max_length"].as_f64());
    let max_seq = match (opts.max_seq, st.as_ref().and_then(|s| s["max_seq_length"].as_u64())) {
        (Some(n), _) => n as u64,
        (None, Some(n)) => n,
        // model_max_length is a float in some files (1e30 for no limit).
        (None, None) => model_max.filter(|&m| m >= 1.0 && m < limit as f64).map_or(limit, |m| m as u64),
    };
    if max_seq == 0 || max_seq > limit {
        return Err(format!(
            "max_seq {max_seq} is outside 1..={limit}, the rows the position table holds (sentence_bert_config.json \
             max_seq_length or --max-seq)"
        ));
    }
    let max_batch = opts.max_batch.map_or((BATCH_TOKENS / max_seq).clamp(1, MAX_BATCH), u64::from);
    let mut e = json!({
        "dim": hidden,
        "pooling": pooling,
        "normalize": normalize,
        "max_seq": max_seq,
        "max_batch": max_batch,
    });
    let (query, document) = prompts(dir)?;
    for (key, name, flag, file) in [
        ("prefix_query", "query", &opts.prefix_query, query),
        ("prefix_document", "document", &opts.prefix_document, document),
    ] {
        // A flag fills a prompt the files leave out; it never replaces one.
        if let (Some(f), Some(p)) = (flag, &file)
            && f != p
        {
            let flag = format!("--{}", key.replace('_', "-"));
            return Err(format!("{flag} {f:?}; config_sentence_transformers.json's {name} prompt is {p:?}"));
        }
        if let Some(p) = flag.clone().or(file).filter(|p| !p.is_empty()) {
            e[key] = p.into();
        }
    }
    Ok(e)
}

/// Pooling and normalization from modules.json: a Transformer at the
/// checkpoint's root, then a Pooling module, then a Normalize module or
/// none. A command-line value must agree with the files.
fn from_modules(dir: &Dir, modules: &Value, hidden: u64, opts: &Options) -> Result<(&'static str, &'static str)> {
    let list = modules.as_array().ok_or("modules.json: not a list")?;
    let kind = |m: &Value| m["type"].as_str().unwrap_or_default().rsplit('.').next().unwrap_or_default().to_owned();
    let kinds: Vec<String> = list.iter().map(kind).collect();
    match kinds.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["Transformer", "Pooling"] | ["Transformer", "Pooling", "Normalize"] => {}
        _ => {
            let other = list.iter().find(|m| !matches!(kind(m).as_str(), "Transformer" | "Pooling" | "Normalize"));
            let named = other.map_or_else(|| format!("{kinds:?}"), |m| m["type"].to_string());
            return Err(format!(
                "modules.json: {named}: the import reads a Transformer, a Pooling module and an optional Normalize, \
                 in that order"
            ));
        }
    }
    if list[0]["path"].as_str().is_some_and(|p| !p.is_empty()) {
        return Err(format!("modules.json: the Transformer is in {}; import that directory", list[0]["path"]));
    }
    let path = list[1]["path"].as_str().ok_or("modules.json: the Pooling module has no path")?;
    let config_path = format!("{path}/config.json");
    let cfg = dir.json(&config_path)?.ok_or_else(|| format!("{config_path}: missing"))?;
    let pooling = pooling_of(&cfg, &config_path, hidden)?;
    let normalize = if kinds.len() == 3 { "NORMALIZE_L2" } else { "NORMALIZE_NONE" };
    for (flag, got, want) in [
        ("--pooling", opts.pooling.as_deref().map(pooling_flag).transpose()?, pooling),
        ("--normalize", opts.normalize.as_deref().map(normalize_flag).transpose()?, normalize),
    ] {
        if let Some(g) = got
            && g != want
        {
            return Err(format!("{flag} gives {g}; the checkpoint's sentence-transformers files say {want}"));
        }
    }
    Ok((pooling, normalize))
}

/// The one pooling mode the Pooling module's config.json turns on.
fn pooling_of(cfg: &Value, file: &str, hidden: u64) -> Result<&'static str> {
    if let Some(d) = cfg["word_embedding_dimension"].as_u64()
        && d != hidden
    {
        return Err(format!("{file}: word_embedding_dimension {d} is not the hidden size {hidden}"));
    }
    let modes: Vec<&str> = cfg
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(k, v)| k.starts_with("pooling_mode") && **v == true)
        .map(|(k, _)| k.as_str())
        .collect();
    let pooling = match modes.as_slice() {
        ["pooling_mode_cls_token"] => "POOLING_CLS",
        ["pooling_mode_mean_tokens"] => "POOLING_MEAN",
        ["pooling_mode_lasttoken"] => "POOLING_LAST",
        [one] => return Err(format!("{file}: {one} is not a pooling the core computes (cls, mean or last token)")),
        [] => return Err(format!("{file}: no pooling_mode is on")),
        _ => return Err(format!("{file}: {modes:?} are on together; the core pools one way")),
    };
    // Leaving the prompt out of the pool changes a mean or a last token,
    // which the core takes over the whole row. The CLS token is the
    // row's first, before any prompt, so it is the same either way
    // (granite-embedding-97m-multilingual-r2 sets it false).
    if cfg["include_prompt"] == false && pooling != "POOLING_CLS" {
        return Err(format!("{file}: include_prompt is false; the core pools over the prompt's tokens too"));
    }
    Ok(pooling)
}

/// The query and document prompts config_sentence_transformers.json
/// names. A default prompt applied to every text is refused, since the
/// manifest has none.
fn prompts(dir: &Dir) -> Result<(Option<String>, Option<String>)> {
    let Some(c) = dir.json("config_sentence_transformers.json")? else { return Ok((None, None)) };
    if let Some(name) = c.get("default_prompt_name").filter(|v| !v.is_null()) {
        return Err(format!(
            "config_sentence_transformers.json: default_prompt_name {name} puts a prompt before every text; the \
             manifest has only query and document prompts"
        ));
    }
    let p = &c["prompts"];
    let text = |k: &str| p[k].as_str().map(str::to_owned);
    let document = match (text("document"), text("passage")) {
        (Some(d), Some(q)) if d != q => {
            return Err("config_sentence_transformers.json: prompts document and passage differ".into());
        }
        (d, q) => d.or(q),
    };
    Ok((text("query"), document))
}

fn pooling_flag(v: &str) -> Result<&'static str> {
    match v {
        "cls" => Ok("POOLING_CLS"),
        "mean" => Ok("POOLING_MEAN"),
        "last" => Ok("POOLING_LAST"),
        _ => Err(format!("--pooling {v:?}: cls, mean or last")),
    }
}

fn normalize_flag(v: &str) -> Result<&'static str> {
    match v {
        "l2" => Ok("NORMALIZE_L2"),
        "none" => Ok("NORMALIZE_NONE"),
        _ => Err(format!("--normalize {v:?}: l2 or none")),
    }
}
