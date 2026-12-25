use serde_json::{Value, json};

use super::{Named, tokenizer};

fn added(content: &str, id: u64) -> Value {
    json!({ "id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
            "normalized": false, "special": true })
}

fn bert() -> Value {
    json!({
        "added_tokens": [added("[PAD]", 0), added("[UNK]", 100), added("[CLS]", 101), added("[SEP]", 102),
                         added("[MASK]", 103)],
        "normalizer": { "type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true,
                        "strip_accents": null, "lowercase": true },
        "pre_tokenizer": { "type": "BertPreTokenizer" },
        "post_processor": { "type": "TemplateProcessing",
            "single": [{ "SpecialToken": { "id": "[CLS]", "type_id": 0 } },
                       { "Sequence": { "id": "A", "type_id": 0 } },
                       { "SpecialToken": { "id": "[SEP]", "type_id": 0 } }] },
        "model": { "type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
                   "max_input_chars_per_word": 100, "vocab": {} }
    })
}

#[test]
fn wordpiece_roles_come_sorted_by_id_with_the_template_ends_as_bos_and_eos() {
    let config = json!({ "pad_token": "[PAD]", "mask_token": "[MASK]" });
    let t = tokenizer(&bert(), Named { config: Some(&config), ..Named::default() }).unwrap();
    let roles: Vec<(&str, u64)> = t["special_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| (s["role"].as_str().unwrap(), s["id"].as_u64().unwrap()))
        .collect();
    assert_eq!(
        roles,
        [("SPECIAL_PAD", 0), ("SPECIAL_UNK", 100), ("SPECIAL_BOS", 101), ("SPECIAL_EOS", 102), ("SPECIAL_MASK", 103)]
    );
    assert_eq!(t["template"], json!(["[CLS]", "$TEXT", "[SEP]"]));
    // A null strip_accents follows lowercase, as BertNormalizer does.
    assert_eq!(t["normalizer"]["strip_accents"], true);
    assert_eq!(t["wordpiece"], json!({ "continuing_prefix": "##", "max_chars_per_word": 100 }));
    assert_eq!(t["truncation"], "TRUNCATE_RIGHT");
    // Flags are written only when true, so the block matches a hand-written one.
    assert!(t["special_tokens"][0].get("lstrip").is_none());
}

#[test]
fn true_flags_are_carried_and_the_special_tokens_map_names_roles_too() {
    let mut tok = bert();
    tok["added_tokens"][4]["lstrip"] = true.into();
    let map = json!({ "mask_token": { "content": "[MASK]", "lstrip": true } });
    let t = tokenizer(&tok, Named { map: Some(&map), ..Named::default() }).unwrap();
    let mask = t["special_tokens"].as_array().unwrap().iter().find(|s| s["role"] == "SPECIAL_MASK").unwrap();
    assert_eq!(mask, &json!({ "role": "SPECIAL_MASK", "content": "[MASK]", "id": 103, "lstrip": true }));
    // No pad token named anywhere: no PAD role is made up.
    assert!(t["special_tokens"].as_array().unwrap().iter().all(|s| s["role"] != "SPECIAL_PAD"));
}

#[test]
fn a_role_token_missing_from_added_tokens_is_refused_by_role() {
    let config = json!({ "mask_token": "<mask>" });
    let err = tokenizer(&bert(), Named { config: Some(&config), ..Named::default() }).unwrap_err().to_string();
    assert!(err.contains("\"<mask>\" (SPECIAL_MASK)"), "{err}");
}

#[test]
fn roberta_processing_gives_cls_text_sep() {
    let mut tok = bert();
    tok["post_processor"] = json!({ "type": "RobertaProcessing", "sep": ["[SEP]", 102], "cls": ["[CLS]", 101],
                                     "trim_offsets": true, "add_prefix_space": true });
    assert_eq!(tokenizer(&tok, Named::default()).unwrap()["template"], json!(["[CLS]", "$TEXT", "[SEP]"]));
    tok["post_processor"] = json!({ "type": "Sequence", "processors": [
        { "type": "ByteLevel", "trim_offsets": false },
        { "type": "BertProcessing", "sep": ["[SEP]", 102], "cls": ["[CLS]", 101] }] });
    assert_eq!(tokenizer(&tok, Named::default()).unwrap()["template"], json!(["[CLS]", "$TEXT", "[SEP]"]));
    tok["post_processor"] = Value::Null;
    let err = tokenizer(&tok, Named::default()).unwrap_err().to_string();
    assert!(err.contains("post_processor is missing"), "{err}");
}

#[test]
fn truncation_side_left_is_read_and_a_disagreement_is_refused() {
    let left = json!({ "truncation_side": "left" });
    assert_eq!(
        tokenizer(&bert(), Named { config: Some(&left), ..Named::default() }).unwrap()["truncation"],
        "TRUNCATE_LEFT"
    );
    let mut tok = bert();
    tok["truncation"] = json!({ "direction": "Right", "max_length": 512 });
    let err = tokenizer(&tok, Named { config: Some(&left), ..Named::default() }).unwrap_err().to_string();
    assert!(err.contains("disagree"), "{err}");
}

#[test]
fn a_wordpiece_without_bert_normalizer_is_refused() {
    let mut tok = bert();
    tok["normalizer"] = json!({ "type": "NFC" });
    let err = tokenizer(&tok, Named::default()).unwrap_err().to_string();
    assert!(err.contains("is not BertNormalizer"), "{err}");
}

fn unigram() -> Value {
    json!({
        "added_tokens": [added("<s>", 0), added("<pad>", 1), added("</s>", 2), added("<unk>", 3)],
        "normalizer": { "type": "Sequence", "normalizers": [
            { "type": "Precompiled", "precompiled_charsmap": "AA==" },
            { "type": "Replace", "pattern": { "Regex": " {2,}" }, "content": " " }] },
        "pre_tokenizer": { "type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": true },
        "post_processor": { "type": "TemplateProcessing",
            "single": [{ "SpecialToken": { "id": "<s>", "type_id": 0 } },
                       { "Sequence": { "id": "A", "type_id": 0 } },
                       { "SpecialToken": { "id": "</s>", "type_id": 0 } }] },
        "model": { "type": "Unigram", "unk_id": 3, "vocab": [["<s>", 0.0], ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]] }
    })
}

#[test]
fn unigram_steps_and_metaspace_are_read_with_unk_from_unk_id() {
    let t =
        tokenizer(&unigram(), Named { config: Some(&json!({ "pad_token": "<pad>" })), ..Named::default() }).unwrap();
    assert_eq!(
        t["unigram"],
        json!({ "precompiled_charsmap": true, "collapse_spaces": true, "metaspace": "\u{2581}", "add_prefix_space": true })
    );
    let unk = t["special_tokens"].as_array().unwrap().iter().find(|s| s["role"] == "SPECIAL_UNK").unwrap();
    assert_eq!(unk["content"], "<unk>");
    let mut tok = unigram();
    tok["normalizer"]["normalizers"][1] = json!({ "type": "Lowercase" });
    let err = tokenizer(&tok, Named::default()).unwrap_err().to_string();
    assert!(err.contains("\"Lowercase\""), "{err}");
}

#[test]
fn byte_level_bpe_without_the_gpt2_regex_is_refused() {
    let tok = json!({
        "added_tokens": [added("<s>", 0), added("</s>", 2)],
        "normalizer": null,
        "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "use_regex": false },
        "post_processor": { "type": "RobertaProcessing", "sep": ["</s>", 2], "cls": ["<s>", 0] },
        "model": { "type": "BPE", "vocab": {}, "merges": [] }
    });
    let err = tokenizer(&tok, Named::default()).unwrap_err().to_string();
    assert!(err.contains("use_regex is false"), "{err}");
    let mut ok = tok.clone();
    ok["pre_tokenizer"]["use_regex"] = true.into();
    assert_eq!(tokenizer(&ok, Named::default()).unwrap()["bpe"], json!({ "add_prefix_space": false }));
}

/// A Split with a pattern the core matches before a ByteLevel that
/// splits nothing, as GPT-OSS's file and Granite Embedding R2
/// multilingual's have it, names that pattern; any other Split or step
/// order is refused.
#[test]
fn byte_level_bpe_after_a_split_names_its_pattern() {
    let split = |regex: &str| json!({ "type": "Split", "pattern": { "Regex": regex }, "behavior": "Isolated", "invert": false });
    let byte_level =
        json!({ "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false });
    let tok = |pre: Value| {
        json!({
            "added_tokens": [added("<s>", 0), added("</s>", 2)],
            "normalizer": null,
            "pre_tokenizer": pre,
            "post_processor": { "type": "RobertaProcessing", "sep": ["</s>", 2], "cls": ["<s>", 0] },
            "model": { "type": "BPE", "vocab": {}, "merges": [], "ignore_merges": true }
        })
    };
    for (regex, name) in [
        (turbo::bpe::O200K, "BPE_PATTERN_O200K"),
        (turbo::bpe::LLAMA3, "BPE_PATTERN_LLAMA3"),
        (turbo::bpe::QWEN2, "BPE_PATTERN_QWEN2"),
    ] {
        let pre = json!({ "type": "Sequence", "pretokenizers": [split(regex), byte_level.clone()] });
        let got = tokenizer(&tok(pre), Named::default()).unwrap();
        assert_eq!(got["bpe"], json!({ "add_prefix_space": false, "pattern": name, "ignore_merges": true }));
    }
    let mut regex_byte_level = byte_level.clone();
    regex_byte_level["use_regex"] = true.into();
    let mut inverted = split(turbo::bpe::O200K);
    inverted["invert"] = true.into();
    for (pre, want) in [
        (
            json!({ "type": "Sequence", "pretokenizers": [split(r"\s+"), byte_level.clone()] }),
            "not one the core matches",
        ),
        (
            json!({ "type": "Sequence", "pretokenizers": [split(turbo::bpe::O200K), regex_byte_level] }),
            "without use_regex",
        ),
        (json!({ "type": "Sequence", "pretokenizers": [inverted, byte_level.clone()] }), "not inverted"),
        (json!({ "type": "Sequence", "pretokenizers": [byte_level.clone(), split(turbo::bpe::O200K)] }), "not a Split"),
        (json!({ "type": "Sequence", "pretokenizers": [split(turbo::bpe::O200K)] }), "of a Split and a ByteLevel"),
    ] {
        let err = tokenizer(&tok(pre), Named::default()).unwrap_err().to_string();
        assert!(err.contains(want), "{want}: {err}");
    }
}

#[test]
fn config_json_pad_token_id_names_the_pad_and_must_agree_with_the_files() {
    // xlm-roberta-base keeps no special_tokens_map.json: config.json's
    // pad_token_id is the only file that names its padding token.
    let model = json!({ "pad_token_id": 1 });
    let t = tokenizer(&unigram(), Named { model: Some(&model), ..Named::default() }).unwrap();
    let pad = t["special_tokens"].as_array().unwrap().iter().find(|s| s["role"] == "SPECIAL_PAD").unwrap();
    assert_eq!((pad["content"].as_str(), pad["id"].as_u64()), (Some("<pad>"), Some(1)));
    let config = json!({ "pad_token": "<pad>" });
    let other = json!({ "pad_token_id": 0 });
    let err = tokenizer(&unigram(), Named { config: Some(&config), model: Some(&other), ..Named::default() })
        .unwrap_err()
        .to_string();
    assert!(err.contains("pad_token_id is 0; they must agree"), "{err}");
    // An id that names no token says where it came from.
    let missing = json!({ "pad_token_id": 9 });
    let err = tokenizer(&unigram(), Named { model: Some(&missing), ..Named::default() }).unwrap_err().to_string();
    assert!(err.starts_with("config.json pad_token_id 9 is not one of"), "{err}");
}

#[test]
fn mask_token_flag_fills_a_missing_mask_and_must_match_a_named_one() {
    let mut tok = unigram();
    tok["added_tokens"].as_array_mut().unwrap().push(added("<mask>", 4));
    let t = tokenizer(&tok, Named { mask: Some("<mask>"), ..Named::default() }).unwrap();
    assert!(t["special_tokens"].as_array().unwrap().iter().any(|s| s["role"] == "SPECIAL_MASK" && s["id"] == 4));
    let config = json!({ "mask_token": "<s>" });
    let err = tokenizer(&tok, Named { config: Some(&config), mask: Some("<mask>"), ..Named::default() })
        .unwrap_err()
        .to_string();
    assert!(err.contains("--mask-token \"<mask>\", but the tokenizer files name \"<s>\""), "{err}");
}

#[test]
fn bos_and_eos_come_from_their_own_sides_of_text() {
    let roles = |t: &Value| -> Vec<(String, String)> {
        t["special_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|s| s["role"] == "SPECIAL_BOS" || s["role"] == "SPECIAL_EOS")
            .map(|s| (s["role"].as_str().unwrap().to_owned(), s["content"].as_str().unwrap().to_owned()))
            .collect()
    };
    let single = |ids: &[&str]| -> Value {
        let parts: Vec<Value> = ids
            .iter()
            .map(|id| match *id {
                "A" => json!({ "Sequence": { "id": "A", "type_id": 0 } }),
                t => json!({ "SpecialToken": { "id": t, "type_id": 0 } }),
            })
            .collect();
        json!({ "type": "TemplateProcessing", "single": parts })
    };
    let mut tok = bert();
    // A leading special alone is BOS, never EOS too (#3853).
    tok["post_processor"] = single(&["[CLS]", "A"]);
    let t = tokenizer(&tok, Named::default()).unwrap();
    assert_eq!(roles(&t), [("SPECIAL_BOS".to_owned(), "[CLS]".to_owned())]);
    assert_eq!(t["template"], json!(["[CLS]", "$TEXT"]));
    tok["post_processor"] = single(&["A", "[SEP]"]);
    assert_eq!(roles(&tokenizer(&tok, Named::default()).unwrap()), [("SPECIAL_EOS".to_owned(), "[SEP]".to_owned())]);
    // Two specials on one side name no single role.
    tok["post_processor"] = single(&["[CLS]", "[MASK]", "A", "[SEP]"]);
    let err = tokenizer(&tok, Named::default()).unwrap_err().to_string();
    assert!(err.contains("has 2 special tokens before $TEXT; the manifest names one BOS"), "{err}");
    tok["post_processor"] = single(&["[CLS]", "[SEP]"]);
    assert!(tokenizer(&tok, Named::default()).unwrap_err().to_string().contains("has no $TEXT"));
}
