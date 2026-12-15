//! A DeBERTa-v2 checkpoint that ships spm.model, as every published
//! DeBERTa-v3 checkpoint does, imports from it: the tokenizer block is
//! the one `turbo-bundle deberta-convert` writes for that model, the file
//! is carried unchanged, and the tokenizer.json transformers converts from
//! it (which strips before the character map, an order the core refuses)
//! is never read. What DeBERTa's tokenizer does besides SentencePiece is
//! refused by name, with nothing written.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use turbo::bundle::Bundle;
use turbo::manifest::{PromptRole, Truncation};
use turbo::sentencepiece::SentencePiece;
use turbo::tokenizer::{Encode, Tokenizer};
use turbo_bundle::import::{self, Options};
use turbo_bundle::recipe::Recipe;

use crate::support::{json, reference, root, scratch, tiny_deberta};

/// DeBERTa-v3's piece layout ([PAD], [CLS], [SEP] control pieces, then
/// [UNK]) with a few word pieces, and the normalizer of testdata's T5
/// model (nmt_nfkc, a dummy prefix, extra whitespace removed), as
/// DeBERTa-v3's spm.model has.
fn deberta_spm() -> Vec<u8> {
    let pieces: [(&str, f32, u8); 14] = [
        ("[PAD]", 0.0, 3),
        ("[CLS]", 0.0, 3),
        ("[SEP]", 0.0, 3),
        ("[UNK]", 0.0, 2),
        ("\u{2581}", -2.0, 1),
        ("\u{2581}hello", -1.0, 1),
        ("\u{2581}world", -1.0, 1),
        ("h", -5.0, 1),
        ("e", -5.0, 1),
        ("l", -5.0, 1),
        ("o", -5.0, 1),
        ("w", -5.0, 1),
        ("r", -5.0, 1),
        ("d", -5.0, 1),
    ];
    let mut out = Vec::new();
    for (text, score, kind) in pieces {
        let mut p = vec![10, text.len() as u8];
        p.extend_from_slice(text.as_bytes());
        p.push(21);
        p.extend_from_slice(&score.to_le_bytes());
        p.extend_from_slice(&[24, kind]);
        out.extend_from_slice(&[10, p.len() as u8]);
        out.extend(p);
    }
    out.extend(normalizer_spec(&fs::read(root().join("testdata/sentencepiece/t5.model")).unwrap()));
    out
}

/// The encoded `normalizer_spec` field (3) of a SentencePiece model.
fn normalizer_spec(model: &[u8]) -> &[u8] {
    fn varint(b: &[u8], pos: &mut usize) -> usize {
        let mut out = 0;
        for shift in (0..64).step_by(7) {
            let byte = b[*pos];
            *pos += 1;
            out |= usize::from(byte & 127) << shift;
            if byte < 128 {
                return out;
            }
        }
        panic!("varint");
    }
    let mut pos = 0;
    while pos < model.len() {
        let start = pos;
        let key = varint(model, &mut pos);
        assert_eq!(key & 7, 2, "a length-delimited field");
        let len = varint(model, &mut pos);
        pos += len;
        if key >> 3 == 3 {
            return &model[start..pos];
        }
    }
    panic!("normalizer missing");
}

/// The small DeBERTa with spm.model in place of its tokenizer.json.
fn spm_checkpoint(dir: &Path) -> PathBuf {
    let ckpt = tiny_deberta(dir);
    fs::remove_file(ckpt.join("tokenizer.json")).unwrap();
    fs::write(ckpt.join("spm.model"), deberta_spm()).unwrap();
    ckpt
}

/// The tokenizer.json transformers' DebertaV2Converter writes for
/// [`deberta_spm`]: Strip before the character map, and a Sequence of one
/// Metaspace.
fn converted(ckpt: &Path) {
    let vocab: Vec<Value> = ["[PAD]", "[CLS]", "[SEP]", "[UNK]", "\u{2581}", "\u{2581}hello", "\u{2581}world"]
        .iter()
        .map(|p| json!([p, 0.0]))
        .collect();
    let added: Vec<Value> = ["[PAD]", "[CLS]", "[SEP]", "[UNK]"]
        .iter()
        .enumerate()
        .map(|(id, c)| json!({ "id": id, "content": c, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }))
        .collect();
    let tok = json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": { "type": "Sequence", "normalizers": [
            { "type": "Strip", "strip_left": true, "strip_right": true },
            { "type": "Precompiled", "precompiled_charsmap": "" },
            { "type": "Replace", "pattern": { "Regex": " {2,}" }, "content": " " },
        ] },
        "pre_tokenizer": { "type": "Sequence", "pretokenizers": [
            { "type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": true },
        ] },
        "post_processor": { "type": "TemplateProcessing",
            "single": [{ "SpecialToken": { "id": "[CLS]", "type_id": 0 } }, { "Sequence": { "id": "A", "type_id": 0 } },
                       { "SpecialToken": { "id": "[SEP]", "type_id": 0 } }],
            "special_tokens": { "[CLS]": { "id": "[CLS]", "ids": [1], "tokens": ["[CLS]"] },
                                "[SEP]": { "id": "[SEP]", "ids": [2], "tokens": ["[SEP]"] } } },
        "model": { "type": "Unigram", "unk_id": 3, "vocab": vocab, "byte_fallback": false },
    });
    fs::write(ckpt.join("tokenizer.json"), serde_json::to_vec_pretty(&tok).unwrap()).unwrap();
}

/// The command line the small DeBERTa's files leave unstated.
const FLAGS: [&str; 8] = [
    "--id",
    "turboembed/tiny-deberta",
    "--source",
    "https://github.com/ai-pipestream/turboembed",
    "--commit",
    "f040d8d433e742f26023553192e8a29aa066358a",
    "--max-batch",
    "8",
];

fn import_into(ckpt: &Path, out: &Path) {
    let args: Vec<&str> = FLAGS.iter().copied().chain([ckpt.to_str().unwrap(), out.to_str().unwrap()]).collect();
    import::cli(&args).unwrap();
}

#[test]
fn a_deberta_with_spm_model_imports_from_it() {
    let d = scratch("deberta-spm").until_exit();
    let ckpt = spm_checkpoint(&d);
    let out = d.join("bundle");
    import_into(&ckpt, &out);

    let spm = deberta_spm();
    let m = json(&out.join("manifest.json"));
    let convert = turbo_bundle::deberta::tokenizer_manifest(&SentencePiece::parse(&spm).unwrap()).unwrap();
    assert_eq!(m["tokenizer"], convert, "the block deberta-convert writes for this model");
    assert_eq!(m["tokenizer"]["file"], "spm.model");
    assert_eq!(m["tokenizer"]["template"], json!(["[CLS]", "$TEXT", "[SEP]"]));
    assert_eq!(fs::read(out.join("spm.model")).unwrap(), spm, "spm.model is carried unchanged");
    assert!(!out.join("tokenizer.json").exists());

    // The sealed bundle runs SentencePiece: the extra space removed, the
    // words as their pieces, between [CLS] and [SEP].
    let b = Bundle::open(&out).unwrap();
    let tok = Tokenizer::load(&b).unwrap();
    let opts =
        Encode { add_special_tokens: true, truncation: Truncation::Right, max_tokens: 16, prompt: PromptRole::None };
    assert_eq!(tok.encode("hello  world ", opts).unwrap(), [1, 5, 6, 2]);
    let r = reference(&out.join("reference/reference.safetensors"));
    let width = r.ids.len() / r.lengths.len();
    assert!(r.ids.chunks(width).all(|row| row[0] == 1), "every case starts with [CLS]");

    let recipe = Recipe::load(&import::recipe_path(&out)).unwrap();
    let carried = recipe.upstream.iter().find(|u| u.path == "spm.model").expect("spm.model is read");
    assert_eq!(carried.to.as_deref(), Some("spm.model"));
}

#[test]
fn spm_model_is_read_and_the_converted_tokenizer_json_never_is() {
    let d = scratch("deberta-spm-converted").until_exit();
    let ckpt = spm_checkpoint(&d);
    converted(&ckpt);
    let out = d.join("bundle");
    import_into(&ckpt, &out);
    assert!(!out.join("tokenizer.json").exists());
    let recipe = Recipe::load(&import::recipe_path(&out)).unwrap();
    let read: Vec<&str> = recipe.upstream.iter().map(|u| u.path.as_str()).collect();
    assert!(read.contains(&"spm.model") && !read.contains(&"tokenizer.json"), "{read:?}");

    // Without spm.model the converted file is refused, and the refusal
    // says what imports instead.
    fs::remove_file(ckpt.join("spm.model")).unwrap();
    let err = import::import(&ckpt, &d.join("again"), &Options::default()).unwrap_err();
    assert!(err.contains("pre_tokenizer") && err.contains("spm.model"), "{err}");
    fs::remove_file(ckpt.join("tokenizer.json")).unwrap();
    let err = import::import(&ckpt, &d.join("again"), &Options::default()).unwrap_err();
    assert!(err.contains("no tokenizer.json") && err.contains("spm.model"), "{err}");
    assert!(!d.join("again").exists() && !d.join("again.recipe.json").exists());
}

/// The spm checkpoint with `file` edited by `f`: the refusal, once nothing
/// was written.
fn refused(name: &str, file: &str, f: impl FnOnce(&mut Value)) -> String {
    let d = scratch(&format!("deberta-spm-{name}")).until_exit();
    let ckpt = spm_checkpoint(&d);
    let path = ckpt.join(file);
    let mut v = if path.exists() { json(&path) } else { json!({}) };
    f(&mut v);
    fs::write(&path, serde_json::to_vec_pretty(&v).unwrap()).unwrap();
    let out = d.join("bundle");
    let err = import::import(&ckpt, &out, &Options::default()).err().unwrap_or_else(|| panic!("{name}: imported"));
    let left: Vec<_> =
        fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name()).filter(|n| n != "tiny-deberta").collect();
    assert!(left.is_empty(), "{name}: a refused import left {left:?}");
    err
}

#[test]
fn what_deberta_does_besides_sentencepiece_is_refused_by_name() {
    let err = refused("lower", "tokenizer_config.json", |v| v["do_lower_case"] = true.into());
    assert!(err.contains("do_lower_case"), "{err}");
    let err = refused("punct", "tokenizer_config.json", |v| v["split_by_punct"] = true.into());
    assert!(err.contains("split_by_punct"), "{err}");
    let err = refused("cls", "special_tokens_map.json", |v| v["cls_token"] = "<s>".into());
    assert!(err.contains("special_tokens_map.json") && err.contains("cls_token"), "{err}");
    let err = refused("added", "added_tokens.json", |v| v["[NEW]"] = 14.into());
    assert!(err.contains("added_tokens.json") && err.contains("\"[NEW]\""), "{err}");
    let err = refused("decoder", "tokenizer_config.json", |v| {
        v["added_tokens_decoder"] = json!({ "14": { "content": "<<ENT>>", "special": true } })
    });
    assert!(err.contains("\"<<ENT>>\""), "{err}");
}

#[test]
fn the_mask_token_and_the_pieces_themselves_may_be_added_tokens() {
    // DeBERTa-v3's tokenizer_config.json names [PAD], [CLS], [SEP] and
    // [UNK], which are pieces, and [MASK] at 128000, which is not.
    let d = scratch("deberta-spm-mask").until_exit();
    let ckpt = spm_checkpoint(&d);
    let decoder: serde_json::Map<String, Value> = ["[PAD]", "[CLS]", "[SEP]", "[UNK]"]
        .iter()
        .enumerate()
        .map(|(id, c)| (id.to_string(), json!({ "content": c, "special": true })))
        .chain([("128000".to_owned(), json!({ "content": "[MASK]", "special": true }))])
        .collect();
    let path = ckpt.join("tokenizer_config.json");
    let mut v = json(&path);
    v["added_tokens_decoder"] = Value::Object(decoder);
    fs::write(&path, serde_json::to_vec_pretty(&v).unwrap()).unwrap();
    import_into(&ckpt, &d.join("bundle"));
}
