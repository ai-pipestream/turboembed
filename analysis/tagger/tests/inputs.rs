//! What the tagger annotators take from a document: each token in exactly
//! one sequence, sentences on the view's character boundaries, the
//! document's subwords in place of tokenizing again when they are this
//! model's, and rows with room for one piece.

mod common;

use common::*;
use serde_json::{Value, json};
use turbo_analysis::{Annotator, Document, Key, Span, Spans, View, ViewId};
use turbo_analysis_embed::{EncoderOptions, SubwordAnnotator};
use turbo_analysis_layers::{Sentences, Tokens};
use turbo_scratch::Scratch;
use turbo_tagger::{EntityTagger, HeadRunner, PosTagger, WordEncoder};

fn sentences(spans: &[(u32, u32)]) -> Sentences {
    let mut s = Spans::new(ViewId::SOURCE);
    for &(a, b) in spans {
        s.push(Span::new(a, b));
    }
    Sentences { spans: s }
}

#[test]
fn a_token_across_sentences_or_outside_them_is_refused_by_both_annotators() {
    let dir = bundle("ownership", |_| {});
    let o = EncoderOptions::default();
    let (pos, ner) = (PosTagger::open(&dir, None, &o).unwrap(), EntityTagger::open(&dir, None, &o).unwrap());
    let doc = Document::new("Paris");
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let toks = tokens("Paris");
    for (name, s) in
        [("split", sentences(&[(0, 2), (2, 5)])), ("none", sentences(&[])), ("short", sentences(&[(0, 3)]))]
    {
        assert!(HeadRunner::sequences(view, &toks, Some(&s)).is_err(), "{name}");
        assert!(pos.annotate((view, &toks, None, Some(&s))).is_err(), "{name}: pos");
        assert!(ner.annotate((view, &toks, None, Some(&s))).is_err(), "{name}: entities");
    }
    let whole = sentences(&[(0, 5)]);
    assert_eq!(HeadRunner::sequences(view, &toks, Some(&whole)).unwrap(), [vec![0]]);
}

#[test]
fn a_sentence_off_a_character_boundary_is_refused() {
    let text = "\u{1F600} ok";
    let doc = Document::new(text);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let toks = tokens(text);
    assert!(HeadRunner::sequences(view, &toks, Some(&sentences(&[(0, 2), (2, 7)]))).is_err());
    assert_eq!(HeadRunner::sequences(view, &toks, Some(&sentences(&[(0, 4), (5, 7)]))).unwrap(), [[0], [1]]);
}

fn subwords(dir: &std::path::Path, view: &View, toks: &Tokens) -> turbo_analysis_layers::Subwords {
    SubwordAnnotator::open(dir).unwrap().annotate((view, Some(toks))).unwrap().0
}

#[test]
fn this_models_subwords_are_read_without_tokenizing_again() {
    let dir = bundle("subwords", |_| {});
    let doc = Document::new(TEXT);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let toks = tokens(TEXT);
    let sub = subwords(&dir, view, &toks);
    let seqs = HeadRunner::sequences(view, &toks, None).unwrap();
    let mut enc = WordEncoder::open(&dir, &EncoderOptions::default()).unwrap();
    assert!(enc.reads(view, &sub, &toks).unwrap());
    for pooling in [turbo::manifest::WordPooling::First, turbo::manifest::WordPooling::Mean] {
        let before = enc.tokenized();
        let reused = enc.token_features(view, &toks, &seqs, Some(&sub), pooling).unwrap();
        assert_eq!(enc.tokenized(), before, "no word tokenized again");
        let fresh = enc.token_features(view, &toks, &seqs, None, pooling).unwrap();
        assert_eq!(enc.tokenized(), before + toks.spans.len() as u64);
        assert_eq!(reused, fresh, "{pooling:?}");
    }
    let o = EncoderOptions::default();
    let pos = PosTagger::open(&dir, None, &o).unwrap();
    let with = pos.annotate((view, &toks, Some(&sub), None)).unwrap().0;
    let without = pos.annotate((view, &toks, None, None)).unwrap().0;
    assert_eq!(with.tags, without.tags);

    // Subwords of another model are refused; ones made without the
    // tokens are passed over and the words tokenized.
    let mut other = subwords(&dir, view, &toks);
    other.model.sha256 = "0".repeat(64);
    assert!(enc.reads(view, &other, &toks).is_err());
    assert!(pos.annotate((view, &toks, Some(&other), None)).is_err());
    let mut loose = subwords(&dir, view, &toks);
    loose.token = None;
    assert!(!enc.reads(view, &loose, &toks).unwrap());
    let before = enc.tokenized();
    enc.token_features(view, &toks, &seqs, Some(&loose), turbo::manifest::WordPooling::First).unwrap();
    assert_eq!(enc.tokenized(), before + toks.spans.len() as u64);
}

#[test]
fn tokens_inside_a_word_are_tokenized_on_their_own() {
    // Codex's case: `unaffable` cut into una|ffa|ble. In context WordPiece
    // gives `ffa` and `ble` continuation pieces; each token alone is read
    // as a word, which is how the head trains.
    let dir = bundle("inside-a-word", |_| {});
    let text = "unaffable";
    let doc = Document::new(text);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let mut spans = Spans::new(ViewId::SOURCE);
    for (a, b) in [(0, 3), (3, 6), (6, 9)] {
        spans.push(Span::new(a, b));
    }
    let toks = Tokens { spans, sentence: None };
    let sub = subwords(&dir, view, &toks);
    let mut enc = WordEncoder::open(&dir, &EncoderOptions::default()).unwrap();
    assert!(!enc.reads(view, &sub, &toks).unwrap(), "continuation pieces are not the tokens' own");
    let seqs = HeadRunner::sequences(view, &toks, None).unwrap();
    let pooling = turbo::manifest::WordPooling::Mean;
    let before = enc.tokenized();
    let given = enc.token_features(view, &toks, &seqs, Some(&sub), pooling).unwrap();
    assert_eq!(enc.tokenized(), before + 3, "the words are tokenized");
    let words = vec!["una", "ffa", "ble"];
    assert_eq!(given[0], enc.features(&[words], pooling).unwrap()[0]);
    let pos = PosTagger::open(&dir, None, &EncoderOptions::default()).unwrap();
    let with = pos.annotate((view, &toks, Some(&sub), None)).unwrap().0;
    let without = pos.annotate((view, &toks, None, None)).unwrap().0;
    assert_eq!(with.tags, without.tags);
}

#[test]
fn tokens_the_normalizer_joins_are_tokenized_on_their_own() {
    // Codex's case: U+0085 parts `una` from `ffable` in the raw text, but
    // clean_text deletes it, so WordPiece reads one word `unaffable` and
    // gives `ffable` continuation pieces.
    let dir = bundle("normalizer-joins", |_| {});
    let text = "una\u{85}ffable";
    let doc = Document::new(text);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let mut spans = Spans::new(ViewId::SOURCE);
    for (a, b) in [(0, 3), (5, 11)] {
        spans.push(Span::new(a, b));
    }
    let toks = Tokens { spans, sentence: None };
    let sub = subwords(&dir, view, &toks);
    let mut enc = WordEncoder::open(&dir, &EncoderOptions::default()).unwrap();
    assert!(!enc.reads(view, &sub, &toks).unwrap(), "the pieces are of one joined word");
    let seqs = HeadRunner::sequences(view, &toks, None).unwrap();
    let pooling = turbo::manifest::WordPooling::Mean;
    let given = enc.token_features(view, &toks, &seqs, Some(&sub), pooling).unwrap();
    assert_eq!(given[0], enc.features(&[vec!["una", "ffable"]], pooling).unwrap()[0]);
}

#[test]
fn rows_with_room_for_one_piece_are_read_in_one_piece_windows() {
    let dir = bundle("one-piece", |_| {});
    // Two special tokens and one piece.
    let mut enc = WordEncoder::open(&dir, &EncoderOptions { max_seq: 3, ..EncoderOptions::default() }).unwrap();
    assert_eq!(enc.width(), 1);
    let words: Vec<&str> = TEXT.split(' ').collect();
    let f = enc.features(std::slice::from_ref(&words), turbo::manifest::WordPooling::Mean).unwrap().remove(0);
    assert_eq!(f.len(), words.len() * enc.hidden());
    assert!(f.iter().all(|v| v.is_finite()));
    assert!(WordEncoder::open(&dir, &EncoderOptions { max_seq: 2, ..EncoderOptions::default() }).is_err());
}

/// The tiny ModernBERT as a byte-level BPE without an unknown token:
/// the pieces of bytes 0 and 1 renamed so that no text reaches them, and
/// no SPECIAL_UNK in the manifest. Such a tokenizer drops a byte its
/// vocabulary lacks.
fn bpe_without_an_unknown_token(name: &str) -> Scratch {
    let from = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-modernbert-bundle");
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-tagger-{}-{name}", std::process::id())));
    for f in ["weights/model.safetensors", "reference/reference.safetensors"] {
        std::fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
        std::fs::copy(from.join(f), dir.join(f)).unwrap();
    }
    let mut tok: Value = serde_json::from_slice(&std::fs::read(from.join("tokenizer.json")).unwrap()).unwrap();
    assert!(tok["model"]["unk_token"].is_null());
    let chars = turbo::bpe::byte_chars();
    let vocab = tok["model"]["vocab"].as_object_mut().unwrap();
    for b in [0u8, 1] {
        let id = vocab.remove(&chars[b as usize].to_string()).unwrap();
        vocab.insert(format!("\u{e000}gone{b}"), id);
    }
    let tok = serde_json::to_vec(&tok).unwrap();
    std::fs::write(dir.join("tokenizer.json"), &tok).unwrap();
    let mut m: Value = serde_json::from_slice(&std::fs::read(from.join("manifest.json")).unwrap()).unwrap();
    m["tokenizer"]["special_tokens"].as_array_mut().unwrap().retain(|s| s["role"] != "SPECIAL_UNK");
    m["tokenizer"]["added_tokens"] = json!([{ "content": "<unk>", "id": 3, "special": true }]);
    let file = m["files"].as_array_mut().unwrap().iter_mut().find(|f| f["path"] == "tokenizer.json").unwrap();
    file["size"] = json!(tok.len());
    file["sha256"] = json!(turbo::bundle::sha256_hex(&tok));
    std::fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    dir
}

/// A word made only of bytes the vocabulary lacks has no piece when the
/// tokenizer has no unknown token to write for them. Its row then holds
/// the pad token, an id of the vocabulary, and the sequence is read. A
/// tokenizer with an unknown token keeps writing that one.
#[test]
fn a_word_with_no_piece_is_read_when_the_tokenizer_has_no_unknown_token() {
    let dir = bpe_without_an_unknown_token("no-unk-word");
    let mut enc = WordEncoder::open(&dir, &EncoderOptions::default()).unwrap();
    let pooling = turbo::manifest::WordPooling::Mean;
    for word in ["\u{1}", "\u{0}\u{1}"] {
        assert_eq!(enc.pieces(word).unwrap(), [1], "{word:?} is the pad token");
    }
    let read = enc.features(&[vec!["the", "\u{1}", "fox"]], pooling).unwrap().remove(0);
    assert_eq!(read.len(), 3 * enc.hidden());
    assert!(read.iter().all(|v| v.is_finite()));
    // Inside a word the byte is dropped and the word's other pieces stay.
    assert_eq!(enc.pieces("!\u{1}!").unwrap(), enc.pieces("!!").unwrap());

    // The tiny BERT cleans the control character away and has [UNK].
    let dir = bundle("unk-word", |_| {});
    let mut enc = WordEncoder::open(&dir, &EncoderOptions::default()).unwrap();
    assert_eq!(enc.pieces("\u{1}").unwrap(), [100], "the unknown token");
}
