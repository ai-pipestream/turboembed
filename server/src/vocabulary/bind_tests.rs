//! Stored learned vocabulary binding tests for `#`-prefixed terms and
//! metadata lines before the column header (`#2807`).

use std::sync::Arc;

use turbo_analysis::{Analyzer, Document, Key, Layer, Provenance, Span, Spans, View, ViewId};
use turbo_analysis_layers::{Sentences, Strs, Terms, Tokens};
use turbo_glossary_layers::GlossaryTerms;
use turbo_keywords::Keywords;

use super::*;
use crate::proto::vocabulary::{DictionaryArtifactDescriptor, LearnVocabularyHeader, VocabularyArtifactDescriptor};
use crate::vocabulary::{Dictionary, Learner, Options, finish};

fn temp_store(name: &str) -> (turbo_scratch::Scratch, Arc<Store>) {
    let dir =
        turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("bind-tests-{name}-{}", std::process::id())));
    std::fs::create_dir_all(&*dir).unwrap();
    let store = Arc::new(Store::open(&dir).unwrap());
    (dir, store)
}

fn seed_dictionary(store: &Store, id: &str, bytes: &[u8]) {
    let d = Dictionary {
        descriptor: DictionaryArtifactDescriptor {
            artifact_id: id.into(),
            format_id: "plain-word-list".into(),
            language: "en".into(),
            name: "seeds".into(),
            entry_count: bytes.split(|&b| b == b'\n').filter(|l| !l.is_empty()).count() as u64,
            byte_size: bytes.len() as u64,
            sha256: turbo_maxent::sha256(bytes).to_hex(),
        },
        has_header_row: false,
    };
    store.put_dictionary(d, bytes, None).unwrap();
}

fn store_learned(store: &Store, h: &LearnVocabularyHeader, docs: &[&str]) -> (VocabularyArtifactDescriptor, String) {
    let seed = store.dictionary(&h.dictionary_artifact_id);
    let mut learner = Learner::new(Options::new(h, 5).unwrap());
    for d in docs {
        learner.add(d);
    }
    let (desc, bytes) = finish(store, seed.as_ref(), learner, h).unwrap();
    let text = String::from_utf8(bytes.clone()).unwrap();
    let (stored, _) = store.put_vocabulary(desc, &bytes).unwrap();
    (stored, text)
}

fn put_raw_vocab(store: &Store, id: &str, text: &str) -> VocabularyArtifactRef {
    let bytes = text.as_bytes();
    let sha256 = turbo_maxent::sha256(bytes).to_hex();
    let desc = VocabularyArtifactDescriptor {
        artifact_id: id.into(),
        language: "en".into(),
        documents: 1,
        tokens: 1,
        term_count: 1,
        ngram_count: 0,
        byte_size: bytes.len() as u64,
        sha256: sha256.clone(),
        seed_dictionary_artifact_id: String::new(),
    };
    store.put_vocabulary(desc, bytes).unwrap();
    VocabularyArtifactRef { artifact_id: id.into(), sha256 }
}

/// Builds a document whose tokens are single-space separated `words`, so
/// `#`-prefixed tokens reach both stopword/YAKE and glossary annotators.
fn tokenized_doc(words: &[&str]) -> Document {
    let mut text = String::new();
    let mut spans = Spans::new(ViewId::SOURCE);
    let mut surface = Strs::default();
    let mut folded = Strs::default();
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            text.push(' ');
        }
        let start = text.len() as u32;
        text.push_str(w);
        spans.push(Span::new(start, text.len() as u32));
        surface.push(w);
        folded.push(&w.to_lowercase());
    }
    let len = text.len() as u32;
    let mut doc = Document::new(text);
    let mut s_spans = Spans::new(ViewId::SOURCE);
    s_spans.push(Span::new(0, len));
    let by = Provenance::by("test");
    doc.add(&Key::DEFAULT, Sentences { spans: s_spans }, by.clone()).unwrap();
    doc.add(&Key::DEFAULT, Tokens { spans, sentence: None }, by.clone()).unwrap();
    doc.add(&Key::DEFAULT, Terms { surface, folded, stem: None, lemma: None }, by).unwrap();
    doc
}

fn run_bound(resolved: &ResolvedVocabulary, words: &[&str]) -> (Vec<String>, Vec<String>, Vec<(String, String)>) {
    let sw = resolved.stopwords.as_ref().expect("resolved stopwords");
    let gloss = resolved.glossary.as_ref().expect("resolved glossary");
    let analyzer = Analyzer::builder()
        .given(Key::<View>::DEFAULT)
        .given(Key::<Sentences>::DEFAULT)
        .given(Key::<Tokens>::DEFAULT)
        .given(Key::<Terms>::DEFAULT)
        .add(sw.stopword_annotator())
        .add(sw.yake_annotator())
        .add(gloss.annotator())
        .build()
        .unwrap();
    let mut docs = vec![tokenized_doc(words)];
    assert_eq!(analyzer.run(&mut docs)[0], Ok(()));
    let doc = docs.pop().unwrap();
    let text = doc.text(ViewId::SOURCE);
    let toks = doc.get::<Tokens>().unwrap();
    let stop = doc.get::<Stopwords>().unwrap();
    let flagged: Vec<String> = toks
        .spans
        .iter()
        .zip(&stop.stop)
        .filter(|&(_, &f)| f)
        .map(|((_, s), _)| text[s.start as usize..s.end as usize].to_owned())
        .collect();
    let kws = doc.get::<Keywords>().unwrap();
    let phrases: Vec<String> = (0..kws.len()).map(|i| kws.phrase.get(i).to_owned()).collect();
    let gt = doc.get::<GlossaryTerms>().unwrap();
    let matched: Vec<(String, String)> = gt
        .spans
        .iter()
        .zip(&gt.entry)
        .map(|((_, s), &ix)| (gt.glossary.get(ix).id.to_owned(), text[s.start as usize..s.end as usize].to_owned()))
        .collect();
    (flagged, phrases, matched)
}

#[test]
fn stored_learned_artifact_preserves_hash_rows_after_apple_in_both_bindings() {
    let (_dir, store) = temp_store("hash-after-apple");
    seed_dictionary(&store, "seed-hash", b"#hashtag\n#hash tag\n");
    let hdr = LearnVocabularyHeader {
        language: "en".into(),
        min_term_frequency: 1,
        lowercase: true,
        include_ngrams: true,
        min_ngram_size: 2,
        max_ngram_size: 2,
        min_pmi: -100.0,
        dictionary_artifact_id: "seed-hash".into(),
        ..Default::default()
    };
    let (desc, tsv) = store_learned(&store, &hdr, &["apple", "apple"]);
    assert!(tsv.starts_with("# turbo-vocabulary 1\n# language=en\t"), "{tsv}");
    let data: Vec<&str> = tsv.lines().skip(3).collect();
    assert!(data[0].starts_with("apple\tterm\t2\t2\t"), "{data:?}");
    assert!(data[1].starts_with("#hashtag\tterm\t0\t0\t"), "{data:?}");
    assert!(data[2].starts_with("#hash tag\tngram\t0\t0\t"), "{data:?}");

    let resolver = VocabularyResolver::new(Some(store));
    let art = VocabularyArtifactRef { artifact_id: desc.artifact_id, sha256: desc.sha256 };
    let resolved = resolver
        .resolve_binding(&VocabularyBinding { stopwords: Some(art.clone()), glossary: Some(art) })
        .expect("both bindings resolve");

    let words = ["#Hashtag", "quantum", "apple", "#hashtag", "#hash", "tag"];
    let (flagged, phrases, matched) = run_bound(&resolved, &words);
    assert_eq!(flagged, ["#Hashtag", "apple", "#hashtag"]);
    assert!(phrases.contains(&"quantum".to_owned()), "{phrases:?}");
    assert!(!phrases.iter().any(|p| p.contains("#hashtag") || p.contains("apple")), "{phrases:?}");
    assert_eq!(
        matched,
        [
            ("apple".to_owned(), "apple".to_owned()),
            ("#hashtag".to_owned(), "#hashtag".to_owned()),
            ("#hash tag".to_owned(), "#hash tag".to_owned()),
        ]
    );
}

#[test]
fn stored_learned_artifact_preserves_hash_as_first_or_only_row_in_both_bindings() {
    let (_dir, store) = temp_store("hash-first-and-only");
    seed_dictionary(&store, "seed-first", b"apple\n#hashtag\n");
    let hdr = LearnVocabularyHeader {
        language: "en".into(),
        min_term_frequency: 2,
        lowercase: true,
        dictionary_artifact_id: "seed-first".into(),
        ..Default::default()
    };
    let (first_desc, first_tsv) = store_learned(&store, &hdr, &["banana"]);
    let first_data: Vec<&str> = first_tsv.lines().skip(3).collect();
    assert!(first_data[0].starts_with("#hashtag\tterm\t0\t0\t"), "{first_data:?}");
    assert!(first_data[1].starts_with("apple\tterm\t0\t0\t"), "{first_data:?}");

    seed_dictionary(&store, "seed-only", b"#hashtag\n");
    let only_hdr = LearnVocabularyHeader { dictionary_artifact_id: "seed-only".into(), ..hdr };
    let (only_desc, only_tsv) = store_learned(&store, &only_hdr, &["banana"]);
    let only_data: Vec<&str> = only_tsv.lines().skip(3).collect();
    assert_eq!(only_data.len(), 1, "{only_data:?}");
    assert!(only_data[0].starts_with("#hashtag\tterm\t0\t0\t"), "{only_data:?}");

    let resolver = VocabularyResolver::new(Some(store));
    for desc in [first_desc, only_desc] {
        let r = VocabularyArtifactRef { artifact_id: desc.artifact_id, sha256: desc.sha256 };
        let resolved = resolver
            .resolve_binding(&VocabularyBinding { stopwords: Some(r.clone()), glossary: Some(r) })
            .expect("hash-first and hash-only artifacts resolve");
        let (flagged, _, matched) = run_bound(&resolved, &["#hashtag", "other"]);
        assert_eq!(flagged, ["#hashtag"]);
        assert_eq!(matched, [("#hashtag".to_owned(), "#hashtag".to_owned())]);
    }
}

#[test]
fn parser_accepts_metadata_before_header_and_rejects_malformed_inputs() {
    let valid = b"# turbo-vocabulary 1\r\n# language=en\tdocuments=2\r\n#\nterm\tkind\ttf\tdf\tidf\tpmi\tseed\r\n\
                  #1\tterm\t4\t2\t0.100000\t\t0\r\n\napple\tterm\t2\t1\t0.200000\t\t0\n#a b\tngram\t1\t1\t0.3\t1.0\t1\n\n";
    let got = parse_learned_vocabulary(valid).unwrap();
    assert_eq!(got, [("#1", "term"), ("apple", "term"), ("#a b", "ngram")]);

    let bad: &[(&str, &[u8])] = &[
        ("invalid utf8", b"\xff\xfe"),
        ("empty", b""),
        ("metadata only", b"# turbo-vocabulary 1\n# language=en\n"),
        ("header only", b"# turbo-vocabulary 1\nterm\tkind\ttf\tdf\tidf\tpmi\tseed\n"),
        ("row before header", b"apple\tterm\t1\t1\t0.1\t\t0\nterm\tkind\ttf\tdf\tidf\tpmi\tseed\n"),
        ("wrong header", b"# turbo-vocabulary 1\nword\tkind\ttf\napple\tterm\t1\n"),
        ("header missing trailing tab", b"# turbo-vocabulary 1\nterm\tkind\napple\tterm\t1\n"),
        (
            "hash comment after header",
            b"# turbo-vocabulary 1\nterm\tkind\ttf\tdf\tidf\tpmi\tseed\napple\tterm\t2\t1\t0.2\t\t0\n# trailing comment\n",
        ),
        ("blank term", b"# turbo-vocabulary 1\nterm\tkind\ttf\tdf\tidf\tpmi\tseed\n \tterm\t1\t1\t0.2\t\t0\n"),
        ("blank kind", b"# turbo-vocabulary 1\nterm\tkind\ttf\tdf\tidf\tpmi\tseed\n#hashtag\t \t1\t1\t0.2\t\t0\n"),
        ("no format line", b"term\tkind\ttf\tdf\tidf\tpmi\tseed\napple\tterm\t2\t1\t0.2\t\t0\n"),
        (
            "short row after good ones",
            b"# turbo-vocabulary 1\nterm\tkind\ttf\tdf\tidf\tpmi\tseed\napple\tterm\t2\t1\t0.2\t\t0\npear\tterm\n",
        ),
        ("unknown kind", b"# turbo-vocabulary 1\nterm\tkind\ttf\tdf\tidf\tpmi\tseed\napple\tword\t2\t1\t0.2\t\t0\n"),
    ];
    for &(label, input) in bad {
        assert_eq!(parse_learned_vocabulary(input), Err(ResolveError::Unreadable), "{label}");
    }

    let (_dir, store) = temp_store("ngram-only");
    let ngram_ref = put_raw_vocab(
        &store,
        "vocab-ngram-only",
        "# turbo-vocabulary 1\nterm\tkind\ttf\tdf\tidf\tpmi\tseed\n#hash tag\tngram\t1\t1\t0.1\t1.0\t1\n",
    );
    let resolver = VocabularyResolver::new(Some(store));
    assert!(resolver.resolve_stopwords("vocabulary.stopwords", &ngram_ref).is_err());
    let gloss = resolver.resolve_glossary("vocabulary.glossary", &ngram_ref).expect("ngram-only glossary resolves");
    let doc = tokenized_doc(&["#hash", "tag"]);
    let view = doc.get::<View>().unwrap();
    let toks = doc.get::<Tokens>().unwrap();
    let (terms,) = gloss.annotator().annotate((view, toks, None)).unwrap();
    assert_eq!(terms.glossary.len(), 1);
    assert_eq!(terms.glossary.get(EntryIx(0)).term, "#hash tag");
}

#[test]
fn learned_stopwords_match_case_but_keep_character_width() {
    let (_dir, store) = temp_store("stopword-width");
    let reference = put_raw_vocab(
        &store,
        "vocab-stopword-width",
        "# turbo-vocabulary 1\nterm\tkind\ttf\tdf\tidf\tpmi\tseed\nＡＰＰＬＥ\tterm\t1\t1\t0.1\t\t0\n",
    );
    let resolver = VocabularyResolver::new(Some(store));
    let bound = resolver.resolve_stopwords("vocabulary.stopwords", &reference).unwrap();
    let doc = tokenized_doc(&["ＡＰＰＬＥ", "ａｐｐｌｅ", "apple"]);
    let (view, tokens) = (doc.get::<View>().unwrap(), doc.get::<Tokens>().unwrap());
    let (stopwords,) = bound.stopword_annotator().annotate((view, tokens, None)).unwrap();
    assert_eq!(stopwords.stop, [true, true, false]);
}

#[test]
fn learned_stopwords_preserve_composition_and_yake_uses_folded_terms() {
    let (_dir, store) = temp_store("stopword-composition");
    let reference = put_raw_vocab(
        &store,
        "vocab-stopword-composition",
        "# turbo-vocabulary 1\nterm\tkind\ttf\tdf\tidf\tpmi\tseed\ncafé\tterm\t1\t1\t0.1\t\t0\n",
    );
    let resolver = VocabularyResolver::new(Some(store));
    let bound = resolver.resolve_stopwords("vocabulary.stopwords", &reference).unwrap();
    let doc = tokenized_doc(&["café", "cafe\u{0301}"]);
    let (view, tokens) = (doc.get::<View>().unwrap(), doc.get::<Tokens>().unwrap());
    let (stopwords,) = bound.stopword_annotator().annotate((view, tokens, None)).unwrap();
    assert_eq!(stopwords.stop, [true, false]);

    let mut code = Strs::default();
    code.push("en");
    let language = Language { code, score: vec![1.0] };
    let (terms,) = turbo_stem::TermAnnotator::default()
        .annotate((view, tokens, Some(&language), None, None, None, None, None))
        .unwrap();
    assert_eq!(terms.folded.get(0), "cafe");
    let yake = bound.yake_annotator();
    let entries = yake.inner.extractor().stopwords();
    assert!(entries.contains("café"));
    assert!(!entries.contains(terms.folded.get(0)));
}

/// Glossary binding matches a term with trailing U+202F removed and
/// keeps U+202F inside a term.
#[test]
fn a_term_written_with_white_space_at_its_end_still_matches() {
    let (_dir, store) = temp_store("trailing-space");
    let r = put_raw_vocab(
        &store,
        "vocab-trailing-space",
        "# turbo-vocabulary 1\nterm\tkind\ttf\tdf\tidf\tpmi\tseed\n\
         bonjour\u{202f}\tterm\t1\t1\t0.1\t\t0\n10\u{202f}000\tterm\t1\t1\t0.1\t\t0\n",
    );
    let resolver = VocabularyResolver::new(Some(store));
    let gloss = resolver.resolve_glossary("vocabulary.glossary", &r).expect("glossary resolves");
    let doc = tokenized_doc(&["bonjour", "10\u{202f}000"]);
    let (view, toks) = (doc.get::<View>().unwrap(), doc.get::<Tokens>().unwrap());
    let (terms,) = gloss.annotator().annotate((view, toks, None)).unwrap();
    let mut got: Vec<&str> = (0..terms.glossary.len()).map(|i| terms.glossary.get(EntryIx(i as u32)).term).collect();
    got.sort_unstable();
    assert_eq!(got, ["10\u{202f}000", "bonjour"]);
}

/// A row that breaks the format after good ones refuses the whole
/// artifact: the glossary is not bound with the rows before it.
#[test]
fn a_bad_row_after_good_ones_binds_nothing() {
    let (_dir, store) = temp_store("bad-after-good");
    let r = put_raw_vocab(
        &store,
        "vocab-bad-after-good",
        "# turbo-vocabulary 1\nterm\tkind\ttf\tdf\tidf\tpmi\tseed\n\
         apple\tterm\t2\t1\t0.2\t\t0\npear\tterm\tx\t1\t0.2\t\t0\n",
    );
    let resolver = VocabularyResolver::new(Some(store));
    let e = resolver.resolve_glossary("vocabulary.glossary", &r).expect_err("refused");
    assert_eq!(e.code, TURBO_E_INVALID_ARGUMENT, "{e:?}");
    assert_eq!(e.message, "vocabulary.glossary \"vocab-bad-after-good\": the stored dictionary cannot be read");
}

/// Deletes `id` as an admin client does, through DeleteVocabularyArtifact.
fn delete(store: &Arc<Store>, id: &str) {
    use crate::proto::vocabulary::DeleteVocabularyArtifactRequest;
    use crate::proto::vocabulary::turbo_vocabulary_service_server::TurboVocabularyService;
    let svc = crate::vocabulary::Vocabulary::new(Some(Arc::clone(store)), true);
    let request = tonic::Request::new(DeleteVocabularyArtifactRequest { artifact_id: id.into() });
    let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
    rt.block_on(svc.delete_vocabulary_artifact(request)).unwrap();
}

const ONE_TERM: &str = "# turbo-vocabulary 1\nterm\tkind\ttf\tdf\tidf\tpmi\tseed\napple\tterm\t1\t1\t0.1\t\t0\n";

#[test]
fn a_deleted_artifact_leaves_the_binding_caches() {
    let (_dir, store) = temp_store("delete-evicts");
    seed_dictionary(&store, "dict-gone", b"apple\n");
    let dict = VocabularyArtifactRef {
        artifact_id: "dict-gone".into(),
        sha256: store.dictionary("dict-gone").unwrap().descriptor.sha256,
    };
    let gone = put_raw_vocab(&store, "vocab-gone", ONE_TERM);
    let kept = put_raw_vocab(&store, "vocab-kept", ONE_TERM);
    let resolver = VocabularyResolver::new(Some(Arc::clone(&store)));
    resolver.resolve_stopwords("vocabulary.stopwords", &dict).unwrap();
    for r in [&gone, &kept] {
        resolver.resolve_binding(&VocabularyBinding { stopwords: Some(r.clone()), glossary: Some(r.clone()) }).unwrap();
    }
    assert_eq!(resolver.stopwords.lock().unwrap().len(), 3);

    delete(&store, "dict-gone");
    delete(&store, "vocab-gone");
    let kept = (kept.artifact_id, kept.sha256);
    assert_eq!(resolver.stopwords.lock().unwrap().keys().collect::<Vec<_>>(), [&kept]);
    assert_eq!(resolver.glossaries.lock().unwrap().keys().collect::<Vec<_>>(), [&kept]);
}

#[test]
fn an_artifact_deleted_while_it_binds_is_not_cached() {
    let (_dir, store) = temp_store("delete-race");
    let resolver = VocabularyResolver::new(Some(Arc::clone(&store)));
    let deleting = |id: &'static str| {
        let store = Arc::clone(&store);
        move || delete(&store, id)
    };

    // Each resolve that read the bytes before the delete still answers.
    let r = put_raw_vocab(&store, "vocab-stopwords", ONE_TERM);
    resolver.before_insert.set(deleting("vocab-stopwords"));
    resolver.resolve_stopwords("vocabulary.stopwords", &r).unwrap();
    let r = put_raw_vocab(&store, "vocab-glossary", ONE_TERM);
    resolver.before_insert.set(deleting("vocab-glossary"));
    resolver.resolve_glossary("vocabulary.glossary", &r).unwrap();

    assert!(store.vocabularies().is_empty(), "both deletes ran");
    assert!(resolver.stopwords.lock().unwrap().is_empty());
    assert!(resolver.glossaries.lock().unwrap().is_empty());
}

#[test]
fn deleting_a_csv_during_binding_preserves_header_handling() {
    let (_dir, store) = temp_store("delete-csv-header");
    let bytes = b"id,term\nz,Zebulon\n";
    let reference =
        VocabularyArtifactRef { artifact_id: "dict-header".into(), sha256: turbo_maxent::sha256(bytes).to_hex() };
    let d = Dictionary {
        descriptor: DictionaryArtifactDescriptor {
            artifact_id: reference.artifact_id.clone(),
            sha256: reference.sha256.clone(),
            format_id: "glossary-csv".into(),
            language: "en".into(),
            name: "terms".into(),
            entry_count: 1,
            byte_size: bytes.len() as u64,
        },
        has_header_row: true,
    };
    store.put_dictionary(d, bytes, None).unwrap();
    let binding = VocabularyBinding { stopwords: None, glossary: Some(reference.clone()) };
    let matched = |resolved: ResolvedVocabulary| {
        let analyzer = Analyzer::builder()
            .given(Key::<View>::DEFAULT)
            .given(Key::<Sentences>::DEFAULT)
            .given(Key::<Tokens>::DEFAULT)
            .given(Key::<Terms>::DEFAULT)
            .add(resolved.glossary.unwrap().annotator())
            .build()
            .unwrap();
        let mut docs = [tokenized_doc(&["term", "Zebulon"])];
        assert_eq!(analyzer.run(&mut docs)[0], Ok(()));
        let terms = docs[0].get::<GlossaryTerms>().unwrap();
        terms.entry.iter().map(|&ix| terms.glossary.get(ix).id.to_owned()).collect::<Vec<_>>()
    };

    let uninterrupted = VocabularyResolver::new(Some(Arc::clone(&store)));
    let expected = matched(uninterrupted.resolve_binding(&binding).unwrap());
    assert_eq!(expected, ["z"]);

    let resolver = VocabularyResolver::new(Some(Arc::clone(&store)));
    resolver.after_glossary_read.set(move || delete(&store, &reference.artifact_id));
    assert_eq!(matched(resolver.resolve_binding(&binding).unwrap()), expected);
    assert!(resolver.glossaries.lock().unwrap().is_empty());
}
