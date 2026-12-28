//! One document's evidence is recorded in time close to linear in its length,
//! because the trainer holds its store lock for as long as that takes.

use std::sync::Arc;
use std::time::{Duration, Instant};

use turbo_analysis::{Document, Ix, IxRange, Key, Provenance, Span, Spans, Tag, TagSet, ViewId};
use turbo_analysis_layers::{
    CustomKinds, Dependencies, PhraseChunks, Pii, PiiDetectors, PiiEvidence, PiiKind, PiiMention, PosTags, Sentences,
    Tokens,
};
use turbo_entity_linker::vocabulary_capture::{
    BroaderCueKind, CandidateObservation, DocumentPiiGuard, MAX_CONTEXT_SENTENCE_BYTES, RawSyntaxColumns, SyntaxTable,
    TermEvidenceKey, VocabularyEvidenceStore,
};
use turbo_glossary::{Glossary, GlossaryTerms};
use turbo_keywords::{Keywords, TEXTRANK, YAKE};

/// Far above what a linear pass needs in a debug build, far below what a scan
/// of the document for each of its tokens, terms or mentions needs.
const DEADLINE: Duration = Duration::from_secs(60);

/// Token columns of a document under construction.
struct Columns {
    text: String,
    tokens: Vec<Span>,
    tags: Vec<Tag>,
    heads: Vec<Option<Ix<Tokens>>>,
    relations: Vec<Tag>,
    upos: Arc<TagSet>,
    ud: Arc<TagSet>,
}

impl Columns {
    fn new() -> Self {
        Self {
            text: String::new(),
            tokens: Vec::new(),
            tags: Vec::new(),
            heads: Vec::new(),
            relations: Vec::new(),
            upos: TagSet::new("upos", &["NOUN", "AUX", "DET", "VERB", "ADV"]),
            ud: TagSet::new("ud", &["nsubj", "cop", "det", "compound", "root", "obj", "advmod"]),
        }
    }

    /// Appends one sentence of `(word, tag, head in the sentence, relation)` rows and returns its span.
    fn sentence(&mut self, words: &[(&str, &str, Option<usize>, &str)]) -> Span {
        let (start, first) = (self.text.len() as u32, self.tokens.len());
        for (word, tag, head, relation) in words {
            let at = self.text.len() as u32;
            self.text.push_str(word);
            self.tokens.push(Span::new(at, self.text.len() as u32));
            self.text.push(' ');
            self.tags.push(self.upos.tag(tag).unwrap());
            self.heads.push(head.map(|h| Ix::new((first + h) as u32)));
            self.relations.push(self.ud.tag(relation).unwrap());
        }
        self.text.pop();
        self.text.push('.');
        let sentence = Span::new(start, self.text.len() as u32);
        self.text.push(' ');
        sentence
    }

    /// The document of these columns: its sentences, tokens, tags and parse.
    fn document(self, sentences: Spans<Sentences>) -> Document {
        let mut doc = Document::new(self.text);
        let mut spans = Spans::<Tokens>::new(ViewId::SOURCE);
        for &token in &self.tokens {
            spans.push(token);
        }
        doc.add(&Key::DEFAULT, Sentences { spans: sentences }, Provenance::by("test:sentences")).unwrap();
        doc.add(&Key::DEFAULT, Tokens { spans, sentence: None }, Provenance::by("test:tokens")).unwrap();
        let on_tokens = |annotator: &'static str| {
            let tokens = Key::<Tokens>::DEFAULT.id();
            Provenance { reads: vec![tokens], on: vec![tokens], ..Provenance::by(annotator) }
        };
        doc.add(&Key::DEFAULT, PosTags { tagset: self.upos, tags: self.tags, prob: None }, on_tokens("test:pos"))
            .unwrap();
        let dependencies = Dependencies::<Tokens> { head: self.heads, relation: self.relations, relations: self.ud };
        doc.add(&Key::DEFAULT, dependencies, on_tokens("test:dependencies")).unwrap();
        doc
    }
}

/// `pairs` times `Busbar7 is a copper conductor. Ask ops7@example.com today.`, with every layer the
/// evidence is read from: 8 tokens, 2 keywords, 2 noun chunks, a glossary hit and an email address each.
fn parsed_document(pairs: usize) -> Document {
    let mut columns = Columns::new();
    let mut sentences = Spans::<Sentences>::new(ViewId::SOURCE);
    let mut keywords = Keywords::new(ViewId::SOURCE);
    let algorithms = keywords.algorithms.clone();
    let np = TagSet::new("chunks", &["NP"]);
    let mut chunks =
        PhraseChunks { spans: Spans::new(ViewId::SOURCE), tokens: Vec::new(), kind: Vec::new(), kinds: np };
    let mut glossary = Glossary::new();
    let conductor = glossary.push("https://vocab.example.org/copper-conductor", "copper conductor").unwrap();
    let mut glossed = GlossaryTerms::new(ViewId::SOURCE, Arc::new(glossary));
    let mut detectors = PiiDetectors::new();
    let detector = detectors.add("test:pii", "1").unwrap();
    let mut pii = Pii::with_tables(ViewId::SOURCE, CustomKinds::new(), detectors);

    for i in 0..pairs {
        let (busbar, email) = (format!("Busbar{i}"), format!("ops{i}@example.com"));
        let first = columns.tokens.len();
        sentences.push(columns.sentence(&[
            (&busbar, "NOUN", Some(4), "nsubj"),
            ("is", "AUX", Some(4), "cop"),
            ("a", "DET", Some(4), "det"),
            ("copper", "NOUN", Some(4), "compound"),
            ("conductor", "NOUN", None, "root"),
        ]));
        sentences.push(columns.sentence(&[
            ("Ask", "VERB", None, "root"),
            (&email, "NOUN", Some(0), "obj"),
            ("today", "ADV", Some(0), "advmod"),
        ]));
        let term = columns.tokens[first];
        let phrase = Span::new(columns.tokens[first + 3].start, columns.tokens[first + 4].end);
        let range = |lo: usize, hi: usize| IxRange::new((first + lo) as u32, (first + hi) as u32);
        keywords.push(term, &busbar, 0.8, algorithms.tag(YAKE).unwrap(), 1);
        keywords.push(phrase, "copper conductor", 0.6, algorithms.tag(TEXTRANK).unwrap(), 2);
        for (span, tokens) in [(term, range(0, 1)), (phrase, range(3, 5))] {
            chunks.spans.push(span);
            chunks.tokens.push(tokens);
            chunks.kind.push(chunks.kinds.tag("NP").unwrap());
        }
        glossed.push(phrase, range(3, 5), conductor);
        pii.push(PiiMention {
            span: columns.tokens[first + 6],
            kind: PiiKind::Email,
            detector,
            evidence: &[PiiEvidence::Shape],
            score: None,
            normalized: &email,
        });
    }

    let mut doc = columns.document(sentences);
    doc.add(&Key::DEFAULT, chunks, Provenance::by("test:chunks")).unwrap();
    doc.add(&Key::DEFAULT, keywords, Provenance::by("test:keywords")).unwrap();
    doc.add(&Key::DEFAULT, glossed, Provenance::by("test:glossary")).unwrap();
    doc.add(&Key::DEFAULT, pii, Provenance::by("test:pii")).unwrap();
    doc
}

#[test]
fn a_long_parsed_document_is_recorded_without_rescanning_it_per_token() {
    let pairs = 10_000;
    let doc = parsed_document(pairs);
    let mut store = VocabularyEvidenceStore::with_default_pii_filter();

    let started = Instant::now();
    store.ingest_document("long", &doc).unwrap();
    let took = started.elapsed();

    let first = store.get(&TermEvidenceKey::new("busbar0", "en")).expect("the first subject is recorded");
    let last = store.get(&TermEvidenceKey::new(format!("busbar{}", pairs - 1), "en")).expect("so is the last");
    for (entry, i) in [(first, 0), (last, pairs - 1)] {
        assert_eq!((entry.yake_score, entry.glossary_miss_count), (Some(0.8), 2), "{i}");
        assert!(
            entry
                .broader_cues
                .iter()
                .any(|c| { c.cue_kind == BroaderCueKind::CopulaPredicate && c.target_folded == "copper conductor" })
        );
        assert_eq!(
            entry.best_context.as_ref().map(|c| c.sentence.as_str()),
            Some(format!("Busbar{i} is a copper conductor.").as_str())
        );
    }
    let predicate = store.get(&TermEvidenceKey::new("copper conductor", "en")).expect("the predicate is a term");
    assert_eq!(
        (predicate.term_count, predicate.glossary_miss_count),
        (3 * pairs as u64, 0),
        "keyword, chunk and glossary hit"
    );
    assert!(!store.snapshot().entries.iter().any(|(key, _)| key.folded_surface.contains("example.com")));
    assert!(took < DEADLINE, "8 x {pairs} tokens took {took:?}");
}

#[test]
fn a_long_parsed_document_with_no_chunk_layer_has_its_chunks_read_off_the_parse_once() {
    // `Busbar7 converts voltage.` with tags and a parse, and no `PhraseChunks`
    // layer: the noun chunks are derived from the parse.
    let sentences = 120_000;
    let mut columns = Columns::new();
    let mut spans = Spans::<Sentences>::new(ViewId::SOURCE);
    for i in 0..sentences {
        let busbar = format!("Busbar{i}");
        let rows = [
            (busbar.as_str(), "NOUN", Some(1), "nsubj"),
            ("converts", "VERB", None, "root"),
            ("voltage", "NOUN", Some(1), "obj"),
        ];
        spans.push(columns.sentence(&rows));
    }
    let doc = columns.document(spans);
    let mut store = VocabularyEvidenceStore::with_default_pii_filter();

    let started = Instant::now();
    store.ingest_document("long", &doc).unwrap();
    let took = started.elapsed();

    for subject in ["busbar0".to_owned(), format!("busbar{}", sentences - 1)] {
        let entry = store.get(&TermEvidenceKey::new(subject.as_str(), "en")).expect("each subject is a noun chunk");
        assert_eq!(entry.term_count, 1, "{subject}");
    }
    let object = store.get(&TermEvidenceKey::new("voltage", "en")).expect("the object is a noun chunk");
    assert_eq!(object.term_count, sentences as u64);
    assert!(took < DEADLINE, "3 x {sentences} tokens took {took:?}");
}

/// Wire syntax columns for `words`, all nouns, with the given heads and relations.
fn noun_columns<'a>(words: &[(Span, &'a str)], heads: Vec<Option<usize>>, rels: Vec<&'a str>) -> SyntaxTable<'a> {
    SyntaxTable::from_raw_columns(RawSyntaxColumns {
        spans: words.iter().map(|&(span, _)| span).collect(),
        forms: words.iter().map(|&(_, form)| form).collect(),
        pos: vec!["NOUN"; words.len()],
        lemmas: vec![Default::default(); words.len()],
        heads,
        rels,
        has_pos: true,
        has_lemmas: false,
        has_deps: true,
        synthesize_word_lemmas: false,
    })
}

fn words(text: &str) -> Vec<(Span, &str)> {
    text.split_whitespace()
        .map(|word| {
            let at = (word.as_ptr() as usize - text.as_ptr() as usize) as u32;
            (Span::new(at, at + word.len() as u32), word)
        })
        .collect()
}

#[test]
fn a_head_with_very_many_dependents_is_read_once() {
    let n = 200_000;
    let text = "inverter ".to_owned() + &"converter ".repeat(n - 1);
    let words = words(&text);
    let heads = (0..n).map(|i| (i > 0).then_some(0)).collect();
    let syntax = noun_columns(&words, heads, (0..n).map(|i| if i == 0 { "root" } else { "appos" }).collect());
    let mut store = VocabularyEvidenceStore::with_default_pii_filter();
    let mut writer = store.begin_document_writer("star", &text, None, vec![words[0].0], DocumentPiiGuard::default());

    let started = Instant::now();
    syntax.emit_copulas_and_appositions(&mut writer, &text);
    let took = started.elapsed();

    let inverter = store.get(&TermEvidenceKey::new("inverter", "en")).expect("the head is recorded");
    let [cue] = &inverter.variant_cues[..] else { panic!("{:?}", inverter.variant_cues) };
    assert_eq!((cue.variant_folded.as_str(), cue.count), ("converter", n as u64 - 1));
    assert!(took < DEADLINE, "{n} appositions took {took:?}");
}

#[test]
fn wire_tokens_out_of_text_order_carry_no_syntax() {
    let text = "inverter box is a converter";
    let mut words = words(text);
    let heads = vec![Some(4), Some(0), Some(4), Some(4), None];
    let rels = vec!["nsubj", "compound", "cop", "det", "root"];
    let predicate = Span::new(18, 27);
    let read = |syntax: &SyntaxTable<'_>| {
        let mut store = VocabularyEvidenceStore::with_default_pii_filter();
        let guard = DocumentPiiGuard::default();
        syntax.emit_copulas_and_appositions(&mut store.begin_document_writer("d", text, None, vec![], guard), text);
        (syntax.range_for_span(predicate), store.len())
    };

    assert_eq!(read(&noun_columns(&words, heads.clone(), rels.clone())), (Some((4, 5)), 1));
    words.swap(0, 1);
    assert_eq!(read(&noun_columns(&words, heads, rels)), (None, 0), "a phrase cannot end before it starts");
}

#[test]
fn a_context_sentence_is_scored_on_the_part_that_is_kept() {
    let mut store = VocabularyEvidenceStore::with_default_pii_filter();
    let long = format!("Relay {}and the last one is a relay", "word ".repeat(80));
    let plain = "One relay opens the feeder within two short cycles";
    assert!(long.find("is a relay").unwrap() > MAX_CONTEXT_SENTENCE_BYTES);
    for (id, text, at) in [("long", long.as_str(), 0), ("plain", plain, 4)] {
        let whole = vec![Span::new(0, text.len() as u32)];
        let mut writer = store.begin_document_writer(id, text, None, whole, DocumentPiiGuard::default());
        writer.record_candidate(&CandidateObservation {
            span: Span::new(at, at + 5),
            surface: "relay",
            entity_kind: None,
            is_noun_chunk: true,
            yake_score: None,
            textrank_score: None,
            is_glossary_miss: false,
            lemma_pos: None,
            compound_heads: &[],
        });
    }
    let relay = store.get(&TermEvidenceKey::new("relay", "en")).expect("recorded");
    assert_eq!(relay.best_context.as_ref().map(|c| c.sentence.as_str()), Some(plain));
}
