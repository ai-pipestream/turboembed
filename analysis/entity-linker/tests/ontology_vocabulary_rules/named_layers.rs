//! A layer under the default name can point at another instance of the layer
//! it indexes: the words of a second tokenization, links between the
//! abbreviations of another detector, chains over another entity layer. It
//! names that instance in its key, or its step read that instance and the
//! document recorded it. Its indices are not indices into the default layers,
//! so the evidence takes nothing from it, and reading the document never
//! panics.

use turbo_analysis::export::{DocumentGraph, export, import};
use turbo_analysis::{Document, Edge, Edges, Groups, Ix, IxRange, Key, Provenance, Span, Spans, TagSet, ViewId};
use turbo_analysis_layers::{AbbreviationForm, Abbreviations, Entities, Sentences, Tokens, WordPosTags, Words};
use turbo_coref::{MentionKind, Mentions};
use turbo_entity_linker::codecs;
use turbo_entity_linker::vocabulary_capture::{
    TermEvidenceKey, VariantCueKind, VocabularyEvidenceSnapshot, VocabularyEvidenceStore,
};

/// Which instance a layer under the default name points at.
#[derive(Clone, Copy, PartialEq)]
enum Target {
    /// The layer is left out.
    Absent,
    /// The default instance, as every producer in the workspace writes it.
    Default,
    /// The instance named `other`, by the key the layer carries.
    Named,
    /// The instance named `other`, because the step read it: the layer's
    /// own key is the default one.
    Read,
}

/// The two ways to point at the other instance.
const ELSEWHERE: [Target; 2] = [Target::Named, Target::Read];

fn key<L: turbo_analysis::Layer>(target: Target) -> Key<L> {
    if target == Target::Named { Key::named("other") } else { Key::DEFAULT }
}

/// The provenance of a step that read the instance its layer indexes.
fn reading<L: turbo_analysis::Layer>(annotator: &'static str, target: Target) -> Provenance {
    let read: Key<L> = if target == Target::Default { Key::DEFAULT } else { Key::named("other") };
    Provenance { reads: vec![read.id()], ..Provenance::by(annotator) }
}

fn tokens(spans: &[(u32, u32)]) -> Tokens {
    let mut out = Spans::<Tokens>::new(ViewId::SOURCE);
    for &(start, end) in spans {
        out.push(Span::new(start, end));
    }
    Tokens { spans: out, sentence: None }
}

/// What a store records from `doc`, which is also what it records from the
/// document a receiver decodes from `doc`'s bytes.
fn recorded(doc: &Document) -> VocabularyEvidenceSnapshot {
    let record = |doc: &Document| {
        let mut store = VocabularyEvidenceStore::with_default_pii_filter();
        store.ingest_document("doc", doc).unwrap();
        store.snapshot()
    };
    let mut codecs = codecs();
    codecs
        .register::<Edges<Abbreviations, Abbreviations>>()
        .register::<Edges<Entities, Entities>>()
        .register::<Groups<Entities>>()
        .register::<Groups<Mentions>>();
    let bytes = export(doc, &codecs).unwrap().to_bytes().unwrap();
    let received = import(&DocumentGraph::from_bytes(&bytes).unwrap(), &codecs).unwrap();
    let snapshot = record(doc);
    assert_eq!(record(&received), snapshot, "the decoded document is read as the one in memory");
    snapshot
}

fn variant(snapshot: &VocabularyEvidenceSnapshot, term: &str, variant: &str, kind: VariantCueKind) -> bool {
    snapshot
        .entries
        .get(&TermEvidenceKey::new(term, "en"))
        .is_some_and(|entry| entry.variant_cues.iter().any(|c| c.variant_folded == variant && c.cue_kind == kind))
}

#[test]
fn words_of_a_second_tokenization_are_not_read_with_the_default_tokens() {
    let text = "Busbar converts voltage.";
    let three = [(0, 6), (7, 15), (16, 23)];
    let build = |target: Target, default: &[(u32, u32)]| {
        let mut doc = Document::new(text);
        doc.add(&Key::DEFAULT, tokens(default), Provenance::by("test:tokens")).unwrap();
        doc.add(&Key::<Tokens>::named("other"), tokens(&three), Provenance::by("test:other")).unwrap();
        if target != Target::Absent {
            let mut words = Words::on(key(target));
            for i in 0..3 {
                words.push_token(Ix::new(i));
            }
            doc.add(&Key::DEFAULT, words, reading::<Tokens>("test:words", target)).unwrap();
            let upos = TagSet::new("upos", &["NOUN", "VERB"]);
            let tags = ["NOUN", "VERB", "NOUN"].map(|tag| upos.tag(tag).unwrap()).to_vec();
            let tagged = WordPosTags { tagset: upos, tags, prob: None };
            doc.add(&Key::DEFAULT, tagged, Provenance::by("test:word-tags")).unwrap();
        }
        doc
    };

    // A default tokenization with one token where the other has three, and
    // one with three tokens that are cut elsewhere (`Bus`, `bar`, `converts`).
    for default in [&three[..1], &[(0, 3), (3, 6), (7, 15)]] {
        for target in ELSEWHERE {
            assert_eq!(recorded(&build(target, default)), recorded(&build(Target::Absent, default)));
        }
    }
    let read = recorded(&build(Target::Default, &three));
    assert!(read.entries.contains_key(&TermEvidenceKey::new("voltage", "en")), "{:?}", read.entries.keys());
}

#[test]
fn links_between_the_abbreviations_of_another_instance_are_not_read() {
    let text = "VFD (variable frequency drive) units trip.";
    let (short, long) = (Span::new(0, 3), Span::new(5, 29));
    let pair = || {
        let mut layer = Abbreviations::new(ViewId::SOURCE);
        layer.push(short, AbbreviationForm::Short);
        layer.push(long, AbbreviationForm::Long);
        layer
    };
    let build = |target: Target| {
        let mut doc = Document::new(text);
        let mut default = pair();
        if target != Target::Default {
            // One item here: the long form the link names is past its end.
            default = Abbreviations::new(ViewId::SOURCE);
            default.push(short, AbbreviationForm::Short);
        }
        doc.add(&Key::DEFAULT, default, Provenance::by("test:abbreviations")).unwrap();
        doc.add(&Key::<Abbreviations>::named("other"), pair(), Provenance::by("test:other")).unwrap();
        if target != Target::Absent {
            let kinds = TagSet::new("abbreviation-links", &["definition"]);
            let row = Edge::new(Ix::new(0), Ix::new(1), kinds.tag("definition").unwrap(), 1.0);
            let links = Edges::between(key::<Abbreviations>(target), key::<Abbreviations>(target), kinds, [row]);
            doc.add(&Key::DEFAULT, links, reading::<Abbreviations>("test:links", target)).unwrap();
        }
        doc
    };

    for target in ELSEWHERE {
        assert_eq!(recorded(&build(target)), recorded(&build(Target::Absent)));
    }
    let read = recorded(&build(Target::Default));
    assert!(variant(&read, "variable frequency drive", "vfd", VariantCueKind::Abbreviation), "{:?}", read.entries);
}

/// `String inverter protects feeder busbar.` with two entities under the
/// default name and two others under `other`.
fn entity_document() -> Document {
    let text = "String inverter protects feeder busbar.";
    let mut doc = Document::new(text);
    doc.add(&Key::DEFAULT, tokens(&[(0, 6), (7, 15), (16, 24), (25, 31), (32, 38)]), Provenance::by("test:tokens"))
        .unwrap();
    let mut sentences = Spans::<Sentences>::new(ViewId::SOURCE);
    sentences.push(Span::new(0, text.len() as u32));
    doc.add(&Key::DEFAULT, Sentences { spans: sentences }, Provenance::by("test:sentences")).unwrap();
    let kinds = TagSet::new("ner", &["CONCEPT"]);
    let entities = |rows: &[(u32, u32, u32, u32)]| {
        let mut spans = Spans::<Entities>::new(ViewId::SOURCE);
        let mut tokens = Vec::new();
        for &(start, end, first, last) in rows {
            spans.push(Span::new(start, end));
            tokens.push(IxRange::new(first, last));
        }
        let kind = vec![kinds.tag("CONCEPT").unwrap(); rows.len()];
        Entities { spans, tokens, kind, kinds: kinds.clone(), score: vec![0.9; rows.len()] }
    };
    // `String inverter` and `feeder busbar`; under `other`, `inverter` and `protects`.
    doc.add(&Key::DEFAULT, entities(&[(0, 15, 0, 2), (25, 38, 3, 5)]), Provenance::by("test:entities")).unwrap();
    let other = entities(&[(7, 15, 1, 2), (16, 24, 2, 3)]);
    doc.add(&Key::<Entities>::named("other"), other, Provenance::by("test:other")).unwrap();
    doc
}

#[test]
fn chains_over_another_entity_layer_join_no_default_entities() {
    let build = |target: Target| {
        let mut doc = entity_document();
        if target != Target::Absent {
            let chain = Groups::of(key::<Entities>(target), [[Ix::new(0), Ix::new(1)]]);
            doc.add(&Key::DEFAULT, chain, reading::<Entities>("test:chains", target)).unwrap();
        }
        doc
    };

    for target in ELSEWHERE {
        assert_eq!(recorded(&build(target)), recorded(&build(Target::Absent)));
    }
    let read = recorded(&build(Target::Default));
    assert!(variant(&read, "string inverter", "feeder busbar", VariantCueKind::CorefChain), "{:?}", read.entries);
}

#[test]
fn relations_between_another_entity_layer_relate_no_default_entities() {
    let build = |target: Target| {
        let mut doc = entity_document();
        if target != Target::Absent {
            let kinds = TagSet::new("relations", &["protects"]);
            let row = Edge::new(Ix::new(0), Ix::new(1), kinds.tag("protects").unwrap(), 0.9);
            let edges = Edges::between(key::<Entities>(target), key::<Entities>(target), kinds, [row]);
            doc.add(&Key::DEFAULT, edges, reading::<Entities>("test:relations", target)).unwrap();
        }
        doc
    };

    for target in ELSEWHERE {
        assert_eq!(recorded(&build(target)), recorded(&build(Target::Absent)));
    }
    let read = recorded(&build(Target::Default));
    let subject = read.entries.get(&TermEvidenceKey::new("string inverter", "en")).expect("the subject is recorded");
    assert!(!subject.relations.is_empty(), "{subject:?}");

    // The subject in the other instance and the object in the default one.
    let mut mixed = entity_document();
    let (other, default) = (Key::<Entities>::named("other"), Key::<Entities>::DEFAULT);
    let kinds = TagSet::new("relations", &["protects"]);
    let row = Edge::new(Ix::new(0), Ix::new(1), kinds.tag("protects").unwrap(), 0.9);
    let step = Provenance { on: vec![default.id()], reads: vec![other.id()], ..Provenance::by("test:relations") };
    mixed.add(&Key::DEFAULT, Edges::between(other, default, kinds, [row]), step).unwrap();
    assert_eq!(recorded(&mixed), recorded(&build(Target::Absent)));
}

#[test]
fn chains_over_another_mention_layer_join_no_default_mentions() {
    let mentions = |rows: &[(u32, u32, u32, u32)]| {
        let mut layer = Mentions::new(ViewId::SOURCE);
        for &(start, end, first, last) in rows {
            let tokens = IxRange::new(first, last);
            layer.push(Span::new(start, end), Ix::new(0), tokens, Ix::new(last - 1), MentionKind::Nominal);
        }
        layer
    };
    let build = |target: Target| {
        let mut doc = entity_document();
        doc.add(&Key::DEFAULT, mentions(&[(0, 15, 0, 2), (25, 38, 3, 5)]), Provenance::by("test:mentions")).unwrap();
        let other = mentions(&[(7, 15, 1, 2), (16, 24, 2, 3)]);
        doc.add(&Key::<Mentions>::named("other"), other, Provenance::by("test:other")).unwrap();
        if target != Target::Absent {
            let chain = Groups::of(key::<Mentions>(target), [[Ix::new(0), Ix::new(1)]]);
            doc.add(&Key::DEFAULT, chain, reading::<Mentions>("test:chains", target)).unwrap();
        }
        doc
    };

    for target in ELSEWHERE {
        assert_eq!(recorded(&build(target)), recorded(&build(Target::Absent)));
    }
    let read = recorded(&build(Target::Default));
    assert!(variant(&read, "string inverter", "feeder busbar", VariantCueKind::CorefChain), "{:?}", read.entries);
}
