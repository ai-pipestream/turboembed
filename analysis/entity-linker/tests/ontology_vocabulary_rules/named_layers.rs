//! A layer under the default name can point at another instance of the layer
//! it indexes: the words of a second tokenization, links between the
//! abbreviations of another detector, chains over another entity layer. It
//! names that instance in its key, or its step read that instance and the
//! document recorded it. Its indices are not indices into the default layers,
//! so the evidence takes nothing from it, and reading the document never
//! panics.

use turbo_analysis::export::{DocumentGraph, export, import};
use turbo_analysis::{Document, Edge, Edges, Groups, Ix, IxRange, Key, Provenance, Span, Spans, TagSet, ViewId};
use turbo_analysis_layers::{
    AbbreviationForm, Abbreviations, Dependencies, Entities, Lemmas, PosTags, Sentences, Strs, Terms, Tokens,
    WordDependencies, WordLemmas, WordPosTags, Words,
};
use turbo_coref::{MentionKind, Mentions};
use turbo_entity_linker::vocabulary_capture::{
    TermEvidenceKey, VariantCueKind, VocabularyEvidenceSnapshot, VocabularyEvidenceStore,
};
use turbo_entity_linker::{LinkedEntities, NilReason, codecs};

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

/// A layer with one row for each token or word, which carries no key of its own.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Aligned {
    Tags,
    Lemmas,
    Terms,
    Dependencies,
}

fn strs(values: [&str; 3]) -> Strs {
    let mut out = Strs::default();
    for value in values {
        out.push(value);
    }
    out
}

/// `Busbar converts voltage.` cut as `Bus|bar|converts` by default and as
/// `Busbar|converts|voltage` under `other`, with `tags` over the default cut
/// and the layer `made` over the one its step read.
fn two_cuts(words: bool, tags: Option<[&str; 3]>, made: Option<(Aligned, Target)>) -> Document {
    let mut doc = Document::new("Busbar converts voltage.");
    doc.add(&Key::DEFAULT, tokens(&[(0, 3), (3, 6), (7, 15)]), Provenance::by("test:tokens")).unwrap();
    let other = tokens(&[(0, 6), (7, 15), (16, 23)]);
    doc.add(&Key::<Tokens>::named("other"), other, Provenance::by("test:other")).unwrap();
    if words {
        for (key, on) in [
            (Key::<Words>::DEFAULT, Key::<Tokens>::DEFAULT),
            (Key::<Words>::named("other"), Key::<Tokens>::named("other")),
        ] {
            let step = Provenance { reads: vec![on.id()], ..Provenance::by("test:words") };
            let mut layer = Words::on(on);
            for i in 0..3 {
                layer.push_token(Ix::new(i));
            }
            doc.add(&key, layer, step).unwrap();
        }
    }
    let step =
        |target| if words { reading::<Words>("test:step", target) } else { reading::<Tokens>("test:step", target) };
    let upos = TagSet::new("upos", &["NOUN", "VERB"]);
    let add_tags = |doc: &mut Document, tags: [&str; 3], target| {
        let (tagset, tags) = (upos.clone(), tags.map(|tag| upos.tag(tag).unwrap()).to_vec());
        if words {
            doc.add(&Key::DEFAULT, WordPosTags { tagset, tags, prob: None }, step(target)).unwrap();
        } else {
            doc.add(&Key::DEFAULT, PosTags { tagset, tags, prob: None }, step(target)).unwrap();
        }
    };
    if let Some(tags) = tags {
        add_tags(&mut doc, tags, Target::Default);
    }
    let Some((layer, target)) = made else { return doc };
    let lemma = strs(["busbar", "convert", "voltage"]);
    let ud = TagSet::new("ud", &["nsubj", "root", "obj"]);
    let relation = ["nsubj", "root", "obj"].map(|tag| ud.tag(tag).unwrap()).to_vec();
    match (layer, words) {
        (Aligned::Tags, _) => add_tags(&mut doc, ["NOUN", "VERB", "NOUN"], target),
        (Aligned::Lemmas, false) => doc.add(&Key::DEFAULT, Lemmas { lemma }, step(target)).unwrap(),
        (Aligned::Lemmas, true) => doc.add(&Key::DEFAULT, WordLemmas { lemma }, step(target)).unwrap(),
        (Aligned::Terms, _) => {
            let surface = strs(["Busbar", "converts", "voltage"]);
            let terms = Terms { folded: surface.clone(), surface, stem: None, lemma: Some(lemma) };
            doc.add(&Key::DEFAULT, terms, step(target)).unwrap();
        }
        (Aligned::Dependencies, false) => {
            let head = vec![Some(Ix::new(1)), None, Some(Ix::new(1))];
            doc.add(&Key::DEFAULT, Dependencies::<Tokens> { head, relation, relations: ud }, step(target)).unwrap();
        }
        (Aligned::Dependencies, true) => {
            let head = vec![Some(Ix::new(1)), None, Some(Ix::new(1))];
            doc.add(&Key::DEFAULT, WordDependencies { head, relation, relations: ud }, step(target)).unwrap();
        }
    }
    doc
}

#[test]
fn rows_for_the_tokens_of_another_tokenization_are_not_read_with_the_default_tokens() {
    // The tags alone, as a step that read `other` wrote them.
    let untagged = recorded(&two_cuts(false, None, None));
    assert!(untagged.entries.contains_key(&TermEvidenceKey::new("busbar", "en")), "{:?}", untagged.entries.keys());
    assert_eq!(recorded(&two_cuts(false, None, Some((Aligned::Tags, Target::Read)))), untagged);
    let tagged = recorded(&two_cuts(false, None, Some((Aligned::Tags, Target::Default))));
    assert_ne!(tagged, untagged, "tags over the default tokens are read");

    // Each other layer beside tags that are over the default tokens.
    let tags = Some(["NOUN", "NOUN", "VERB"]);
    for layer in [Aligned::Lemmas, Aligned::Terms, Aligned::Dependencies] {
        let without = recorded(&two_cuts(false, tags, None));
        assert_eq!(recorded(&two_cuts(false, tags, Some((layer, Target::Read)))), without, "{layer:?}");
        assert_ne!(recorded(&two_cuts(false, tags, Some((layer, Target::Default)))), without, "{layer:?} is read");
    }
}

#[test]
fn rows_for_the_words_of_another_tokenization_are_not_read_with_the_default_words() {
    let untagged = recorded(&two_cuts(true, None, None));
    assert_eq!(recorded(&two_cuts(true, None, Some((Aligned::Tags, Target::Read)))), untagged);
    let tagged = recorded(&two_cuts(true, None, Some((Aligned::Tags, Target::Default))));
    assert_ne!(tagged, untagged, "tags over the default words are read");

    let tags = Some(["NOUN", "NOUN", "VERB"]);
    for layer in [Aligned::Lemmas, Aligned::Dependencies] {
        let without = recorded(&two_cuts(true, tags, None));
        assert_eq!(recorded(&two_cuts(true, tags, Some((layer, Target::Read)))), without, "{layer:?}");
        assert_ne!(recorded(&two_cuts(true, tags, Some((layer, Target::Default)))), without, "{layer:?} is read");
    }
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
fn links_of_the_entities_of_another_layer_link_no_default_entities() {
    let build = |target: Target| {
        let mut doc = entity_document();
        if target != Target::Absent {
            let links = LinkedEntities {
                kb_id: vec![None, Some("https://example.org/kb#Protect".into())],
                provider_id: vec!["kb".into(); 2],
                canonical_name: vec![String::new(), "Protect".into()],
                matched_alias: vec![String::new(), "protects".into()],
                score: vec![0.0, 0.9],
                nil_reason: vec![Some(NilReason::BelowThreshold), None],
                nil_cluster: vec![Some(0), None],
                candidates: vec![Vec::new(); 2],
            };
            doc.add(&Key::DEFAULT, links, reading::<Entities>("test:links", target)).unwrap();
        }
        doc
    };

    // One row an entity, so the layer carries no key and only its step says which.
    assert_eq!(recorded(&build(Target::Read)), recorded(&build(Target::Absent)));
    let read = recorded(&build(Target::Default));
    let linked = read.entries.get(&TermEvidenceKey::new("feeder busbar", "en")).expect("the entity is recorded");
    assert_eq!(linked.existing_links.len(), 1, "{linked:?}");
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
