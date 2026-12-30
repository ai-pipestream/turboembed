//! Consensus over three recognizers' entities, run as a pipeline step:
//! a dictionary (no model) and two statistical finders, each in its own
//! instance of `turbo:entities`.

use std::num::NonZeroU32;

use turbo_analysis::annotate::Step;
use turbo_analysis::{
    Analyzer, Document, Evidence, FilterRule, IxRange, Key, ModelRef, Provenance, Span, Spans, Tag, TagSet, ViewId,
};
use turbo_analysis_layers::{Entities, Tokens};
use turbo_namefind::{ConsensusEntityMerger, EntityMergePolicy, Vote, consensus};

const TEXT: &str = "Ada Lovelace met Charles Babbage in London.";
const TOKENS: [(u32, u32); 8] = [(0, 3), (4, 12), (13, 16), (17, 24), (25, 32), (33, 35), (36, 42), (42, 43)];

fn model(id: &str) -> ModelRef {
    ModelRef { id: id.into(), revision: "r1".into(), sha256: "0".repeat(64) }
}

/// Entities over token ranges, labelled from `person`, `location`, `organization`.
fn entities(items: &[(usize, usize, u16, f64)]) -> Entities {
    let kinds = TagSet::new("ner", &["person", "location", "organization"]);
    let mut spans = Spans::new(ViewId::SOURCE);
    for &(a, b, _, _) in items {
        spans.push(Span::new(TOKENS[a].0, TOKENS[b - 1].1));
    }
    Entities {
        spans,
        tokens: items.iter().map(|&(a, b, _, _)| IxRange::new(a as u32, b as u32)).collect(),
        kind: items.iter().map(|&(_, _, k, _)| Tag(k)).collect(),
        kinds,
        score: items.iter().map(|&(_, _, _, s)| s).collect(),
    }
}

const PERSON: u16 = 0;
const LOCATION: u16 = 1;
const ORGANIZATION: u16 = 2;

fn inputs() -> [Entities; 3] {
    [
        entities(&[(0, 2, PERSON, 0.0), (6, 7, LOCATION, 0.0)]),
        entities(&[(0, 2, PERSON, 0.9), (3, 5, PERSON, 0.8), (6, 7, ORGANIZATION, 0.6)]),
        entities(&[(1, 2, PERSON, 0.7), (3, 5, PERSON, 0.85), (6, 7, LOCATION, 0.95)]),
    ]
}

const NAMES: [&str; 3] = ["dictionary", "maxent", "crf"];

fn document() -> Document {
    let mut doc = Document::new(TEXT);
    let mut spans = Spans::new(ViewId::SOURCE);
    for (a, b) in TOKENS {
        spans.push(Span::new(a, b));
    }
    doc.add(&Key::DEFAULT, Tokens { spans, sentence: None }, Provenance::by("test")).unwrap();
    for (name, layer) in NAMES.into_iter().zip(inputs()) {
        let mut p = Provenance { reads: vec![Key::<Tokens>::DEFAULT.id()], ..Provenance::by(name) };
        if name != "dictionary" {
            p.model = Some(model(name));
        }
        doc.add(&Key::named(name), layer, p).unwrap();
    }
    doc
}

/// (first token, end token, label, score) of each merged entity.
fn rows(e: &Entities) -> Vec<(usize, usize, &str, f64)> {
    (0..e.score.len())
        .map(|i| (e.tokens[i].start.get(), e.tokens[i].end.get(), e.kinds.label(e.kind[i]), e.score[i]))
        .collect()
}

fn merged(policy: EntityMergePolicy) -> Vec<(usize, usize, String, f64)> {
    let layers = inputs();
    let refs: Vec<&Entities> = layers.iter().collect();
    rows(&consensus(&refs, policy).unwrap().entities).into_iter().map(|(a, b, l, s)| (a, b, l.to_owned(), s)).collect()
}

fn row(a: usize, b: usize, label: &str, score: f64) -> (usize, usize, String, f64) {
    (a, b, label.to_owned(), score)
}

#[test]
fn raw_union_keeps_every_distinct_range_once_with_its_votes() {
    assert_eq!(
        merged(EntityMergePolicy::RawUnion),
        [
            row(0, 2, "person", 0.9),
            row(1, 2, "person", 0.7),
            row(3, 5, "person", 0.85),
            row(6, 7, "organization", 0.6),
            row(6, 7, "location", 0.95),
        ]
    );
    let layers = inputs();
    let refs: Vec<&Entities> = layers.iter().collect();
    let c = consensus(&refs, EntityMergePolicy::RawUnion).unwrap();
    assert_eq!(c.votes_of(0), [Vote { input: 0, entity: 0 }, Vote { input: 1, entity: 0 }]);
    assert_eq!(c.winner[0], Vote { input: 1, entity: 0 });
}

#[test]
fn priority_fallback_takes_the_first_recognizer_then_fills_gaps() {
    // The dictionary's two names win their places; the maxent finder's
    // organization overlaps the dictionary's location and is dropped. The
    // score is still the highest any voter gave.
    assert_eq!(
        merged(EntityMergePolicy::PriorityFallback),
        [row(0, 2, "person", 0.9), row(3, 5, "person", 0.85), row(6, 7, "location", 0.95)]
    );
    let layers = inputs();
    let refs: Vec<&Entities> = layers.iter().collect();
    let c = consensus(&refs, EntityMergePolicy::PriorityFallback).unwrap();
    assert_eq!(c.winner, [Vote { input: 0, entity: 0 }, Vote { input: 1, entity: 1 }, Vote { input: 0, entity: 1 }]);
    // Overlapping ranges of one type vote together: the CRF's narrower
    // "Lovelace" counts for "Ada Lovelace".
    assert_eq!(c.votes_of(0).len(), 3);
}

#[test]
fn consensus_keeps_what_enough_recognizers_agree_on() {
    let at_least = |n| EntityMergePolicy::Consensus {
        min_votes: NonZeroU32::new(n).unwrap(),
        overlap_rule: FilterRule::HighestScore,
    };
    assert_eq!(merged(at_least(2)), [row(0, 2, "person", 0.9), row(3, 5, "person", 0.85), row(6, 7, "location", 0.95)]);
    assert_eq!(merged(at_least(3)), [row(0, 2, "person", 0.9)]);
    assert_eq!(merged(at_least(4)), []);
    // With one vote enough, the location and the organization over
    // "London" overlap, and the higher score stays.
    let one = merged(at_least(1));
    assert!(one.contains(&row(6, 7, "location", 0.95)) && !one.iter().any(|r| r.2 == "organization"), "{one:?}");
}

#[test]
fn the_step_writes_entities_and_evidence_that_verifies() {
    let inputs: Vec<Key<Entities>> = NAMES.into_iter().map(Key::named).collect();
    let merger = ConsensusEntityMerger::new(inputs, Key::named("merged"), EntityMergePolicy::PriorityFallback);
    let mut builder = Analyzer::builder().given(Key::<Tokens>::DEFAULT);
    for name in NAMES {
        builder = builder.given(Key::<Entities>::named(name));
    }
    let analyzer = builder.step(merger).build().unwrap();
    let mut docs = vec![document()];
    let results = analyzer.run(&mut docs);
    assert!(results.iter().all(Result::is_ok), "{results:?}");
    let doc = &docs[0];
    let entities = doc.get_key(&Key::<Entities>::named("merged")).unwrap();
    assert_eq!(rows(entities).len(), 3);
    let ev = doc.get_key(&Key::<Evidence<Entities>>::named("merged")).unwrap();
    ev.verify(doc).unwrap();
    assert_eq!(ev.records(), 3);
    // "Ada Lovelace": the dictionary's and maxent's spans, then the CRF's
    // narrower one, each pointing at its voter's entity.
    assert_eq!(ev.spans_of(0), [Span::new(0, 12), Span::new(0, 12), Span::new(4, 12)]);
    let support: Vec<(u32, u32)> = ev.support_of(0).iter().map(|s| (s.layer, s.start)).collect();
    assert_eq!(support, [(0, 0), (1, 0), (2, 0)]);
    assert_eq!(ev.layers.iter().map(|l| l.instance.as_str()).collect::<Vec<_>>(), NAMES);
    assert_eq!(ev.producer_of(0).annotator, "dictionary");
    assert_eq!(ev.producer_of(1).model, Some(model("maxent")));
    // The dictionary ran no model, so the raw score is the best of the
    // two statistical finders.
    assert_eq!(ev.raw_of(0), Some(0.9));
    assert_eq!(ev.raw_of(2), Some(0.95));
}

#[test]
fn inputs_in_different_views_are_refused() {
    let mut layers = inputs();
    layers[2].spans = Spans::new(ViewId(1));
    let refs: Vec<&Entities> = layers.iter().collect();
    assert!(consensus(&refs, EntityMergePolicy::RawUnion).err().unwrap().contains("different views"));
}

#[test]
fn an_entity_that_bridges_two_keeps_the_first_recognizers_both() {
    // The CRF's "Lovelace met Charles" overlaps both of the dictionary's
    // names: it votes for the first, and the second is still kept.
    let first = entities(&[(0, 2, PERSON, 0.9), (3, 5, PERSON, 0.8)]);
    let bridge = entities(&[(1, 4, PERSON, 0.95)]);
    let c = consensus(&[&first, &bridge], EntityMergePolicy::PriorityFallback).unwrap();
    assert_eq!(rows(&c.entities), [(0, 2, "person", 0.95), (3, 5, "person", 0.8)]);
    assert_eq!(c.votes_of(0), [Vote { input: 0, entity: 0 }, Vote { input: 1, entity: 0 }]);
    assert_eq!(c.votes_of(1), [Vote { input: 0, entity: 1 }]);
    // Best score first, the bridge wins and both names vote for it.
    let one = EntityMergePolicy::Consensus { min_votes: NonZeroU32::MIN, overlap_rule: FilterRule::HighestScore };
    let c = consensus(&[&first, &bridge], one).unwrap();
    assert_eq!(rows(&c.entities), [(1, 4, "person", 0.95)]);
    assert_eq!(c.votes_of(0).len(), 3);
}

#[test]
fn every_vote_overlaps_the_entity_it_is_for() {
    // A chain of overlapping ranges from two recognizers: no vote may
    // reach past its own entity to the far end of the chain.
    let a = entities(&[(0, 2, PERSON, 0.5), (3, 5, PERSON, 0.6), (6, 8, PERSON, 0.7)]);
    let b = entities(&[(1, 4, PERSON, 0.9), (4, 7, PERSON, 0.4)]);
    let layers = [&a, &b];
    for policy in [
        EntityMergePolicy::PriorityFallback,
        EntityMergePolicy::Consensus { min_votes: NonZeroU32::MIN, overlap_rule: FilterRule::LongestFirst },
        EntityMergePolicy::RawUnion,
    ] {
        let c = consensus(&layers, policy).unwrap();
        for i in 0..c.winner.len() {
            let w = c.entities.tokens[i];
            for v in c.votes_of(i) {
                let t = layers[v.input as usize].tokens[v.entity as usize];
                assert!(t.start < w.end && w.start < t.end, "{policy:?}: vote {v:?} {t:?} for {w:?}");
            }
        }
        // Each candidate votes once.
        assert_eq!(c.votes.len(), 5, "{policy:?}");
    }
}

#[test]
fn priority_fallback_preserves_nested_entities_from_the_first_recognizer() {
    for inner_kind in [PERSON, ORGANIZATION] {
        let first = entities(&[(0, 3, PERSON, 0.4), (1, 2, inner_kind, 0.9)]);
        let later = entities(&[(6, 7, LOCATION, 0.8)]);
        let merged = consensus(&[&first, &later], EntityMergePolicy::PriorityFallback).unwrap();
        assert_eq!(
            rows(&merged.entities),
            [
                (0, 3, "person", 0.4),
                (1, 2, if inner_kind == PERSON { "person" } else { "organization" }, 0.9),
                (6, 7, "location", 0.8)
            ]
        );
    }
}

#[test]
fn rejected_priority_candidate_does_not_consume_a_usable_fallback() {
    let first = entities(&[(0, 1, PERSON, 0.7)]);
    let later = entities(&[(0, 3, ORGANIZATION, 0.9), (2, 4, ORGANIZATION, 0.8)]);
    let merged = consensus(&[&first, &later], EntityMergePolicy::PriorityFallback).unwrap();
    assert_eq!(rows(&merged.entities), [(0, 1, "person", 0.7), (2, 4, "organization", 0.9)]);
    assert_eq!(merged.votes_of(1), [Vote { input: 1, entity: 0 }, Vote { input: 1, entity: 1 }]);
}

#[test]
fn nested_priority_entities_keep_verifiable_pipeline_evidence() {
    let mut doc = Document::new(TEXT);
    let mut spans = Spans::new(ViewId::SOURCE);
    for (a, b) in TOKENS {
        spans.push(Span::new(a, b));
    }
    doc.add(&Key::DEFAULT, Tokens { spans, sentence: None }, Provenance::by("tokens")).unwrap();
    for (name, layer) in [
        ("first", entities(&[(0, 3, PERSON, 0.4), (1, 2, PERSON, 0.9)])),
        ("later", entities(&[(6, 7, LOCATION, 0.8)])),
    ] {
        let p =
            Provenance { reads: vec![Key::<Tokens>::DEFAULT.id()], model: Some(model(name)), ..Provenance::by(name) };
        doc.add(&Key::named(name), layer, p).unwrap();
    }
    let step = ConsensusEntityMerger::new(
        vec![Key::named("first"), Key::named("later")],
        Key::named("merged"),
        EntityMergePolicy::PriorityFallback,
    );
    let analyzer = Analyzer::builder()
        .given(Key::<Tokens>::DEFAULT)
        .given(Key::<Entities>::named("first"))
        .given(Key::<Entities>::named("later"))
        .step(step)
        .build()
        .unwrap();
    let mut docs = vec![doc];
    assert!(analyzer.run(&mut docs).iter().all(Result::is_ok));
    let doc = &docs[0];
    let output_provenance = doc.provenance(Key::<Entities>::named("merged").id()).unwrap();
    let evidence_provenance = doc.provenance(Key::<Evidence<Entities>>::named("merged").id()).unwrap();
    assert_eq!(
        (output_provenance.version, output_provenance.config),
        (evidence_provenance.version, evidence_provenance.config)
    );
    assert_ne!(
        (output_provenance.version, output_provenance.config),
        ("0", 2),
        "corrected priority output still identifies the original grouping implementation"
    );
    let merged = doc.get_key(&Key::<Entities>::named("merged")).unwrap();
    assert_eq!(rows(merged), [(0, 3, "person", 0.4), (1, 2, "person", 0.9), (6, 7, "location", 0.8)]);
    let evidence = doc.get_key(&Key::<Evidence<Entities>>::named("merged")).unwrap();
    evidence.verify(doc).unwrap();
    assert_eq!(evidence.records(), 3);
    for (i, (input, entity)) in [(0, 0), (0, 1), (1, 0)].into_iter().enumerate() {
        let support = evidence.support_of(i);
        assert_eq!(support.len(), 1);
        assert_eq!((support[0].layer, support[0].start, support[0].end), (input, entity, entity + 1));
        assert_eq!(evidence.raw_of(i), Some(merged.score[i]));
    }
}

#[test]
fn revised_grouping_has_a_distinct_identity_for_every_policy() {
    let mut cases = vec![(EntityMergePolicy::RawUnion, 1), (EntityMergePolicy::PriorityFallback, 2)];
    for votes in [1, 2, 256, u32::MAX] {
        for (rule, old_rule) in
            [(FilterRule::LongestFirst, 1), (FilterRule::HighestScore, 2), (FilterRule::LeftmostLongest, 3)]
        {
            // Published revision-zero identities, including the largest quorum.
            let legacy = (u64::from(votes) << 8) | (old_rule << 4) | 3;
            cases.push((
                EntityMergePolicy::Consensus { min_votes: NonZeroU32::new(votes).unwrap(), overlap_rule: rule },
                legacy,
            ));
        }
    }
    let mut current = std::collections::BTreeSet::new();
    for (policy, legacy) in cases {
        let step = ConsensusEntityMerger::new(vec![Key::named("first")], Key::named("merged"), policy);
        let identity = step.config_hash();
        assert_ne!(identity, legacy, "revised grouping shares legacy identity for {policy:?}");
        assert_eq!(identity, step.config_hash());
        assert!(current.insert(identity), "policies or quorum counts collide for {policy:?}");
    }
}

#[test]
fn priority_fallback_keeps_disjoint_sub_token_entities_on_straddling_token() {
    let make = |span: Span, tok_start: u32, tok_end: u32, kind: &str| {
        let mut spans = Spans::new(ViewId::SOURCE);
        spans.push(span);
        Entities {
            spans,
            tokens: vec![IxRange::new(tok_start, tok_end)],
            kind: vec![Tag(0)],
            kinds: TagSet::new("ner", &[kind]),
            score: vec![0.0],
        }
    };
    let date_layer = make(Span::new(0, 10), 0, 3, "date");
    let time_layer = make(Span::new(11, 20), 2, 5, "time");
    let c = consensus(&[&date_layer, &time_layer], EntityMergePolicy::PriorityFallback).unwrap();
    assert_eq!(rows(&c.entities), [(0, 3, "date", 0.0), (2, 5, "time", 0.0)]);
    assert_eq!(c.entities.spans.get(turbo_analysis::Ix::new(0)), Span::new(0, 10));
    assert_eq!(c.entities.spans.get(turbo_analysis::Ix::new(1)), Span::new(11, 20));
    assert_eq!(c.winner, [Vote { input: 0, entity: 0 }, Vote { input: 1, entity: 0 }]);

    let single_tok_date = make(Span::new(0, 10), 0, 1, "date");
    let single_tok_time = make(Span::new(11, 20), 0, 1, "time");
    let c_single = consensus(&[&single_tok_date, &single_tok_time], EntityMergePolicy::PriorityFallback).unwrap();
    assert_eq!(rows(&c_single.entities), [(0, 1, "date", 0.0), (0, 1, "time", 0.0)]);
    assert_eq!(c_single.entities.spans.get(turbo_analysis::Ix::new(0)), Span::new(0, 10));
    assert_eq!(c_single.entities.spans.get(turbo_analysis::Ix::new(1)), Span::new(11, 20));
}

#[test]
fn consensus_propagates_concept_iris_and_separates_same_name_labels_across_schemes() {
    use turbo_analysis::{Ix, TagConcept};

    // Text: "Pump Alpha and Pump Beta" (5 tokens).
    let text = "Pump Alpha and Pump Beta";
    let tok_ranges = [(0, 4), (5, 10), (11, 14), (15, 19), (20, 24)];
    let iso = TagConcept::new(Some("https://data.15926.org/rdl/RDS416834"), Some("iso-15926"));
    let iec = TagConcept::new(Some("http://example.org/iec#Pump"), Some("iec-61987"));

    let voter_layer = |second_concept: TagConcept, s0: f64, s1: f64| {
        let kinds = TagSet::try_with_concepts("ner", &["Pump", "Pump"], vec![iso.clone(), second_concept]).unwrap();
        let mut spans = Spans::new(ViewId::SOURCE);
        spans.push(Span::new(0, 10));
        spans.push(Span::new(15, 24));
        Entities {
            spans,
            tokens: vec![IxRange::new(0, 2), IxRange::new(3, 5)],
            kind: vec![Tag(0), Tag(1)],
            kinds,
            score: vec![s0, s1],
        }
    };

    // Both voters agree on "Pump Alpha" as ISO Pump; on "Pump Beta", voter 1 emits ISO Pump
    // while voter 2 emits IEC Pump (same surface label "Pump", different concept IRI/scheme).
    let mut doc = Document::new(text);
    let mut tok_spans = Spans::new(ViewId::SOURCE);
    for (a, b) in tok_ranges {
        tok_spans.push(Span::new(a, b));
    }
    doc.add(&Key::DEFAULT, Tokens { spans: tok_spans, sentence: None }, Provenance::by("test:tokens")).unwrap();
    for (name, second, s0, s1) in [("v1", iso.clone(), 0.85, 0.90), ("v2", iec.clone(), 0.95, 0.88)] {
        let p =
            Provenance { reads: vec![Key::<Tokens>::DEFAULT.id()], model: Some(model(name)), ..Provenance::by(name) };
        doc.add(&Key::named(name), voter_layer(second, s0, s1), p).unwrap();
    }

    // Under min_votes = 2, only "Pump Alpha" (ISO Pump) reaches quorum; "Pump Beta" has 1 vote per scheme.
    let quorum =
        EntityMergePolicy::Consensus { min_votes: NonZeroU32::new(2).unwrap(), overlap_rule: FilterRule::HighestScore };
    let merger = ConsensusEntityMerger::new(vec![Key::named("v1"), Key::named("v2")], Key::named("quorum"), quorum);
    let union_merger = ConsensusEntityMerger::new(
        vec![Key::named("v1"), Key::named("v2")],
        Key::named("union"),
        EntityMergePolicy::RawUnion,
    );
    let analyzer = Analyzer::builder()
        .given(Key::<Tokens>::DEFAULT)
        .given(Key::<Entities>::named("v1"))
        .given(Key::<Entities>::named("v2"))
        .step(merger)
        .step(union_merger)
        .build()
        .unwrap();
    let mut docs = vec![doc];
    for r in analyzer.run(&mut docs) {
        r.unwrap();
    }
    let doc = &docs[0];

    let q_ent = doc.get_key(&Key::<Entities>::named("quorum")).unwrap();
    assert_eq!(rows(q_ent), [(0, 2, "Pump", 0.95)]);
    assert_eq!(q_ent.iri(Ix::new(0)), Some("https://data.15926.org/rdl/RDS416834"));
    assert_eq!(q_ent.scheme(Ix::new(0)), Some("iso-15926"));
    let q_ev = doc.get_key(&Key::<Evidence<Entities>>::named("quorum")).unwrap();
    q_ev.verify(doc).unwrap();
    assert_eq!(q_ev.iri_of(0), Some("https://data.15926.org/rdl/RDS416834"));
    assert_eq!(q_ev.scheme_of(0), Some("iso-15926"));

    // Under RawUnion, "Pump Beta" keeps both distinct concepts with their respective IRIs and schemes.
    let u_ent = doc.get_key(&Key::<Entities>::named("union")).unwrap();
    assert_eq!(u_ent.score.len(), 3);
    let triples: Vec<(&str, Option<&str>, Option<&str>)> = (0..u_ent.score.len())
        .map(|i| {
            let ix = Ix::new(i as u32);
            (u_ent.kinds.label(u_ent.kind[i]), u_ent.iri(ix), u_ent.scheme(ix))
        })
        .collect();
    assert_eq!(
        triples,
        [
            ("Pump", Some("https://data.15926.org/rdl/RDS416834"), Some("iso-15926")),
            ("Pump", Some("https://data.15926.org/rdl/RDS416834"), Some("iso-15926")),
            ("Pump", Some("http://example.org/iec#Pump"), Some("iec-61987")),
        ]
    );
    let u_ev = doc.get_key(&Key::<Evidence<Entities>>::named("union")).unwrap();
    u_ev.verify(doc).unwrap();
    assert_eq!(u_ev.iri_of(2), Some("http://example.org/iec#Pump"));
    assert_eq!(u_ev.scheme_of(2), Some("iec-61987"));
}

/// A recognizer that reports what it doubts with a low score gives the
/// merged layer the rest of its entities, under every policy, and its own
/// layer keeps all.
#[test]
fn an_input_with_a_least_score_gives_no_entity_and_no_vote_below_it() {
    let policies = [
        EntityMergePolicy::RawUnion,
        EntityMergePolicy::PriorityFallback,
        EntityMergePolicy::Consensus { min_votes: NonZeroU32::MIN, overlap_rule: FilterRule::HighestScore },
    ];
    for policy in policies {
        let inputs = NAMES.map(Key::<Entities>::named).to_vec();
        let plain = ConsensusEntityMerger::new(inputs, Key::DEFAULT, policy);
        let same = ConsensusEntityMerger::new(plain.inputs.clone(), Key::DEFAULT, policy)
            .with_least_score(&Key::named("crf"), 0.0);
        assert_eq!(Step::config_hash(&plain), Step::config_hash(&same));
        // 0.85 is the score of the second entity of `crf`, 0.7 of the first.
        let least = same.with_least_score(&Key::named("crf"), 0.85);
        assert_ne!(Step::config_hash(&plain), Step::config_hash(&least));
        let other = ConsensusEntityMerger::new(plain.inputs.clone(), Key::DEFAULT, policy)
            .with_least_score(&Key::named("crf"), 0.7);
        assert_ne!(Step::config_hash(&other), Step::config_hash(&least));
        let votes = |merger: &ConsensusEntityMerger| -> Vec<(u32, u32)> {
            let (_, evidence) = merger.build(&document()).unwrap();
            let mut votes: Vec<(u32, u32)> = evidence.support.iter().map(|s| (s.layer, s.start)).collect();
            votes.sort_unstable();
            votes
        };
        let without: Vec<(u32, u32)> = votes(&plain).into_iter().filter(|&v| v != (2, 0)).collect();
        assert!(votes(&plain).contains(&(2, 0)), "{policy:?}");
        assert_eq!(votes(&least), without, "{policy:?}");
        // A recognizer without scores writes 0, which is below no least score.
        let named = ConsensusEntityMerger::new(least.inputs.clone(), Key::DEFAULT, policy)
            .with_least_score(&Key::named("dictionary"), 0.9);
        assert_eq!(votes(&named), votes(&plain), "{policy:?}");
        // The least score of a second input leaves that of the first.
        let both = least.with_least_score(&Key::named("dictionary"), 0.9);
        assert_eq!(both.least_scores.iter().filter(|&&s| s > 0.0).count(), 2);
        assert_eq!(votes(&both), without, "{policy:?}");
    }
}

/// An input can leave one of its types out of the merged layer, under every
/// policy, and its own layer keeps it.
#[test]
fn an_input_without_a_type_gives_no_entity_and_no_vote_of_it() {
    let doc = document();
    let crf = doc.get_key(&Key::<Entities>::named("crf")).unwrap();
    let label = crf.kinds.label(crf.kind[0]).to_owned();
    let of_type = |at: usize| crf.kinds.label(crf.kind[at]) == label;
    let policies = [
        EntityMergePolicy::RawUnion,
        EntityMergePolicy::PriorityFallback,
        EntityMergePolicy::Consensus { min_votes: NonZeroU32::MIN, overlap_rule: FilterRule::HighestScore },
    ];
    for policy in policies {
        let merger = || ConsensusEntityMerger::new(NAMES.map(Key::<Entities>::named).to_vec(), Key::DEFAULT, policy);
        let without = merger().without_type(&Key::named("crf"), &label);
        assert_ne!(Step::config_hash(&merger()), Step::config_hash(&without));
        let twice = merger().without_type(&Key::named("crf"), &label).without_type(&Key::named("crf"), &label);
        assert_eq!(Step::config_hash(&twice), Step::config_hash(&without));
        let other = merger().without_type(&Key::named("dictionary"), &label);
        assert_ne!(Step::config_hash(&other), Step::config_hash(&without));
        let least = merger().with_least_score(&Key::named("crf"), 0.0);
        assert_eq!(Step::config_hash(&merger()), Step::config_hash(&least));
        let (_, evidence) = without.build(&doc).unwrap();
        let crf_votes: Vec<usize> =
            evidence.support.iter().filter(|s| s.layer == 2).map(|s| s.start as usize).collect();
        assert!(!crf_votes.iter().any(|&at| of_type(at)), "{policy:?} {crf_votes:?}");
        // The votes of the other inputs stay.
        assert!(evidence.support.iter().any(|s| s.layer != 2), "{policy:?}");
    }
}
