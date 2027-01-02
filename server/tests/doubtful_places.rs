//! The place-name step reports the names it doubts with a low score
//! (#5074): the caller reads each score as the entity's probability, and
//! the steps that take an entity for sure leave the doubtful ones out.

#![cfg(feature = "full")]

#[path = "progressive_heads/bundle.rs"]
mod bundle;
mod common;
#[path = "progressive_heads/harness.rs"]
mod harness;

use std::num::NonZeroU32;

use bundle::*;
use harness::*;
use turbo_analysis::{
    Document, Edges, Evidence, FilterRule, Groups, Key, KeyId, Provenance, Span, Spans, TagSet, View, ViewId,
};
use turbo_analysis_layers::{Entities, Sentences, Tokens};
use turbo_geo::{Locations, PLACE_SCORE};
use turbo_kserve::offsets::OffsetMode as Offsets;
use turbo_kserve::progressive::heads::COREF_INSTANCE;
use turbo_kserve::progressive::{PLACES, compile_analyzer};
use turbo_kserve::proto::result::typed_annotation::Value as Typed;
use turbo_kserve::proto::result::{AnalyzePipelineRequest, OffsetMode, TypedResultOptions};
use turbo_kserve::results::disclosure::Disclosure;
use turbo_kserve::results::search_projection::document_to_search_projection_bound;
use turbo_kserve::results::typed::document_to_typed;
use turbo_namefind::{ConsensusEntityMerger, EntityMergePolicy};
use turbo_relation::Relations;
use turbo_tagger::{CorefTagger, RelationTagger};

const TEXT: &str = "Lady Warwick reads the Boston Globe in Paris. Reading is fun, and Oslo is near Berlin.";

/// The names of [`TEXT`] with their scores: the places, and the person and
/// the newspaper around two of them.
const NAMES: [(&str, f64); 8] = [
    ("Lady Warwick", 0.57),
    ("Warwick", 0.01),
    ("Boston", 0.19),
    ("Boston Globe", 0.77),
    ("Paris", 0.94),
    ("Reading", 0.22),
    ("Oslo", 0.80),
    ("Berlin", 0.94),
];

/// The kinds of [`NAMES`].
const KINDS: [&str; 8] =
    ["person", "location", "location", "organization", "location", "location", "location", "location"];

const STEPS: [&str; 3] = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo-geo:names"];

fn analyzed(steps: &[&str]) -> Document {
    let mut doc = Document::new(TEXT);
    let analyzer = compile_analyzer(&doc, steps).unwrap();
    analyzer.run(std::slice::from_mut(&mut doc)).into_iter().for_each(Result::unwrap);
    doc
}

fn rows(entities: &Entities) -> Vec<(&'static str, f64)> {
    entities.spans.iter().zip(&entities.score).map(|((_, s), &score)| (&TEXT[s.range()], score)).collect()
}

/// The names with the score of a place.
fn places() -> Vec<(&'static str, f64)> {
    NAMES.into_iter().filter(|n| n.1 >= PLACE_SCORE).collect()
}

/// Whether the entity at `row` of the default layer is a doubtful one.
fn doubtful(row: usize) -> bool {
    NAMES[row].1 < PLACE_SCORE
}

#[test]
fn the_step_writes_every_name_and_the_caller_reads_its_score() {
    for steps in [&STEPS[..], &["turbo:normalize:case-fold", STEPS[0], STEPS[1], STEPS[2]]] {
        assert_eq!(rows(analyzed(steps).get::<Entities>().unwrap()), NAMES, "{steps:?}");
    }
    let doc = analyzed(&STEPS);
    let typed = document_to_typed("doc", &doc, ViewId::SOURCE, Offsets::Utf8).unwrap();
    let layer = typed.layers.iter().find(|l| l.id == "turbo:entities").unwrap();
    let mut kinds = Vec::new();
    let read: Vec<(&str, f64)> = layer
        .annotations
        .iter()
        .map(|a| {
            let Some(Typed::Entity(entity)) = &a.value else { panic!("no entity: {a:?}") };
            kinds.push(entity.kind.clone());
            (&TEXT[a.spans[0].start as usize..a.spans[0].end as usize], a.probability.unwrap())
        })
        .collect();
    assert_eq!((read, kinds), (NAMES.to_vec(), KINDS.map(String::from).to_vec()));
}

/// The server's merge of the names with a model's. The newspaper is one
/// entity with the vote and the score of the model alone, whether that has
/// the same words or takes them for another kind.
#[test]
fn a_model_and_the_step_on_the_same_words_give_one_entity_and_one_vote() {
    let globe = TEXT.find("Boston Globe").unwrap() as u32;
    let named = analyzed(&STEPS);
    let e = named.get::<Entities>().unwrap();
    for kind in ["organization", "person"] {
        let mut doc = analyzed(&STEPS[..2]);
        let places = Entities {
            spans: e.spans.clone(),
            tokens: e.tokens.clone(),
            kind: e.kind.clone(),
            kinds: e.kinds.clone(),
            score: e.score.clone(),
        };
        let kinds = TagSet::new("model", &["person", "organization", "location"]);
        let mut spans = Spans::new(ViewId::SOURCE);
        spans.push(Span::new(globe, globe + 12));
        let tokens = vec![doc.get::<Tokens>().unwrap().spans.within(Span::new(globe, globe + 12))];
        let model = Entities { spans, tokens, kind: vec![kinds.tag(kind).unwrap()], kinds, score: vec![0.4] };
        let keys = || vec![Key::<Entities>::named("gliner"), Key::<Entities>::named(PLACES)];
        doc.add(&keys()[0], model, Provenance::by("test:model")).unwrap();
        doc.add(&keys()[1], places, Provenance::by("turbo-geo:names")).unwrap();
        for policy in [
            EntityMergePolicy::PriorityFallback,
            EntityMergePolicy::Consensus { min_votes: NonZeroU32::MIN, overlap_rule: FilterRule::HighestScore },
        ] {
            let merger = ConsensusEntityMerger::new(keys(), Key::DEFAULT, policy);
            let (merged, evidence) = merger.with_least_score(&keys()[1], PLACE_SCORE).build(&doc).unwrap();
            let want = [("Boston Globe", 0.4), ("Paris", 0.94), ("Oslo", 0.80), ("Berlin", 0.94)];
            assert_eq!(rows(&merged), want, "{kind} {policy:?}");
            assert_eq!(merged.kinds.label(merged.kind[0]), kind);
            assert_eq!(evidence.support.len(), want.len(), "{kind} {policy:?}: one vote for each");
        }
    }
}

/// `London's` is one token to the server's tokenizer. The place has that
/// token, so the typed result is one that `RoundTripTypedDocument` takes and
/// the coreference head can read, and a model that wrote the token is taken
/// for the same entity.
#[tokio::test]
async fn a_place_in_the_possessive_has_a_token() {
    let dir =
        bundle::bundle("possessive-places", |m| m["heads"] = serde_json::json!([heads()[0].clone(), coref_head()]));
    let (server, mut client) = serve_models(vec![model(&dir, MODEL, MAX_SEQ)]).await;
    for mark in ["'", "\u{2019}"] {
        let text = format!(
            "Sydney{mark}s  harbour is big. London{mark}s bridges are old. \
             Lord Halifax{mark}s son reads the Boston Globe{mark}s report."
        );
        let of = |word: &str| format!("{word}{mark}s");
        let want = [
            ("Sydney", of("Sydney")),
            ("London", of("London")),
            ("Lord Halifax", format!("Lord {}", of("Halifax"))),
            ("Halifax", of("Halifax")),
            ("Boston", "Boston".to_string()),
            ("Boston Globe", format!("Boston {}", of("Globe"))),
        ];
        let merged = ["turbo-namefind:rule-entities"];
        // The names of a normalized text are put back in the source view.
        let space = ["turbo:normalize:whitespace"];
        for (first, more, want) in [
            (&[][..], &["turbo-tagger:coref"][..], &want[..]),
            (&space, &["turbo-tagger:coref"], &want),
            (&[], &merged, &want[1..2]),
        ] {
            let steps: Vec<&str> = first.iter().chain(&STEPS).chain(more).copied().collect();
            let mut call = request(&text, "", &steps);
            if !steps.iter().any(|step| step.starts_with("turbo-tagger:")) {
                call.model.clear();
            }
            call.typed_result =
                Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: false });
            let events = run(&mut client, call).await;
            let typed = complete(&events).typed.clone().unwrap();
            let layer = |id: &str| typed.layers.iter().find(|l| l.id == id && l.instance.is_empty()).unwrap();
            let tokens = &layer("turbo:tokens").annotations;
            let got: Vec<(&str, &str)> = layer("turbo:entities")
                .annotations
                .iter()
                .map(|a| {
                    let Some(Typed::Entity(e)) = &a.value else { panic!("no entity: {a:?}") };
                    let (first, last) = (&tokens[e.token_start as usize], &tokens[e.token_end as usize - 1]);
                    let cut = |from: u32, to: u32| &text[from as usize..to as usize];
                    (cut(a.spans[0].start, a.spans[0].end), cut(first.spans[0].start, last.spans[0].end))
                })
                .collect();
            assert_eq!(got, want.iter().map(|(name, words)| (*name, &**words)).collect::<Vec<_>>(), "{steps:?}");
            assert_eq!(client.round_trip_typed_document(typed.clone()).await.unwrap().into_inner(), typed);
        }

        // A model has the token, the step the name in it: one entity.
        let mut doc = Document::new(text.as_str());
        let analyzer = compile_analyzer(&doc, &STEPS).unwrap();
        analyzer.run(std::slice::from_mut(&mut doc)).into_iter().for_each(Result::unwrap);
        let places = doc.get::<Entities>().unwrap();
        let mut spans = Spans::new(ViewId::SOURCE);
        spans.push(doc.get::<Tokens>().unwrap().spans.get(places.tokens[1].start));
        let kinds = TagSet::new("model", &["location"]);
        let kind = vec![kinds.tag("location").unwrap()];
        let model = Entities { spans, tokens: vec![places.tokens[1]], kind, kinds, score: vec![0.4] };
        for policy in [
            EntityMergePolicy::PriorityFallback,
            EntityMergePolicy::Consensus { min_votes: NonZeroU32::MIN, overlap_rule: FilterRule::HighestScore },
        ] {
            let one = turbo_namefind::consensus(&[&model, places], policy).unwrap();
            let london = one.entities.spans.iter().filter(|(_, s)| text[s.range()].starts_with("London")).count();
            assert_eq!(london, 1, "{policy:?}");
        }
    }
    server.stop().await;
}

#[test]
fn the_search_projection_has_the_places_alone() {
    let doc = analyzed(&STEPS);
    let hash = [0u8; 32];
    let full = &Disclosure::FULL;
    let got = document_to_search_projection_bound("doc", &doc, ViewId::SOURCE, Offsets::Utf8, None, &hash, full);
    let found = got.unwrap().entities.unwrap();
    let names: Vec<(&str, f64)> = found
        .affirmed
        .iter()
        .chain(&found.negated)
        .chain(&found.uncertain)
        .map(|e| (&TEXT[e.span_start as usize..e.span_end as usize], e.score))
        .collect();
    assert_eq!(names, places());
    // The rows keep their places in the layer.
    assert_eq!(found.affirmed.iter().map(|e| e.entity_index).collect::<Vec<_>>(), [4, 6, 7]);
}

/// The merged entities have no nationality word. An index of the country
/// step alone has none either, so that one text gives one index.
#[test]
fn the_search_projection_has_no_nationality_word() {
    let text = "Australian coal is sold in Norway. Australia's ships sail to Oslo.";
    let projected = |last: &str| {
        let mut doc = Document::new(text);
        let steps = [STEPS[0], STEPS[1], STEPS[2], "turbo-geo:countries", last];
        let analyzer = compile_analyzer(&doc, &steps[..if last.is_empty() { 4 } else { 5 }]).unwrap();
        analyzer.run(std::slice::from_mut(&mut doc)).into_iter().for_each(Result::unwrap);
        let (hash, full) = ([0u8; 32], &Disclosure::FULL);
        let got = document_to_search_projection_bound("doc", &doc, ViewId::SOURCE, Offsets::Utf8, None, &hash, full);
        let found = got.unwrap().entities.unwrap().affirmed;
        found
            .iter()
            .map(|e| &text[e.span_start as usize..e.span_end as usize])
            .collect::<std::collections::BTreeSet<_>>()
    };
    let want = ["Australia", "Norway", "Oslo"].into();
    assert_eq!(projected(""), want);
    assert_eq!(projected("turbo-namefind:rule-entities"), want);
    // A model with such a type of its own keeps it.
    let mut doc = analyzed(&STEPS[..2]);
    let kinds = TagSet::new("model", &["nationality"]);
    let mut spans = Spans::new(ViewId::SOURCE);
    spans.push(Span::new(0, 4));
    let tokens = vec![doc.get::<Tokens>().unwrap().spans.within(Span::new(0, 4))];
    let model = Entities { spans, tokens, kind: vec![kinds.tag("nationality").unwrap()], kinds, score: vec![0.9] };
    doc.add(&Key::DEFAULT, model, Provenance::by("test:model")).unwrap();
    let (hash, full) = ([0u8; 32], &Disclosure::FULL);
    let got = document_to_search_projection_bound("doc", &doc, ViewId::SOURCE, Offsets::Utf8, None, &hash, full);
    assert_eq!(got.unwrap().entities.unwrap().affirmed.len(), 1);
}

/// The country step passes on the names that the place-name step doubts, and
/// the coordinates are of the places alone.
#[test]
fn a_doubtful_name_has_no_coordinates() {
    let doc = analyzed(&[STEPS[0], STEPS[1], STEPS[2], "turbo-geo:countries", "turbo-geo:geocode"]);
    assert_eq!(rows(doc.get::<Entities>().unwrap()), NAMES);
    let found = doc.get::<Locations>().unwrap().spans.iter().map(|(_, span)| &TEXT[span.range()]);
    assert_eq!(found.collect::<Vec<_>>(), ["Paris", "Oslo", "Berlin"]);
}

#[test]
fn the_merged_entities_have_the_places_and_the_places_layer_has_all() {
    let doc = analyzed(&[STEPS[0], STEPS[1], STEPS[2], "turbo-namefind:rule-entities"]);
    assert_eq!(rows(doc.get_key(&Key::<Entities>::named(PLACES)).unwrap()), NAMES);
    assert_eq!(rows(doc.get::<Entities>().unwrap()), places());
    doc.get::<Evidence<Entities>>().unwrap().verify(&doc).unwrap();
}

/// The relation and the coreference head over the names of the step, in the
/// same run and over a graph that has them already.
#[tokio::test]
async fn the_head_steps_link_the_places_alone() {
    let dir = bundle::bundle("doubtful-places", |m| {
        m["heads"] = serde_json::json!([heads()[0].clone(), relation_head(&[]), coref_head()])
    });
    let (server, mut client) = serve_models(vec![model(&dir, MODEL, MAX_SEQ)]).await;
    let linking = ["turbo-tagger:relations", "turbo-tagger:coref"];
    let names =
        complete(&run(&mut client, AnalyzePipelineRequest { model: String::new(), ..request(TEXT, "", &STEPS) }).await)
            .graph
            .clone();
    let all: Vec<&str> = STEPS.into_iter().chain(linking).collect();
    // Over the merged entities the heads leave out none, and their hash tells.
    let merged = STEPS.into_iter().chain(["turbo-namefind:rule-entities"]).chain(linking);
    let merged = document(complete(&run(&mut client, request(TEXT, "", &merged.collect::<Vec<_>>())).await));
    let hash = |doc: &Document, layer: KeyId| doc.provenance(layer).unwrap().config;
    let made = [Key::<Relations>::DEFAULT.id(), Key::<Edges<Entities, Entities>>::named(COREF_INSTANCE).id()];
    let mut over_a_graph = request("", "", &linking);
    over_a_graph.initial_graph = names.to_vec();
    for (how, call) in [("one run", request(TEXT, "", &all)), ("a graph", over_a_graph)] {
        let doc = document(complete(&run(&mut client, call).await));
        let entities = doc.get::<Entities>().unwrap();
        assert_eq!(rows(entities), NAMES, "{how}");
        assert!(made.iter().all(|&layer| hash(&doc, layer) != hash(&merged, layer)), "{how}");
        let relations = doc.get::<Relations>().unwrap();
        let ends = |r: &Relations| -> Vec<usize> { r.subject.iter().chain(&r.object).map(|e| e.get()).collect() };
        assert!(!relations.subject.is_empty(), "{how}: the seeded head keeps some relation");
        assert!(ends(relations).iter().all(|&e| !doubtful(e)), "{how}: {:?}", ends(relations));
        let links = doc.require(&Key::<Edges<Entities, Entities>>::named(COREF_INSTANCE)).unwrap();
        let ends_of = |l: &Edges<Entities, Entities>| -> Vec<usize> {
            l.iter().flat_map(|(_, e)| [e.from.get(), e.to.get()]).collect()
        };
        assert!(ends_of(links).iter().all(|&e| !doubtful(e)), "{how}: {:?}", ends_of(links));
        // Each entity is still in one chain, a doubtful one by itself.
        let chains = doc.get::<Groups<Entities>>().unwrap();
        let mut members: Vec<usize> = chains.iter().flat_map(|(_, c)| c.iter().map(|e| e.get())).collect();
        members.sort_unstable();
        assert_eq!(members, (0..NAMES.len()).collect::<Vec<_>>(), "{how}");
        assert!(chains.iter().all(|(_, c)| c.len() == 1 || c.iter().all(|e| !doubtful(e.get()))), "{how}");

        // The same heads link the doubtful names when they are given them.
        let (view, tokens) = (doc.require(&Key::<View>::DEFAULT).unwrap(), doc.get::<Tokens>().unwrap());
        let (o, sentences) = (encoder_options(MAX_SEQ), doc.get::<Sentences>());
        let (free, _) =
            RelationTagger::open(&dir, None, &o).unwrap().relations(view, tokens, entities, sentences, None).unwrap();
        assert!(ends(&free).iter().any(|&e| doubtful(e)), "the seeded relation head links a doubtful name");
        let (_, free) = CorefTagger::open(&dir, None, &o).unwrap().resolve(view, tokens, entities, None).unwrap();
        assert!(ends_of(&free).iter().any(|&e| doubtful(e)), "the seeded coreference head links a doubtful name");
    }
    server.stop().await;
}
