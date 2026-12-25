//! The place-name step reports the names it doubts with a low score
//! (#5074): the caller reads each score as the entity's probability, and
//! the steps that take an entity for sure leave the doubtful ones out.

#![cfg(feature = "full")]

#[path = "progressive_heads/bundle.rs"]
mod bundle;
mod common;
#[path = "progressive_heads/harness.rs"]
mod harness;

use bundle::*;
use harness::*;
use turbo_analysis::{Document, Edges, Evidence, Groups, Key, KeyId, View, ViewId};
use turbo_analysis_layers::{Entities, Sentences, Tokens};
use turbo_geo::PLACE_SCORE;
use turbo_kserve::offsets::OffsetMode as Offsets;
use turbo_kserve::progressive::heads::COREF_INSTANCE;
use turbo_kserve::progressive::{PLACES, compile_analyzer};
use turbo_kserve::proto::result::typed_annotation::Value as Typed;
use turbo_kserve::results::disclosure::Disclosure;
use turbo_kserve::results::search_projection::document_to_search_projection_bound;
use turbo_kserve::results::typed::document_to_typed;
use turbo_relation::Relations;
use turbo_tagger::{CorefTagger, RelationTagger};

const TEXT: &str = "Lady Warwick reads the Boston Globe in Paris. Reading is fun, and Oslo is near Berlin.";

/// The names of [`TEXT`] with their scores.
const NAMES: [(&str, f64); 6] =
    [("Warwick", 0.01), ("Boston", 0.19), ("Paris", 0.94), ("Reading", 0.22), ("Oslo", 0.80), ("Berlin", 0.94)];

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
    let read: Vec<(&str, f64)> = layer
        .annotations
        .iter()
        .map(|a| {
            assert!(matches!(a.value, Some(Typed::Entity(_))));
            (&TEXT[a.spans[0].start as usize..a.spans[0].end as usize], a.probability.unwrap())
        })
        .collect();
    assert_eq!(read, NAMES);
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
    assert_eq!(found.affirmed.iter().map(|e| e.entity_index).collect::<Vec<_>>(), [2, 4, 5]);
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
    let (server, mut client) = serve_models(vec![model(&dir, "heads", MAX_SEQ)]).await;
    let linking = ["turbo-tagger:relations", "turbo-tagger:coref"];
    let names = complete(&run(&mut client, request(TEXT, "", &STEPS)).await).graph.clone();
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
