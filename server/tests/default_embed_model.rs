//! Which embedding model a call that names none runs on, and that
//! Capabilities lists the same one. Real bundles, a real server, a real
//! client.

#![cfg(feature = "full")]

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use common::*;
use turbo_analysis::Document;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis_layers::{Chunks, Sentences, Subwords, Vectors};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::{
    AnalyzePipelineRequest, CapabilitiesRequest, DocumentGraphResponse, LayerWireStatus, LoadBundleRequest,
    UnloadBundleRequest,
};
use turbo_kserve::results::document::codecs;
use turbo_kserve::{Serve, Server};

const TEXT: &str = "Ada wrote the first program. The engine was never built.";

fn testdata(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata").join(name)
}

/// The bundles served in this order on the CPU, each under its name,
/// none of them loaded yet.
async fn serve_all(models: &[(&str, &Path)]) -> (Server, Analysis) {
    let models = models.iter().map(|(name, bundle)| ModelConfig {
        bundle: bundle.to_str().unwrap().to_string(),
        name: Some((*name).into()),
        device: Device::Index(cpu()),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    });
    let s = Server::start("127.0.0.1:0".parse().unwrap(), models.collect(), MAX, Serve::default()).await.unwrap();
    let at = format!("http://{}", s.local_addr());
    let a = turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient::connect(at).await.unwrap();
    (s, a.max_decoding_message_size(MAX))
}

/// The load of `bundle` under `name` on the CPU.
fn load(name: &str, bundle: &Path) -> LoadBundleRequest {
    LoadBundleRequest {
        name: name.into(),
        bundle: bundle.to_str().unwrap().into(),
        device: cpu(),
        sessions: 1,
        ..Default::default()
    }
}

fn request(profile: &str, steps: &[&str]) -> AnalyzePipelineRequest {
    AnalyzePipelineRequest {
        doc_id: "doc".into(),
        text: TEXT.into(),
        profile: profile.into(),
        steps: steps.iter().map(|s| (*s).into()).collect(),
        ..Default::default()
    }
}

/// The final answer to `request`, or its refusal.
async fn answer(a: &mut Analysis, request: AnalyzePipelineRequest) -> Result<DocumentGraphResponse, tonic::Status> {
    let mut events = a.analyze_document_progressive(request).await?.into_inner();
    while let Some(event) = events.message().await? {
        if let Some(Event::Complete(done)) = event.event {
            return Ok(done);
        }
    }
    panic!("the stream ended without its final answer")
}

async fn analyzed(a: &mut Analysis, profile: &str, steps: &[&str]) -> DocumentGraphResponse {
    answer(a, request(profile, steps)).await.unwrap()
}

async fn refused(a: &mut Analysis, profile: &str, steps: &[&str]) -> tonic::Status {
    answer(a, request(profile, steps)).await.unwrap_err()
}

/// The manifest digest of the model that wrote `layer`, in an answer
/// whose every layer is OK.
fn wrote(done: &DocumentGraphResponse, layer: &str) -> String {
    for l in &done.layers {
        assert_eq!(l.status, LayerWireStatus::Ok as i32, "{l:?}");
    }
    let info = done.layers.iter().find(|l| l.layer == layer).unwrap_or_else(|| panic!("no {layer}: {:?}", done.layers));
    info.model.as_ref().unwrap_or_else(|| panic!("{layer} names no model")).sha256.clone()
}

/// The digest Capabilities lists for the served `name`.
async fn digest(a: &mut Analysis, name: &str) -> String {
    let listed = a.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    listed.bundles.into_iter().find(|b| b.name == name).unwrap().model.unwrap().sha256
}

/// The model Capabilities says a call naming none embeds with.
async fn listed_default(a: &mut Analysis) -> String {
    a.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner().default_embed_model
}

#[tokio::test]
async fn a_call_naming_no_model_embeds_with_the_embedding_model_and_not_the_tagger_served_first() {
    let (tagger, embedder) = (testdata("tiny-bert-heads-bundle"), testdata("tiny-bert-bundle"));
    let (s, mut a) = serve_all(&[("tagger", &tagger), ("embedder", &embedder), ("second", &embedder)]).await;
    assert_eq!(listed_default(&mut a).await, "", "no model is loaded yet");
    s.load().await.unwrap();
    let (tagger, embedder) = (digest(&mut a, "tagger").await, digest(&mut a, "embedder").await);
    assert_ne!(tagger, embedder);
    assert_eq!(listed_default(&mut a).await, "embedder", "the first served of those that embed");
    let done = analyzed(&mut a, "default-v1", &[]).await;
    for layer in ["turbo:subwords", "turbo:embeddings<turbo:chunks>"] {
        assert_eq!(wrote(&done, layer), embedder, "{layer}");
    }
    // A step that needs a head runs on the model that has it.
    let done = analyzed(&mut a, "annotate-v1", &[]).await;
    assert_eq!(wrote(&done, "turbo:pos"), tagger);
    s.stop().await;
}

/// The steps of a call that reads vectors and a tagger beside each other.
const MIXED: [&str; 5] = [
    "turbo-sentdetect:rules",
    "turbo-tokenize:uax29-untyped",
    "turbo:subwords",
    "turbo-tagger:pos",
    "turbo:sentence-vectors",
];

#[tokio::test]
async fn a_call_for_tags_and_vectors_runs_each_on_its_own_model() {
    let (tagger, embedder) = (testdata("tiny-bert-heads-bundle"), testdata("tiny-bert-bundle"));
    let (s, mut a) = serve_all(&[("tagger", &tagger), ("embedder", &embedder)]).await;
    s.load().await.unwrap();
    let done = analyzed(&mut a, "", &MIXED).await;
    assert_eq!(wrote(&done, "turbo:pos"), digest(&mut a, "tagger").await);
    assert_eq!(wrote(&done, "turbo:embeddings<turbo:sentences>"), digest(&mut a, "embedder").await);
    s.stop().await;
}

#[tokio::test]
async fn a_server_of_taggers_has_no_default_and_refuses_vectors_without_a_model() {
    let tagger = testdata("tiny-bert-heads-bundle");
    let (s, mut a) = serve_all(&[("tagger", &tagger)]).await;
    s.load().await.unwrap();
    assert_eq!(listed_default(&mut a).await, "");
    for (profile, steps) in [("default-v1", &[][..]), ("", &MIXED[..]), ("", &MIXED[..3])] {
        let why = refused(&mut a, profile, steps).await;
        assert_eq!(why.code(), tonic::Code::NotFound, "{why}");
        assert!(why.message().contains("no embedding model is served") && why.message().contains("model"), "{why}");
    }
    let why = refused(&mut a, "", &["turbo:sat"]).await;
    assert_eq!(why.code(), tonic::Code::NotFound, "{why}");
    assert!(why.message().contains("a bundle with a token classifier"), "{why}");
    s.stop().await;
}

#[tokio::test]
async fn each_learned_step_finds_its_bundle_behind_an_embedding_model() {
    let (embedder, sat) = (testdata("tiny-bert-bundle"), testdata("tiny-sat-bundle"));
    let tagger = testdata("tiny-bert-heads-bundle");
    let (s, mut a) = serve_all(&[("embedder", &embedder), ("sat", &sat), ("tagger", &tagger)]).await;
    s.load().await.unwrap();
    let steps = ["turbo:sat", "turbo-tokenize:uax29-untyped", "turbo:subwords", "turbo:sentence-vectors"];
    let done = analyzed(&mut a, "", &steps).await;
    assert_eq!(wrote(&done, "turbo:sentences"), digest(&mut a, "sat").await);
    assert_eq!(wrote(&done, "turbo:embeddings<turbo:sentences>"), digest(&mut a, "embedder").await);
    let steps = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo-tagger:heads"];
    let done = analyzed(&mut a, "", &steps).await;
    assert_eq!(wrote(&done, "turbo:pos"), digest(&mut a, "tagger").await);
    s.stop().await;
}

/// A head step reads its own model's subwords where the call's are the
/// embedding model's.
#[tokio::test]
async fn entities_beside_the_embedding_models_subwords_come_from_the_tagger() {
    let (tagger, embedder) = (testdata("tiny-bert-heads-bundle"), testdata("tiny-bert-bundle"));
    let (s, mut a) = serve_all(&[("tagger", &tagger), ("embedder", &embedder)]).await;
    s.load().await.unwrap();
    let (tagger, embedder) = (digest(&mut a, "tagger").await, digest(&mut a, "embedder").await);
    let mut steps = MIXED;
    steps[3] = "turbo-tagger:entities";
    let done = analyzed(&mut a, "", &steps).await;
    assert_eq!(wrote(&done, "turbo:entities"), tagger);
    for layer in ["turbo:subwords", "turbo:embeddings<turbo:sentences>"] {
        assert_eq!(wrote(&done, layer), embedder, "{layer}");
    }
    s.stop().await;
}

/// The sentences of an answer.
fn sentences(done: &DocumentGraphResponse) -> Vec<String> {
    let doc = import(&DocumentGraph::from_bytes(&done.graph).unwrap(), codecs()).unwrap();
    doc.get::<Sentences>().unwrap().spans.iter().map(|(_, s)| TEXT[s.range()].to_owned()).collect()
}

/// `turbo:sat` cuts the sentences it cuts alone where the call's subwords
/// are the embedding model's, whichever of the two is served first.
#[tokio::test]
async fn learned_sentences_beside_another_models_subwords_are_those_of_sat_alone() {
    let (embedder, sat) = (testdata("tiny-bert-bundle"), testdata("tiny-sat-bundle"));
    for served in [[("sat", &*sat), ("embedder", &*embedder)], [("embedder", &*embedder), ("sat", &*sat)]] {
        let (s, mut a) = serve_all(&served).await;
        s.load().await.unwrap();
        let (sat, embedder) = (digest(&mut a, "sat").await, digest(&mut a, "embedder").await);
        let alone = sentences(&analyzed(&mut a, "", &["turbo:sat"]).await);
        assert!(!alone.is_empty());
        let done = analyzed(&mut a, "", &["turbo:sat", "turbo:subwords", "turbo:sentence-vectors"]).await;
        assert_eq!(wrote(&done, "turbo:sentences"), sat);
        for layer in ["turbo:subwords", "turbo:embeddings<turbo:sentences>"] {
            assert_eq!(wrote(&done, layer), embedder, "{layer}");
        }
        assert_eq!(sentences(&done), alone);
        let steps = [
            "turbo:sat",
            "turbo:subwords",
            "turbo-structure:blocks",
            "turbo:structure-boundaries",
            "turbo:chunker",
            "turbo:chunk-vectors",
        ];
        let done = analyzed(&mut a, "", &steps).await;
        assert_eq!(wrote(&done, "turbo:sentences"), sat);
        assert_eq!(wrote(&done, "turbo:embeddings<turbo:chunks>"), embedder);
        assert_eq!(sentences(&done), alone);
        let doc = import(&DocumentGraph::from_bytes(&done.graph).unwrap(), codecs()).unwrap();
        assert!(!doc.get::<Chunks>().unwrap().spans.is_empty());
        s.stop().await;
    }
}

/// `steps` naming no model over the graph of an earlier answer.
async fn continued(a: &mut Analysis, first: &DocumentGraphResponse, steps: &[&str]) -> DocumentGraphResponse {
    let over =
        AnalyzePipelineRequest { text: String::new(), initial_graph: first.graph.to_vec(), ..request("", steps) };
    answer(a, over).await.unwrap()
}

/// Over a graph whose subwords another model wrote, each step reads its
/// own model's.
#[tokio::test]
async fn a_call_over_another_models_subwords_runs_each_step_on_its_own() {
    let (embedder, sat) = (testdata("tiny-bert-bundle"), testdata("tiny-sat-bundle"));
    let tagger = testdata("tiny-bert-heads-bundle");
    let (s, mut a) = serve_all(&[("tagger", &tagger), ("sat", &sat), ("embedder", &embedder)]).await;
    s.load().await.unwrap();
    let (tagger, sat) = (digest(&mut a, "tagger").await, digest(&mut a, "sat").await);
    let embedder = digest(&mut a, "embedder").await;

    let pieces = analyzed(&mut a, "", &["turbo:subwords"]).await;
    assert_eq!(wrote(&pieces, "turbo:subwords"), embedder);
    let done = continued(&mut a, &pieces, &["turbo:sat"]).await;
    assert_eq!(wrote(&done, "turbo:sentences"), sat);
    let alone = analyzed(&mut a, "", &["turbo:sat"]).await;
    assert_eq!(sentences(&done), sentences(&alone));

    let tagged = analyzed(&mut a, "", &MIXED[..4]).await;
    assert_eq!(wrote(&tagged, "turbo:subwords"), tagger);
    let steps = ["turbo-structure:blocks", "turbo:structure-boundaries", "turbo:chunker", "turbo:chunk-vectors"];
    let chunked = continued(&mut a, &tagged, &steps).await;
    assert_eq!(wrote(&chunked, "turbo:embeddings<turbo:chunks>"), embedder);
    // A later call reads the subwords the one before it wrote.
    let done = continued(&mut a, &chunked, &["turbo:sentence-vectors"]).await;
    assert_eq!(wrote(&done, "turbo:embeddings<turbo:sentences>"), embedder);
    // The graph holds the embedding model's where a third model's would go.
    let third = AnalyzePipelineRequest {
        text: String::new(),
        model: "sat".into(),
        initial_graph: chunked.graph.to_vec(),
        ..request("", &["turbo:sentence-vectors"])
    };
    let why = answer(&mut a, third).await.unwrap_err();
    assert_eq!(why.code(), tonic::Code::InvalidArgument, "{why}");
    assert!(why.message().contains("initial_graph has the subwords of turboembed/tiny-bert"), "{why}");
    let doc = import(&DocumentGraph::from_bytes(&done.graph).unwrap(), codecs()).unwrap();
    assert_eq!(doc.get::<Subwords>().unwrap().model.sha256, tagger);
    let once = analyzed(&mut a, "", &[&MIXED[..3], &steps[..], &["turbo:sentence-vectors"]].concat()).await;
    let once = import(&DocumentGraph::from_bytes(&once.graph).unwrap(), codecs()).unwrap();
    let chunks = |doc: &Document| doc.get::<Chunks>().unwrap().spans.iter().map(|(_, s)| s).collect::<Vec<_>>();
    assert_eq!(chunks(&doc), chunks(&once));
    assert_eq!(doc.get::<Vectors<Chunks>>().unwrap().data, once.get::<Vectors<Chunks>>().unwrap().data);
    assert_eq!(doc.get::<Vectors<Sentences>>().unwrap().data, once.get::<Vectors<Sentences>>().unwrap().data);
    s.stop().await;
}

/// A listing names a default exactly when it lists the one embedding
/// model, while that model is loaded and unloaded beside the calls.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn a_listing_names_its_default_among_its_own_bundles() {
    let (s, mut a) = serve().await;
    a.load_bundle(load("tagger", &testdata("tiny-bert-heads-bundle"))).await.unwrap();
    a.unload_bundle(UnloadBundleRequest { name: NAME.into() }).await.unwrap();
    let done = Arc::new(AtomicBool::new(false));
    let listings: Vec<_> = (0..6)
        .map(|_| {
            let (mut a, done) = (a.clone(), Arc::clone(&done));
            tokio::spawn(async move {
                let (mut with, mut without) = (0, 0);
                while !done.load(Ordering::Relaxed) {
                    let listed = a.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
                    let names: Vec<&str> = listed.bundles.iter().map(|b| b.name.as_str()).collect();
                    let has = names.contains(&"embedder");
                    assert_eq!(listed.default_embed_model, if has { "embedder" } else { "" }, "{names:?}");
                    *(if has { &mut with } else { &mut without }) += 1;
                }
                (with, without)
            })
        })
        .collect();
    for _ in 0..40 {
        a.load_bundle(load("embedder", &tiny())).await.unwrap();
        a.unload_bundle(UnloadBundleRequest { name: "embedder".into() }).await.unwrap();
    }
    done.store(true, Ordering::Relaxed);
    for seen in listings {
        let (with, without) = seen.await.unwrap();
        assert!(with > 0 && without > 0, "{with} {without}");
    }
    s.stop().await;
}

/// A named model runs every step of the call, its vectors too.
#[tokio::test]
async fn a_call_that_names_the_tagger_gets_the_taggers_vectors() {
    let (tagger, embedder) = (testdata("tiny-bert-heads-bundle"), testdata("tiny-bert-bundle"));
    let (s, mut a) = serve_all(&[("embedder", &embedder), ("tagger", &tagger)]).await;
    s.load().await.unwrap();
    let tagger = digest(&mut a, "tagger").await;
    let named = AnalyzePipelineRequest { model: "tagger".into(), ..request("", &MIXED) };
    let done = answer(&mut a, named).await.unwrap();
    for layer in ["turbo:pos", "turbo:subwords", "turbo:embeddings<turbo:sentences>"] {
        assert_eq!(wrote(&done, layer), tagger, "{layer}");
    }
    s.stop().await;
}
