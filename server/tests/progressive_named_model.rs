//! A progressive call names the model its steps run on: one that names
//! none is refused, whatever is served, and steps of several models run
//! in a call for each, over the graph of the one before. Real bundles, a
//! real server, a real client.

#![cfg(feature = "full")]

mod common;

use std::path::{Path, PathBuf};

use common::*;
use turbo_analysis::Document;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis_layers::{Chunks, Entities, Sentences, Subwords, Vectors};
use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::{
    AnalyzePipelineRequest, CapabilitiesRequest, DocumentGraphResponse, LayerWireStatus,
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

fn request(model: &str, profile: &str, steps: &[&str]) -> AnalyzePipelineRequest {
    AnalyzePipelineRequest {
        doc_id: "doc".into(),
        text: TEXT.into(),
        model: model.into(),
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

/// The answer of `model` to `steps` over the text.
async fn analyzed(a: &mut Analysis, model: &str, steps: &[&str]) -> DocumentGraphResponse {
    answer(a, request(model, "", steps)).await.unwrap()
}

/// `steps` of `model` over the graph of an earlier answer.
fn over(first: &DocumentGraphResponse, model: &str, steps: &[&str]) -> AnalyzePipelineRequest {
    AnalyzePipelineRequest { text: String::new(), initial_graph: first.graph.to_vec(), ..request(model, "", steps) }
}

async fn continued(
    a: &mut Analysis,
    first: &DocumentGraphResponse,
    model: &str,
    steps: &[&str],
) -> DocumentGraphResponse {
    answer(a, over(first, model, steps)).await.unwrap()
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

/// The steps before the vectors of sentences and chunks.
const CHUNKED: [&str; 6] = [
    "turbo-sentdetect:rules",
    "turbo-tokenize:uax29-untyped",
    "turbo:subwords",
    "turbo-structure:blocks",
    "turbo:structure-boundaries",
    "turbo:chunker",
];

/// Every step that runs on `model`, and each built-in profile with one,
/// is refused without it, on a server of one embedding model and on a
/// server with a model for each step.
#[tokio::test]
async fn a_call_that_names_no_model_for_its_model_steps_is_refused() {
    let (embedder, sat) = (testdata("tiny-bert-bundle"), testdata("tiny-sat-bundle"));
    let tagger = testdata("tiny-bert-heads-bundle");
    let every = [("embedder", &*embedder), ("tagger", &*tagger), ("sat", &*sat)];
    for served in [&every[..1], &every[..]] {
        let (s, mut a) = serve_all(served).await;
        s.load().await.unwrap();
        for step in [
            "turbo:subwords",
            "turbo:sentence-vectors",
            "turbo:chunk-vectors",
            "turbo:sentence-chunk-vectors",
            "turbo:subword-vectors",
            "turbo:level-vectors",
            "turbo:sparse",
            "turbo:sat",
            "turbo-tagger:pos",
            "turbo-tagger:entities",
            "turbo-tagger:heads",
        ] {
            for model in ["", "  "] {
                let why =
                    answer(&mut a, request(model, "", &["turbo-tokenize:uax29-untyped", step])).await.unwrap_err();
                assert_eq!(refusal(&why), (tonic::Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT), "{step}: {why}");
                assert_eq!(why.metadata().get("turbo-field").unwrap(), "7", "{step}: {why}");
                let says = format!("pipeline runs {step} on a model and names none; set model to a served model");
                assert!(why.message().contains(&says), "{why}");
            }
        }
        for (profile, steps) in [
            ("default-v1", "turbo:subwords, turbo:chunk-vectors"),
            ("retrieval-v1", "turbo:subwords, turbo:sparse, turbo:chunk-vectors"),
            ("annotate-v1", "turbo-tagger:heads"),
        ] {
            let why = answer(&mut a, request("", profile, &[])).await.unwrap_err();
            assert_eq!(refusal(&why), (tonic::Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT), "{profile}: {why}");
            let says = format!("profile '{profile}' runs {steps} on a model and names none");
            assert!(why.message().contains(&says), "{why}");
        }
        // Steps that run on no model need no name.
        for profile in ["", "minimal-v1"] {
            answer(&mut a, request("", profile, &[])).await.unwrap();
        }
        s.stop().await;
    }
}

/// A head step reads its own model's subwords where the graph's are the
/// embedding model's.
#[tokio::test]
async fn entities_over_the_embedding_models_subwords_are_those_of_the_tagger_alone() {
    let (tagger, embedder) = (testdata("tiny-bert-heads-bundle"), testdata("tiny-bert-bundle"));
    let (s, mut a) = serve_all(&[("tagger", &tagger), ("embedder", &embedder)]).await;
    s.load().await.unwrap();
    let (of_tagger, of_embedder) = (digest(&mut a, "tagger").await, digest(&mut a, "embedder").await);
    let first = analyzed(&mut a, "embedder", &[&CHUNKED[..3], &["turbo:sentence-vectors"]].concat()).await;
    let done = continued(&mut a, &first, "tagger", &["turbo-tagger:entities"]).await;
    assert_eq!(wrote(&done, "turbo:entities"), of_tagger);
    for layer in ["turbo:subwords", "turbo:embeddings<turbo:sentences>"] {
        assert_eq!(wrote(&done, layer), of_embedder, "{layer}");
    }
    let alone = analyzed(&mut a, "tagger", &[&CHUNKED[..2], &["turbo-tagger:entities"]].concat()).await;
    let entities = |done: &DocumentGraphResponse| {
        let doc = import(&DocumentGraph::from_bytes(&done.graph).unwrap(), codecs()).unwrap();
        doc.get::<Entities>().unwrap().spans.iter().map(|(_, s)| (s.start, s.end)).collect::<Vec<_>>()
    };
    assert_eq!(entities(&done), entities(&alone));
    s.stop().await;
}

/// The sentences of an answer.
fn sentences(done: &DocumentGraphResponse) -> Vec<String> {
    let doc = import(&DocumentGraph::from_bytes(&done.graph).unwrap(), codecs()).unwrap();
    doc.get::<Sentences>().unwrap().spans.iter().map(|(_, s)| TEXT[s.range()].to_owned()).collect()
}

/// Over a graph whose subwords another model wrote, each step reads its
/// own model's.
#[tokio::test]
async fn a_call_over_another_models_subwords_runs_on_the_model_it_names() {
    let (embedder, sat) = (testdata("tiny-bert-bundle"), testdata("tiny-sat-bundle"));
    let tagger = testdata("tiny-bert-heads-bundle");
    let (s, mut a) = serve_all(&[("tagger", &tagger), ("sat", &sat), ("embedder", &embedder)]).await;
    s.load().await.unwrap();
    let (of_tagger, of_sat) = (digest(&mut a, "tagger").await, digest(&mut a, "sat").await);
    let of_embedder = digest(&mut a, "embedder").await;

    let pieces = analyzed(&mut a, "embedder", &["turbo:subwords"]).await;
    assert_eq!(wrote(&pieces, "turbo:subwords"), of_embedder);
    let done = continued(&mut a, &pieces, "sat", &["turbo:sat"]).await;
    assert_eq!(wrote(&done, "turbo:sentences"), of_sat);
    let alone = analyzed(&mut a, "sat", &["turbo:sat"]).await;
    assert!(!sentences(&alone).is_empty());
    assert_eq!(sentences(&done), sentences(&alone));

    let tagged = analyzed(&mut a, "tagger", &[&CHUNKED[..3], &["turbo-tagger:pos"]].concat()).await;
    assert_eq!(wrote(&tagged, "turbo:subwords"), of_tagger);
    let chunked = continued(&mut a, &tagged, "embedder", &[&CHUNKED[3..], &["turbo:chunk-vectors"]].concat()).await;
    assert_eq!(wrote(&chunked, "turbo:embeddings<turbo:chunks>"), of_embedder);
    // A later call reads the subwords the one before it wrote.
    let done = continued(&mut a, &chunked, "embedder", &["turbo:sentence-vectors"]).await;
    assert_eq!(wrote(&done, "turbo:embeddings<turbo:sentences>"), of_embedder);
    // The graph holds the embedding model's where a third model's would go.
    let why = answer(&mut a, over(&chunked, "sat", &["turbo:sentence-vectors"])).await.unwrap_err();
    assert_eq!(why.code(), tonic::Code::InvalidArgument, "{why}");
    assert!(why.message().contains("initial_graph has the subwords of turboembed/tiny-bert"), "{why}");
    let doc = import(&DocumentGraph::from_bytes(&done.graph).unwrap(), codecs()).unwrap();
    assert_eq!(doc.get::<Subwords>().unwrap().model.sha256, of_tagger);
    let vectors = ["turbo:chunk-vectors", "turbo:sentence-vectors"];
    let once = analyzed(&mut a, "embedder", &[&CHUNKED[..], &vectors[..]].concat()).await;
    let once = import(&DocumentGraph::from_bytes(&once.graph).unwrap(), codecs()).unwrap();
    let chunks = |doc: &Document| doc.get::<Chunks>().unwrap().spans.iter().map(|(_, s)| s).collect::<Vec<_>>();
    assert_eq!(chunks(&doc), chunks(&once));
    assert_eq!(doc.get::<Vectors<Chunks>>().unwrap().data, once.get::<Vectors<Chunks>>().unwrap().data);
    assert_eq!(doc.get::<Vectors<Sentences>>().unwrap().data, once.get::<Vectors<Sentences>>().unwrap().data);
    s.stop().await;
}

/// The model a call names runs every step of it, the vectors too.
#[tokio::test]
async fn a_call_that_names_the_tagger_gets_the_taggers_vectors() {
    let (tagger, embedder) = (testdata("tiny-bert-heads-bundle"), testdata("tiny-bert-bundle"));
    let (s, mut a) = serve_all(&[("embedder", &embedder), ("tagger", &tagger)]).await;
    s.load().await.unwrap();
    let of_tagger = digest(&mut a, "tagger").await;
    let steps = [&CHUNKED[..3], &["turbo-tagger:pos", "turbo:sentence-vectors"]].concat();
    let done = analyzed(&mut a, "tagger", &steps).await;
    for layer in ["turbo:pos", "turbo:subwords", "turbo:embeddings<turbo:sentences>"] {
        assert_eq!(wrote(&done, layer), of_tagger, "{layer}");
    }
    s.stop().await;
}
