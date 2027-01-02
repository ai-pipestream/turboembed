//! Operator-defined analysis profiles from the config file (#3523): a
//! profile runs through `AnalyzeDocumentProgressive` as its step list
//! does, is listed in `Capabilities`, is checked against the loaded
//! models when the server loads them, and keeps its definition within a
//! version across a reload.

#![cfg(feature = "full")]

mod common;
#[path = "pii_policy/common.rs"]
mod pii;

use common::*;
use prost::Message as _;
use tokio_stream::StreamExt as _;
use tonic::Code;
use turbo_kserve::api::{TURBO_E_INVALID_ARGUMENT, TURBO_E_INVALID_STATE};
use turbo_kserve::config::file::parse;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig, ProfileConfig};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::*;
use turbo_kserve::{Serve, Server};

const TEXT: &str = "# Support\n\nThe printer in room 4 jams on every second page. Please send a technician today.";

/// The profile's steps: structure, sentences, tokens, terms, stopwords,
/// boundaries, subwords, chunks and the tiny bundle's chunk vectors.
const STEPS: &[&str] = &[
    "turbo-structure:blocks",
    "turbo-sentdetect:rules",
    "turbo-tokenize:uax29-untyped",
    "turbo-stem:terms",
    "turbo-stopword:bundled",
    "turbo:structure-boundaries",
    "turbo:subwords",
    "turbo:chunker",
    "turbo:chunk-vectors",
];

/// `json`'s profiles, read as the config file reads them.
fn profiles(json: &str) -> Vec<ProfileConfig> {
    parse(json.as_bytes()).unwrap().profiles
}

/// The support profile over `STEPS`, its vectors pinned to the tiny
/// bundle, at `version`.
fn support(version: &str) -> String {
    format!(
        r#"{{"profiles":[{{"name":"support-v1","version":"{version}","steps":[
            "turbo-structure:blocks","turbo-sentdetect:rules","turbo-tokenize:uax29-untyped",
            "turbo-stem:terms","turbo-stopword:bundled","turbo:structure-boundaries","turbo:subwords","turbo:chunker",
            {{"step":"turbo:chunk-vectors","model":"{NAME}"}}],
            "required_bundles":["TASK_EMBED"]}}]}}"#
    )
}

fn tiny_model() -> ModelConfig {
    ModelConfig {
        bundle: tiny().to_str().unwrap().into(),
        name: None,
        device: Device::Index(cpu()),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    }
}

/// A started server serving `models` and `profiles`, not loaded yet.
async fn start(models: Vec<ModelConfig>, profiles: Vec<ProfileConfig>) -> (Server, Analysis) {
    let admin = models.is_empty();
    let s = Server::start("127.0.0.1:0".parse().unwrap(), models, MAX, Serve { admin, profiles, ..Serve::default() })
        .await
        .unwrap();
    let c = AnalysisServiceClient::connect(format!("http://{}", s.local_addr()))
        .await
        .unwrap()
        .max_decoding_message_size(MAX);
    (s, c)
}

fn request(profile: &str, steps: &[&str], model: &str) -> AnalyzePipelineRequest {
    AnalyzePipelineRequest {
        doc_id: "ticket-1".into(),
        text: TEXT.into(),
        profile: profile.into(),
        steps: steps.iter().map(|s| s.to_string()).collect(),
        model: model.into(),
        ..Default::default()
    }
}

/// The step ids the run started with and its final graph.
async fn run(c: &mut Analysis, req: AnalyzePipelineRequest) -> (Vec<String>, DocumentGraphResponse) {
    let mut stream = c.analyze_document_progressive(req).await.unwrap().into_inner();
    let (mut started, mut complete) = (None, None);
    while let Some(ev) = stream.next().await {
        match ev.unwrap().event {
            Some(Event::Started(s)) => started = Some(s.step_ids),
            Some(Event::Complete(g)) => complete = Some(g),
            Some(Event::StepFailed(f)) => panic!("step failed: {f:?}"),
            _ => {}
        }
    }
    (started.unwrap(), complete.unwrap())
}

async fn refusal_of(c: &mut Analysis, req: AnalyzePipelineRequest) -> (Code, i32, String) {
    let e = c.analyze_document_progressive(req).await.unwrap_err();
    let (code, turbo) = refusal(&e);
    (code, turbo, e.message().to_owned())
}

#[tokio::test]
async fn a_configured_profile_runs_as_its_step_list_and_is_listed() {
    let (s, mut c) = start(vec![tiny_model()], profiles(&support("1"))).await;
    s.load().await.unwrap();

    let (by_name, from_profile) = run(&mut c, request("support-v1", &[], "")).await;
    let (by_list, from_steps) = run(&mut c, request("", STEPS, NAME)).await;
    assert_eq!(by_name, by_list);
    assert!(!from_profile.graph.is_empty());
    assert_eq!(from_profile.graph, from_steps.graph, "the same graph, byte for byte");
    assert_eq!(from_profile.layers, from_steps.layers);
    // Naming the model the profile fixes is the same request.
    let (_, named) = run(&mut c, request("support-v1", &[], NAME)).await;
    assert_eq!(named.graph, from_profile.graph);

    let caps = c.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    let names: Vec<_> = caps.profiles.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, ["default-v1", "retrieval-v1", "minimal-v1", "annotate-v1", "support-v1"]);
    let listed = caps.profiles.last().unwrap();
    assert_eq!(listed.version, "1");
    assert_eq!(listed.steps, STEPS);
    assert_eq!(listed.required_bundles, ["TASK_EMBED"]);
    let written: Vec<&str> = from_profile.layers.iter().map(|l| l.layer.as_str()).collect();
    for layer in &listed.layers {
        assert!(written.contains(&layer.as_str()), "{layer} is listed and not written: {written:?}");
    }
    assert!(listed.layers.iter().any(|l| l == "turbo:embeddings<turbo:chunks>"), "{:?}", listed.layers);

    // Every step of the profile is counted under its own id.
    let metrics = s.metrics();
    for step in STEPS {
        let line = format!("turbo_kserve_steps_total{{step=\"{step}\",outcome=\"ok\",turbo_code=\"TURBO_OK\"}}");
        assert!(metrics.contains(&line), "{line} missing");
    }
}

#[tokio::test]
async fn a_request_may_not_override_what_the_profile_fixes() {
    let other = ModelConfig { name: Some("other".into()), ..tiny_model() };
    let (s, mut c) = start(vec![tiny_model(), other], profiles(&support("1"))).await;
    s.load().await.unwrap();
    let (code, turbo, msg) = refusal_of(&mut c, request("support-v1", &[], "other")).await;
    assert_eq!((code, turbo), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT), "{msg}");
    assert!(msg.contains(&format!("profile 'support-v1' runs on model '{NAME}'")), "{msg}");
    let (_, _, unknown) = refusal_of(&mut c, request("support-v2", &[], "")).await;
    assert!(unknown.contains("or a configured profile ('support-v1')"), "{unknown}");
}

#[tokio::test]
async fn a_profile_is_refused_until_the_load_checks_it() {
    let (s, mut c) = start(vec![tiny_model()], profiles(&support("1"))).await;
    let (code, turbo, msg) = refusal_of(&mut c, request("support-v1", &[], "")).await;
    assert_eq!((code, turbo), (Code::FailedPrecondition, TURBO_E_INVALID_STATE), "{msg}");
    let caps = c.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    assert_eq!(caps.profiles.len(), 4, "only the built-in profiles before the check");
    s.load().await.unwrap();
    run(&mut c, request("support-v1", &[], "")).await;
}

#[tokio::test]
async fn the_load_refuses_a_profile_that_fails_its_check() {
    let tokens = r#""turbo-tokenize:uax29-untyped""#;
    // Whether the tiny bundle is served, the steps, more profile keys,
    // and what the refusal says.
    let cases = [
        (true, format!(r#"[{tokens},"turbo:no-such-step"]"#), "", "unknown pipeline step 'turbo:no-such-step'"),
        (true, format!(r#"[{tokens},"turbo:tokens"]"#), "", "both write turbo:tokens"),
        (
            true,
            r#"["turbo:subwords","turbo:chunk-vectors"]"#.into(),
            "",
            "profile 'p' runs turbo:subwords, turbo:chunk-vectors on a model and names none",
        ),
        (
            true,
            format!(r#"[{tokens},{{"step":"turbo:chunk-vectors","model":"absent"}}]"#),
            "",
            "no model absent is served here",
        ),
        (true, format!(r#"[{tokens}]"#), r#","required_bundles":["embed.sparse"]"#, "requires bundle 'embed.sparse'"),
        (
            true,
            format!(r#"[{tokens},{{"step":"turbo-pii:redact","policy":"absent"}}]"#),
            "",
            "policy `absent` is not a --pii-policy id",
        ),
        (true, format!(r#"[{tokens},"turbo:gliner"]"#), "", "turbo:gliner requires model"),
        (
            true,
            format!(r#"[{tokens},"turbo:extractive-qa"]"#),
            "",
            "turbo:extractive-qa requires query.qa_model to name a served TASK_EXTRACTIVE_QA model",
        ),
        (
            true,
            format!(r#"[{tokens},"turbo:rerank"]"#),
            "",
            "turbo:rerank requires query.rerank_model to name a served TASK_RERANK model",
        ),
        // A query task the profile requires and no step of it reads.
        (
            true,
            format!(r#"[{tokens}]"#),
            r#","required_bundles":["TASK_RERANK"]"#,
            "profile 'p' requires bundle 'TASK_RERANK', which is not loaded",
        ),
        (
            true,
            format!(r#"[{tokens}]"#),
            r#","required_bundles":["TASK_EXTRACTIVE_QA"]"#,
            "profile 'p' requires bundle 'TASK_EXTRACTIVE_QA', which is not loaded",
        ),
    ];
    for (tiny, steps, extra, want) in cases {
        let json = format!(r#"{{"profiles":[{{"name":"p","version":"1","steps":{steps}{extra}}}]}}"#);
        let models = if tiny { vec![tiny_model()] } else { vec![] };
        let (s, _) = start(models, profiles(&json)).await;
        let e = s.load().await.expect_err(&json);
        assert!(e.contains("profiles[0] `p`: ") && e.contains(want), "{json}\n  refused with: {e}\n  expected: {want}");
    }
}

#[tokio::test]
async fn a_reload_keeps_the_served_profiles_when_it_is_refused() {
    let (s, mut c) = start(vec![tiny_model()], profiles(&support("1"))).await;
    s.load().await.unwrap();
    let (before, _) = run(&mut c, request("support-v1", &[], "")).await;

    // The same version with other steps: refused, and version 1 still runs.
    let changed = support("1").replace(r#""turbo-stem:terms","turbo-stopword:bundled","#, "");
    let e = s.reload_profiles(profiles(&changed)).await.unwrap_err();
    assert!(e.contains("profiles[0] `support-v1`: the definition changed under version `1`"), "{e}");
    // A step the check refuses: refused, and nothing changes.
    let broken = support("2").replace("turbo:chunker", "turbo:no-such-step");
    let e = s.reload_profiles(profiles(&broken)).await.unwrap_err();
    assert!(e.contains("unknown pipeline step 'turbo:no-such-step'"), "{e}");
    assert_eq!(run(&mut c, request("support-v1", &[], "")).await.0, before);

    // A new version serves the new definition.
    let bumped = changed.replace(r#""version":"1""#, r#""version":"2""#);
    s.reload_profiles(profiles(&bumped)).await.unwrap();
    let (after, _) = run(&mut c, request("support-v1", &[], "")).await;
    assert!(!after.iter().any(|s| s == "turbo-stem:terms"), "{after:?}");
    let caps = c.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    assert_eq!(caps.profiles.last().unwrap().version, "2");
    // The same definition again is no change; an empty list serves none.
    s.reload_profiles(profiles(&bumped)).await.unwrap();
    s.reload_profiles(Vec::new()).await.unwrap();
    let (_, _, gone) = refusal_of(&mut c, request("support-v1", &[], "")).await;
    assert!(gone.contains("unknown pipeline profile 'support-v1'"), "{gone}");
}

#[tokio::test]
async fn a_profile_redacts_with_the_policy_it_fixes() {
    use pii_redaction_selection::Policy;
    let mask = pii::one(pii_rewrite_strategy::Strategy::Mask(PiiMaskStrategy::default()));
    let json = r#"{"profiles":[{"name":"masked-v1","version":"1","steps":[
        "turbo-tokenize:uax29-untyped","turbo-pii:pii",{"step":"turbo-pii:redact","policy":"test-policy"}]}]}"#;
    let serve = Serve {
        pii_policies: turbo_kserve::pii_policy::PolicyFiles(vec![mask.encode_to_vec()]),
        profiles: profiles(json),
        ..Serve::default()
    };
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![tiny_model()], MAX, serve).await.unwrap();
    s.load().await.unwrap();
    let mut c = AnalysisServiceClient::connect(format!("http://{}", s.local_addr())).await.unwrap();
    let text = "Write to jane@example.com today.";
    let output = Some(PiiOutputOptions { full_text: true, rewritten_text: true, ..Default::default() });
    let by_name = AnalyzePipelineRequest { text: text.into(), pii_output: output, ..request("masked-v1", &[], "") };
    let by_list = AnalyzePipelineRequest {
        pii_redaction: Some(PiiRedactionSelection { policy: Some(Policy::Name("test-policy".into())), dry_run: false }),
        ..AnalyzePipelineRequest {
            steps: ["turbo-tokenize:uax29-untyped", "turbo-pii:pii", "turbo-pii:redact"].map(String::from).to_vec(),
            profile: String::new(),
            ..by_name.clone()
        }
    };
    let (_, from_profile) = run(&mut c, by_name.clone()).await;
    let (_, from_steps) = run(&mut c, by_list.clone()).await;
    assert!(!from_profile.graph.is_empty());
    assert_eq!(from_profile.graph, from_steps.graph);
    assert!(from_profile.views.iter().any(|v| v.instance == "redacted"), "{:?}", from_profile.views);

    let asked = AnalyzePipelineRequest { pii_redaction: by_list.pii_redaction.clone(), ..by_name };
    let (code, turbo, msg) = refusal_of(&mut c, asked).await;
    assert_eq!((code, turbo), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT), "{msg}");
    assert!(msg.contains("fixes the turbo-pii:redact policy 'test-policy'; leave pii_redaction unset"), "{msg}");
}

#[tokio::test]
async fn a_profile_fixes_the_rerank_and_qa_models() {
    let (rerank, qa) = (make_rerank_bundle("PAIR_BERT"), make_qa_bundle());
    let served = |dir: &BundleDir, name: &str| ModelConfig {
        bundle: dir.0.to_str().unwrap().into(),
        name: Some(name.into()),
        ..tiny_model()
    };
    let chunks = r#""turbo-structure:blocks","turbo-sentdetect:rules","turbo-tokenize:uax29-untyped",
        "turbo:structure-boundaries",{"step":"turbo:subwords","model":"tiny-bert-bundle"},"turbo:chunker""#;
    // ask-v1 requires the tasks its steps run; held-v1 requires a reranker
    // and runs no step of one, which any served reranker meets.
    let json = format!(
        r#"{{"profiles":[{{"name":"ask-v1","version":"1","steps":[{chunks},
        {{"step":"turbo:rerank","model":"rerank"}},{{"step":"turbo:extractive-qa","model":"qa"}}],
        "required_bundles":["TASK_RERANK","TASK_EXTRACTIVE_QA"]}},
        {{"name":"held-v1","version":"1","steps":["turbo-tokenize:uax29-untyped"],"required_bundles":["TASK_RERANK"]}}]}}"#
    );
    let models = vec![tiny_model(), served(&rerank, "other"), served(&rerank, "rerank"), served(&qa, "qa")];
    let (s, mut c) = start(models, profiles(&json)).await;
    s.load().await.unwrap();

    let query = |rerank: &str, qa: &str| {
        Some(PipelineQuery { text: "Which page jams?".into(), rerank_model: rerank.into(), qa_model: qa.into() })
    };
    let steps = [&STEPS[..3], &STEPS[5..8], &["turbo:rerank", "turbo:extractive-qa"]].concat();
    let (by_list, from_steps) =
        run(&mut c, AnalyzePipelineRequest { query: query("rerank", "qa"), ..request("", &steps, NAME) }).await;
    let (by_name, from_profile) =
        run(&mut c, AnalyzePipelineRequest { query: query("", ""), ..request("ask-v1", &[], "") }).await;
    assert_eq!(by_name, by_list);
    assert_eq!(by_name[0], "turbo:question");
    assert_eq!(from_profile.graph, from_steps.graph, "the same graph, byte for byte");
    let caps = c.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    let ask = caps.profiles.iter().find(|p| p.name == "ask-v1").unwrap();
    for layer in ["turbo:question", "turbo:reranked<turbo:chunks>", "turbo:answers"] {
        assert!(ask.layers.iter().any(|l| l == layer), "{layer} not in {:?}", ask.layers);
    }
    assert_eq!(ask.required_bundles, ["TASK_RERANK", "TASK_EXTRACTIVE_QA"]);
    let held = caps.profiles.iter().find(|p| p.name == "held-v1").unwrap();
    assert_eq!(held.required_bundles, ["TASK_RERANK"]);
    let (steps, _) = run(&mut c, request("held-v1", &[], "")).await;
    assert_eq!(steps, ["turbo-tokenize:uax29-untyped"]);

    // The request names another reranker, or no question.
    let other = AnalyzePipelineRequest { query: query("other", ""), ..request("ask-v1", &[], "") };
    let (code, turbo, msg) = refusal_of(&mut c, other).await;
    assert_eq!((code, turbo), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT), "{msg}");
    assert!(msg.contains("field 20") && msg.contains("leave query.rerank_model empty or name 'rerank'"), "{msg}");
    let (_, _, msg) = refusal_of(&mut c, request("ask-v1", &[], "")).await;
    assert!(msg.contains("turbo:rerank requires query.text"), "{msg}");
}
