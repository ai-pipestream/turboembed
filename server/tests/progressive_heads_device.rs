//! The bundle head steps of `AnalyzeDocumentProgressive` share one
//! encoder (`HeadGroup`), and every word-BiLSTM adapter among their heads
//! runs where that encoder's session runs (#2610): on the device
//! TURBO_TEST_DEVICE names (`cpu`, `levelzero`, `cuda`, `metal`; the CPU
//! when it is not set), each layer written as the group on the CPU writes
//! it. With TURBO_TEST_REQUIRE_CUDA, TURBO_TEST_REQUIRE_LEVELZERO or
//! TURBO_TEST_REQUIRE_METAL set, the test fails unless it runs there. The
//! backend is a feature of the server: run with `--features <backend>`.

#![cfg(feature = "full")]

use crate::common;
use crate::progressive_heads_bundle as bundle;

use std::path::Path;
use std::sync::Arc;

use bundle::*;
use common::*;
use turbo::device::Device;
use turbo_analysis::{Analyzer, Document};
use turbo_analysis_embed::{Device as EncoderDevice, EncoderOptions};
use turbo_analysis_layers::{Dependencies, Entities, Lemmas, PosTags, Tokens};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, Device as ServedDevice, ModelConfig};
use turbo_kserve::progressive::heads::{GroupStep, HeadGroup, HeadStep};
use turbo_kserve::{Serve, Server};
use turbo_sentdetect::RuleSentenceDetector;
use turbo_tokenize::uax29::UntypedWordTokenizer;

const STEPS: [HeadStep; 4] = [HeadStep::Pos, HeadStep::Entities, HeadStep::Dependencies, HeadStep::Lemmas];

fn required() -> Option<&'static str> {
    turbo_pins::device_required(&["cuda", "levelzero", "metal"])
}

fn device_options() -> EncoderOptions {
    let named = std::env::var("TURBO_TEST_DEVICE").ok();
    turbo_pins::check_test_device(named.as_deref(), required()).unwrap_or_else(|e| panic!("{e}"));
    let device = match named.as_deref() {
        None | Some("cpu") => EncoderDevice::Index(cpu()),
        Some(d) => EncoderDevice::Backend(d.to_owned()),
    };
    EncoderOptions { device, ..EncoderOptions::default() }
}

fn expected(backend: &str) -> Device {
    match backend {
        "cuda" => Device::Cuda(0),
        "levelzero" => Device::LevelZero(0),
        "metal" => Device::Metal(0),
        _ => Device::Cpu,
    }
}

/// Every head of the bundle with a stacked BiLSTM adapter, the lemmatizer's
/// POS input among them.
fn adapted(dir_name: &str) -> turbo_scratch::Scratch {
    bundle(dir_name, |m| {
        for h in m["heads"].as_array_mut().unwrap() {
            h["adapter"] = serde_json::json!({"bilstm": {"hidden": 4, "layers": 2}});
        }
    })
}

fn annotate(group: &Arc<HeadGroup>) -> Document {
    let analyzer = Analyzer::builder()
        .add(RuleSentenceDetector::new("en"))
        .add(UntypedWordTokenizer::default())
        .add(GroupStep::<PosTags>::new(group.clone()))
        .add(GroupStep::<Entities>::new(group.clone()))
        .add(GroupStep::<Dependencies<Tokens>>::new(group.clone()))
        .add(GroupStep::<Lemmas>::new(group.clone()))
        .build()
        .unwrap();
    let text = format!("{TEXT} Ann slept . {TEXT}");
    let mut docs = vec![Document::new(text)];
    for r in analyzer.run(&mut docs) {
        r.unwrap();
    }
    docs.pop().unwrap()
}

fn open(dir: &Path, o: &EncoderOptions) -> Arc<HeadGroup> {
    HeadGroup::open(dir, &STEPS, o).unwrap()
}

#[test]
fn every_group_head_adapter_runs_on_the_group_encoder_device() {
    let dir = adapted("device-group");
    let o = device_options();
    let group = open(&dir, &o);
    let backend = group.execution().backend.clone();
    if let Some(b) = required() {
        assert_eq!(backend, b, "the group's encoder runs on the backend required");
    }
    let want = expected(&backend);
    let devices = group.lstm_devices();
    assert_eq!(devices.len(), STEPS.len());
    for (step, device) in devices {
        assert_eq!(device, Some(want), "{step:?} adapter on {backend}");
    }

    let cpu_group = open(&dir, &EncoderOptions { device: EncoderDevice::Index(cpu()), ..EncoderOptions::default() });
    let (d, c) = (annotate(&group), annotate(&cpu_group));
    assert_eq!(d.get::<PosTags>().unwrap().tags, c.get::<PosTags>().unwrap().tags, "pos on {backend}");
    let spans = |doc: &Document| {
        let e = doc.get::<Entities>().unwrap();
        (e.tokens.clone(), e.kind.clone())
    };
    assert_eq!(spans(&d), spans(&c), "entities on {backend}");
    let deps = |doc: &Document| {
        let t = doc.get::<Dependencies<Tokens>>().unwrap();
        (t.head.clone(), t.relation.clone())
    };
    assert_eq!(deps(&d), deps(&c), "dependencies on {backend}");
    let lemmas = |doc: &Document| doc.get::<Lemmas>().unwrap().lemma.iter().map(str::to_owned).collect::<Vec<_>>();
    assert_eq!(lemmas(&d), lemmas(&c), "lemmas on {backend}");
}

/// The served path: the head group a progressive call decodes with comes
/// from the model's progressive cache, which opens and keeps each head on
/// its own. Every adapter it holds runs where the group opened on the same
/// device runs it, on the first call and on a warm one that reuses the
/// cached heads beside a step opened later.
#[tokio::test]
async fn every_cached_head_adapter_runs_on_the_served_encoder_device() {
    let dir = adapted("device-served");
    let o = device_options();
    let want = expected(&open(&dir, &o).execution().backend);
    let device = match std::env::var("TURBO_TEST_DEVICE").ok().as_deref() {
        None | Some("cpu") => ServedDevice::Index(cpu()),
        Some(_) => ServedDevice::Select,
    };
    let cfg = ModelConfig {
        bundle: dir.to_str().unwrap().to_owned(),
        name: Some("served-heads".into()),
        device,
        precision: 0,
        max_batch: 8,
        max_seq: 64,
        sessions: 1,
    };
    let server = Server::start("127.0.0.1:0".parse().unwrap(), vec![cfg], DEFAULT_MAX_MESSAGE_BYTES, Serve::default())
        .await
        .unwrap();
    server.load().await.unwrap();
    let first = server.progressive_lstm_devices("served-heads", &STEPS[..2]).unwrap();
    let warm = server.progressive_lstm_devices("served-heads", &STEPS).unwrap();
    assert_eq!(warm.len(), STEPS.len());
    for (step, device) in first.into_iter().chain(warm) {
        assert_eq!(device, Some(want), "{step:?} cached adapter");
    }
    server.stop().await;
}
