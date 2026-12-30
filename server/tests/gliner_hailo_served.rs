//! A sealed GLiNER package served on a Hailo (#2923): what Capabilities says
//! of it, and the entities of a sentence longer than the HEF's window beside
//! the CPU's. GLINER_PACKAGE names a package with a HEF for the device
//! TURBO_TEST_DEVICE names (docs/hailo.md). Ignored: it needs the chip and
//! the checkpoint.
//!
//! ```sh
//! GLINER_PACKAGE=<package> TURBO_TEST_DEVICE=hailo cargo test --release -p turbo-kserve \
//!     --features hailo --test gliner_hailo_served -- --ignored --nocapture
//! ```

#![cfg(feature = "full")]

mod common;

use std::path::{Path, PathBuf};

use common::{Analysis, cpu_name, load_req, serve};
use tokio_stream::StreamExt as _;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis_layers::Entities;
use turbo_kserve::api::TURBO_E_CAPACITY;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::document::codecs;

/// Two sentences. The first is longer than the longest frame a GLiNER HEF
/// has, so it takes several windows.
const TEXT: &str = "Barack Obama met Angela Merkel in Berlin on 3 May 2015 to discuss the Paris climate accord, while \
                    Apple announced a new iPhone in Cupertino, Marie Curie worked in Warsaw and later in Paris, \
                    Toyota opened a plant in Kentucky in 1988, Serena Williams won the final at Wimbledon on \
                    Saturday, the Amazon flows through Peru, Colombia and Brazil, and Microsoft bought GitHub in \
                    June 2018. The cat sat on a mat and slept.";
const LABELS: [&str; 4] = ["person", "organization", "location", "date"];

/// The CPU's probability from which the Hailo must find an entity too.
const SURE: f64 = 0.8;

/// The package on `device`, as the server describes it once it is loaded.
async fn load(
    client: &mut Analysis,
    package: &Path,
    name: &str,
    device: Option<DeviceName>,
    max_seq: u32,
) -> BundleCapabilities {
    let mut request = load_req(name, package.to_str().unwrap(), 1, 0);
    (request.device_name, request.max_seq) = (device, max_seq);
    client.load_bundle(request).await.unwrap();
    let served = client.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    served.bundles.into_iter().find(|b| b.name == name).expect("the package is served")
}

/// The entities `model` finds in TEXT, each with its words, label and
/// probability, or the failure of the step.
async fn entities(
    client: &mut Analysis,
    model: &str,
    token_windows: bool,
) -> Result<Vec<(String, String, f64)>, Box<AnalysisStepFailure>> {
    let request = AnalyzePipelineRequest {
        doc_id: "gliner-hailo".into(),
        text: TEXT.into(),
        model: model.into(),
        steps: ["turbo-sentdetect:rules", "turbo-tokenize:gliner-words", "turbo:gliner"].map(String::from).to_vec(),
        open_span: Some(OpenSpanSchema {
            labels: LABELS.map(String::from).to_vec(),
            token_windows,
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut stream = client.analyze_document_progressive(request).await.unwrap().into_inner();
    let mut graph = None;
    while let Some(event) = stream.next().await {
        match event.unwrap().event {
            Some(Event::StepFailed(f)) => return Err(Box::new(f)),
            Some(Event::Complete(done)) => graph = Some(done.graph),
            _ => {}
        }
    }
    let graph = DocumentGraph::from_bytes(&graph.expect("a complete graph")).unwrap();
    let doc = import(&graph, codecs()).unwrap();
    let found = doc.get::<Entities>().expect("the entities layer");
    let (starts, ends) = found.spans.columns();
    let row = |i: usize| {
        let words = TEXT[starts[i] as usize..ends[i] as usize].to_owned();
        (words, found.kinds.label(found.kind[i]).to_owned(), found.score[i])
    };
    Ok((0..found.score.len()).map(row).collect())
}

#[tokio::test]
#[ignore = "needs a Hailo and GLINER_PACKAGE; see docs/hailo.md"]
async fn a_package_is_served_on_the_hailo() {
    let named = std::env::var("TURBO_TEST_DEVICE").unwrap_or_default();
    turbo_pins::check_test_device(Some(&named), Some("hailo")).unwrap();
    let package = std::env::var("GLINER_PACKAGE").expect("GLINER_PACKAGE names a sealed package with a HEF");
    let package = turbo_pins::require(PathBuf::from(package));
    let (server, mut client) = serve().await;

    let hailo = DeviceName { backend: DeviceBackend::Hailo as i32, ordinal: 0 };
    let on = load(&mut client, &package, "hailo", Some(hailo), 0).await;
    let run = on.execution.expect("the placement");
    println!("{:?} on {} at {} tokens, {:?}", on.model, run.device_name, on.context_limit, run.parts);
    assert_eq!((run.backend(), run.compute_dtype()), (DeviceBackend::Hailo, Dtype::I8));
    let bundle = turbo::bundle::Bundle::open(&package.join("encoder-bundle")).unwrap();
    let mut hefs = bundle.manifest.artifacts.iter().filter(|a| a.backends.iter().any(|b| b == "hailo"));
    assert!(hefs.any(|a| a.fixed_seq == on.context_limit), "the frame of the package's HEF");
    // The recurrent layers and the heads have no HEF.
    let parts = run.parts.expect("the placement of each part");
    assert_eq!((parts.encoder, parts.recurrent, parts.heads), (Some(hailo), cpu_name(), cpu_name()));

    // A sentence over the frame is refused, unless the call lets windows
    // split it.
    let refused = entities(&mut client, "hailo", false).await.expect_err("a sentence over the frame");
    assert_eq!(refused.failure.as_ref().unwrap().turbo_code, TURBO_E_CAPACITY, "{refused:?}");
    let got = entities(&mut client, "hailo", true).await.unwrap();
    load(&mut client, &package, "cpu", cpu_name(), on.context_limit).await;
    let want = entities(&mut client, "cpu", true).await.unwrap();
    let find = |rows: &[(String, String, f64)], r: &(String, String, f64)| {
        rows.iter().find(|x| (&x.0, &x.1) == (&r.0, &r.1)).map(|x| x.2)
    };
    for r in &want {
        let near = find(&got, r);
        println!("  {:?} {} {:.3}, hailo {near:.3?}", r.0, r.1, r.2);
        assert!(near.is_some() || r.2 < SURE, "{r:?} is not on the Hailo");
    }
    let extra: Vec<_> = got.iter().filter(|r| find(&want, r).is_none()).collect();
    println!("  on the Hailo alone: {extra:?}");
    assert!(want.iter().any(|r| r.2 >= SURE) && extra.iter().all(|r| r.2 < SURE), "{extra:?}");
    server.stop().await;
}
