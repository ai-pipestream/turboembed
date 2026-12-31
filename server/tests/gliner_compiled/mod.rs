//! What the served tests of a compiled GLiNER encoder share (#2922, #2923):
//! loading a sealed package on a device, and the entities it finds in a
//! document through `AnalyzeDocumentProgressive`.

use std::path::Path;

use tokio_stream::StreamExt as _;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis_layers::Entities;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::document::codecs;

use crate::common::{Analysis, load_req};

/// Two sentences. The first is longer than the longest frame a GLiNER HEF
/// has, so it takes several windows there.
pub const TEXT: &str = "Barack Obama met Angela Merkel in Berlin on 3 May 2015 to discuss the Paris climate accord, \
                        while Apple announced a new iPhone in Cupertino, Marie Curie worked in Warsaw and later in \
                        Paris, Toyota opened a plant in Kentucky in 1988, Serena Williams won the final at Wimbledon \
                        on Saturday, the Amazon flows through Peru, Colombia and Brazil, and Microsoft bought GitHub \
                        in June 2018. The cat sat on a mat and slept.";
const LABELS: [&str; 4] = ["person", "organization", "location", "date"];

/// An entity: where it starts, its words, its label and its probability.
pub type Row = (u32, String, String, f64);

/// The package on `device` with `sessions` encoder sessions, as the server
/// describes it once it is loaded.
pub async fn load(
    client: &mut Analysis,
    package: &Path,
    name: &str,
    device: Option<DeviceName>,
    max_seq: u32,
    sessions: u32,
) -> BundleCapabilities {
    let mut request = load_req(name, package.to_str().unwrap(), sessions, 0);
    (request.device_name, request.max_seq) = (device, max_seq);
    client.load_bundle(request).await.unwrap();
    let served = client.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    served.bundles.into_iter().find(|b| b.name == name).expect("the package is served")
}

/// The entities `model` finds in `text`, or the failure of the step.
pub async fn entities(
    client: &mut Analysis,
    model: &str,
    text: &str,
    token_windows: bool,
) -> Result<Vec<Row>, Box<AnalysisStepFailure>> {
    let request = AnalyzePipelineRequest {
        doc_id: "gliner-device".into(),
        text: text.into(),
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
        let words = text[starts[i] as usize..ends[i] as usize].to_owned();
        (starts[i], words, found.kinds.label(found.kind[i]).to_owned(), found.score[i])
    };
    Ok((0..found.score.len()).map(row).collect())
}
