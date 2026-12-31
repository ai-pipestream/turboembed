//! One text, one way to find entities. The server returns the text and
//! the spans it labelled. Keep each mention, even when a name repeats.

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, CapabilitiesRequest, OffsetMode, OpenSpanSchema, TypedResultOptions,
};
use turbo_manual_examples::lines::text_of;
use turbo_manual_examples::pii::{analyzed, layer};
use turbo_manual_examples::{Answer, Settings, finish};

pub const SETTINGS: [&str; 4] = ["labels", "method", "model", "text+"];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let server = settings.server();
    let step = match settings.one("method") {
        Some("rules") => "turbo-namefind:rule-entities",
        Some("head") => "turbo-tagger:entities",
        Some("open") => "turbo:gliner",
        _ => return Err("choose --method rules, head or open".into()),
    };
    let mut steps = vec!["turbo-sentdetect:rules".to_owned(), "turbo-tokenize:uax29-untyped".to_owned()];
    let open_span = if step == "turbo:gliner" {
        let labels: Vec<_> =
            settings.one("labels").unwrap_or("").split(',').map(str::trim).map(str::to_owned).collect();
        if labels.iter().any(String::is_empty) {
            return Err("give --labels separated by commas".into());
        }
        steps.push("turbo:subwords".into());
        Some(OpenSpanSchema { labels, threshold: Some(0.5), ..Default::default() })
    } else {
        if settings.one("labels").is_some() {
            return Err("--labels needs --method open".into());
        }
        None
    };
    steps.push(step.to_owned());
    let model = if step == "turbo-namefind:rule-entities" {
        if settings.one("model").is_some() {
            return Err("rules take no model".into());
        }
        String::new()
    } else if let Some(model) = settings.one("model") {
        model.to_owned()
    } else {
        let mut client = AnalysisServiceClient::connect(server.clone()).await?;
        let served = client.capabilities(CapabilitiesRequest::default()).await?.into_inner();
        served
            .bundles
            .into_iter()
            .find(|b| b.head_steps.iter().any(|s| s == step))
            .ok_or_else(|| format!("no loaded model serves {step}"))?
            .name
    };
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: text_of(settings)?,
        model: model.clone(),
        steps,
        open_span,
        typed_result: Some(TypedResultOptions { offsets: OffsetMode::Utf8 as i32, ..Default::default() }),
        ..Default::default()
    };
    let answer = analyzed(&server, request).await?;
    let source = if model.is_empty() { step } else { &model };
    let mut out = format!("{source} (UTF-8 bytes)\n");
    let mentions = layer(&answer, "turbo:entities")?;
    if mentions.is_empty() {
        out.push_str("No mentions found.\n");
    }
    for a in mentions {
        let Some(Value::Entity(e)) = &a.value else { return Err("expected an entity".into()) };
        let (first, last) = a.spans.first().zip(a.spans.last()).ok_or("missing mention span")?;
        let (start, end) = (first.start as usize, last.end as usize);
        let words = answer.raw_text.get(start..end).ok_or("invalid mention span")?;
        out.push_str(&format!("{start}..{end}  {}  {words}\n", e.kind));
    }
    Ok(out)
}
