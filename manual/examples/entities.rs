//! One text, one way to find entities, or all three one after another. The
//! server returns the text and the spans it labelled. Keep each mention, even
//! when a name repeats.

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, CapabilitiesRequest, OffsetMode, OpenSpanSchema, TypedResultOptions,
};
use turbo_manual_examples::lines::text_of;
use turbo_manual_examples::pii::{analyzed, layer};
use turbo_manual_examples::{Answer, Settings, finish};

pub const SETTINGS: [&str; 4] = ["labels", "method", "model", "text+"];

const RULES: &str = "turbo-namefind:rule-entities";
const HEAD: &str = "turbo-tagger:entities";
const OPEN: &str = "turbo:gliner";

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let ways: &[&str] = match settings.one("method") {
        Some("rules") => &[RULES],
        Some("head") => &[HEAD],
        Some("open") => &[OPEN],
        Some("all") => &[RULES, HEAD, OPEN],
        _ => return Err("choose --method rules, head, open or all".into()),
    };
    let labels: Vec<_> = settings.one("labels").unwrap_or("").split(',').map(|l| l.trim().to_owned()).collect();
    if !ways.contains(&OPEN) && settings.one("labels").is_some() {
        return Err("--labels needs --method open or all".into());
    }
    if ways.contains(&OPEN) && labels.iter().any(String::is_empty) {
        return Err("give --labels separated by commas".into());
    }
    if ways != [HEAD] && ways != [OPEN] && settings.one("model").is_some() {
        return Err("--model needs --method head or open".into());
    }
    let (server, text) = (settings.server(), text_of(settings)?);
    let mut parts = Vec::new();
    for step in ways {
        let model = match settings.one("model") {
            Some(model) => Some(model.to_owned()),
            None if *step == RULES => Some(String::new()),
            None => serving(&server, step).await?,
        };
        parts.push(match model {
            Some(model) => found(&server, step, model, &text, &labels).await?,
            None if ways.len() > 1 => format!("{step}\nNo loaded model serves it.\n"),
            None => return Err(format!("no loaded model serves {step}").into()),
        });
    }
    Ok(parts.join("\n"))
}

/// The first loaded model with this step.
async fn serving(server: &str, step: &str) -> Result<Option<String>, Box<dyn std::error::Error>> {
    let mut client = AnalysisServiceClient::connect(server.to_owned()).await?;
    let served = client.capabilities(CapabilitiesRequest::default()).await?.into_inner();
    Ok(served.bundles.into_iter().find(|b| b.head_steps.iter().any(|s| s == step)).map(|b| b.name))
}

/// What one step found in the text, a line for each mention.
async fn found(server: &str, step: &str, model: String, text: &str, labels: &[String]) -> Answer {
    let mut steps = vec!["turbo-sentdetect:rules".to_owned(), "turbo-tokenize:uax29-untyped".to_owned()];
    let open_span = (step == OPEN).then(|| {
        steps.push("turbo:subwords".into());
        OpenSpanSchema { labels: labels.to_vec(), threshold: Some(0.5), ..Default::default() }
    });
    steps.push(step.to_owned());
    let mut out = format!("{} (UTF-8 bytes)\n", if model.is_empty() { step } else { &model });
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: text.to_owned(),
        model,
        steps,
        open_span,
        typed_result: Some(TypedResultOptions { offsets: OffsetMode::Utf8 as i32, ..Default::default() }),
        ..Default::default()
    };
    let answer = analyzed(server, request).await?;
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
