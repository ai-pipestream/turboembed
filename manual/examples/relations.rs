//! Ask one model for names and another for relations between mentions.
//! Read the arrows by index from the typed graph.
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, InspectDocumentGraphRequest, LayerWireStatus, OpenRelationLabel, OpenRelationSchema,
    OpenSpanSchema, TypedDocumentResult,
};
use turbo_manual_examples::{
    Answer, Settings, finish,
    lines::{cell, text_of},
};

pub const SETTINGS: [&str; 4] = ["labels", "model", "relation-model", "text+"];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub fn schema(labels: &str) -> Result<OpenRelationSchema, String> {
    let names: Vec<_> = labels.split(',').map(str::trim).collect();
    if names.len() > 4 || names.iter().any(|s| s.is_empty()) {
        return Err("give one to four relation labels separated by commas".into());
    }
    let labels = names.into_iter().map(|name| OpenRelationLabel { name: name.into(), ..Default::default() }).collect();
    Ok(OpenRelationSchema { labels, threshold: Some(0.5), within_sentence: true })
}

pub fn request(settings: &Settings) -> Result<AnalyzePipelineRequest, String> {
    settings.only(&SETTINGS)?;
    let text = text_of(settings)?;
    if text.trim().is_empty() {
        return Err("give a sentence with --text".into());
    }
    Ok(AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text,
        model: settings.one("model").ok_or("give the entity model with --model")?.into(),
        relation_model: settings.one("relation-model").ok_or("give --relation-model")?.into(),
        steps: [
            "turbo-sentdetect:rules",
            "turbo-tokenize:uax29-untyped",
            "turbo:subwords",
            "turbo:gliner",
            "turbo:zero-shot-relations",
        ]
        .map(str::to_owned)
        .into(),
        open_span: Some(OpenSpanSchema {
            labels: ["person", "organization", "location"].map(str::to_owned).into(),
            threshold: Some(0.5),
            ..Default::default()
        }),
        relations: Some(schema(settings.one("labels").ok_or("give --labels")?)?),
        ..Default::default()
    })
}

pub fn report(doc: &TypedDocumentResult) -> Answer {
    let layer = |id: &str| {
        doc.layers
            .iter()
            .find(|l| l.id == id && l.instance.is_empty() && l.status == LayerWireStatus::Ok as i32)
            .ok_or_else(|| format!("missing or incomplete {id} layer"))
    };
    let names = layer("turbo:entities")?;
    let relations = layer("turbo:relations")?;
    let m = names.annotations.len();
    let r = relations.annotations.len();
    let mut out =
        format!("{m} mention{}, {r} relation{}\n", if m == 1 { "" } else { "s" }, if r == 1 { "" } else { "s" });
    let mut words = Vec::new();
    for (i, a) in names.annotations.iter().enumerate() {
        let Some(Value::Entity(e)) = &a.value else { return Err("expected a mention".into()) };
        let (first, last) = a.spans.first().zip(a.spans.last()).ok_or("missing mention span")?;
        let text = doc.raw_text.get(first.start as usize..last.end as usize).ok_or("invalid mention span")?;
        words.push(cell(text));
        out.push_str(&format!("[{i}] {}  {}\n", cell(&e.kind), words[i]));
    }
    // The bound is one past the last referenced mention. Some names have no arrow.
    let bound = relations
        .indexes_layer
        .iter()
        .find(|l| l.layer == names.id && l.instance == names.instance)
        .map(|l| l.bound as usize)
        .unwrap_or_default();
    if bound > words.len() {
        return Err("the relations do not index these mentions".into());
    }
    for a in &relations.annotations {
        let Some(Value::Relation(r)) = &a.value else { return Err("expected a relation".into()) };
        let (i, j) = (r.subject_entity, r.object_entity);
        if i.max(j) as usize >= bound {
            return Err("relation outside its declared mention range".into());
        }
        let subject = words.get(i as usize).ok_or("missing subject")?;
        let object = words.get(j as usize).ok_or("missing object")?;
        let score = a.probability.map(|p| format!("{p:.3}")).unwrap_or_else(|| "unreported".into());
        out.push_str(&format!("[{i}] {subject} -> {} -> [{j}] {object}  score {score}\n", cell(&r.kind)));
    }
    Ok(out)
}

pub async fn run(settings: &Settings) -> Answer {
    let request = request(settings)?;
    let mut client = AnalysisServiceClient::connect(settings.server()).await?;
    let mut stream = client.analyze_document_progressive(request).await?.into_inner();
    let mut graph = None;
    while let Some(event) = stream.message().await? {
        match event.event {
            Some(Event::Complete(answer)) => graph = Some(answer.graph),
            Some(Event::StepFailed(failure)) => return Err(format!("step {} failed", failure.step_id).into()),
            _ => {}
        }
    }
    let doc = client
        .inspect_document_graph(InspectDocumentGraphRequest {
            doc_id: "lesson".into(),
            graph: graph.ok_or("no final graph")?.to_vec(),
            ..Default::default()
        })
        .await?
        .into_inner();
    report(&doc)
}
