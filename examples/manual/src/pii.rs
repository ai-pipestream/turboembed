//! What the `checks` and `pii` examples read from an answer about PII:
//! the pieces that were found, with their places and how the server knows
//! them. An answer does not repeat the values, so a program takes them
//! from the text that it sent.

use std::error::Error;
use std::ops::Range;

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::pii_kind_ref::Kind;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, PiiConfidenceTier, PiiKindId, PiiKindRef, TypedAnnotation, TypedDocumentResult,
};

/// The step that finds PII. It is a set of rules and needs no model.
pub const FIND: &str = "turbo-pii:pii";

/// One piece of PII.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found {
    /// Its bytes in the text.
    pub place: Range<usize>,
    pub kind: String,
    /// How the server knows it: by its format alone, by a label next to it, by its check digit, or by both.
    pub known_by: PiiConfidenceTier,
}

/// The final answer to one request.
pub async fn analyzed(server: &str, request: AnalyzePipelineRequest) -> Result<TypedDocumentResult, Box<dyn Error>> {
    let mut client = AnalysisServiceClient::connect(server.to_owned()).await?;
    let mut stream = client.analyze_document_progressive(request).await?.into_inner();
    let mut complete = None;
    while let Some(event) = stream.message().await? {
        if let Some(Event::Complete(answer)) = event.event {
            complete = Some(answer);
        }
    }
    let answer = complete.ok_or("the stream ended without its final answer")?;
    Ok(answer.typed.ok_or("the answer has no typed result")?)
}

/// What the layer `id` of an answer holds.
pub fn layer<'a>(typed: &'a TypedDocumentResult, id: &str) -> Result<&'a [TypedAnnotation], String> {
    let layer = typed.layers.iter().find(|layer| layer.id == id);
    layer.map(|layer| layer.annotations.as_slice()).ok_or_else(|| format!("the answer has no {id} layer"))
}

/// The PII of an answer, in the order of the text.
pub fn found(typed: &TypedDocumentResult) -> Result<Vec<Found>, String> {
    let one = |a: &TypedAnnotation| {
        let Some(Value::Pii(pii)) = &a.value else { return Err("a finding is no PII".to_owned()) };
        let place = a.spans.first().zip(a.spans.last()).map(|(first, last)| first.start as usize..last.end as usize);
        let place = place.ok_or("a finding has no place in the text")?;
        Ok(Found { place, kind: name(pii.kind_ref.as_ref()), known_by: pii.confidence() })
    };
    layer(typed, "turbo:pii")?.iter().map(one).collect()
}

/// The name of a kind, as docs/pii.md writes it: `street-address`.
pub fn name(kind: Option<&PiiKindRef>) -> String {
    let Some(Kind::Builtin(id)) = kind.and_then(|kind| kind.kind.as_ref()) else { return "custom".to_owned() };
    let id = PiiKindId::try_from(*id).unwrap_or_default();
    id.as_str_name().trim_start_matches("PII_KIND_ID_").to_lowercase().replace('_', "-")
}
