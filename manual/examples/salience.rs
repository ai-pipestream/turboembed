//! Read YAKE scores in the passage, or the vocabulary weights of a sparse model.
//! Name the terms the model added by guessing, and score the passage for a search.
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, ChunkBudget, LayerWireStatus, OffsetMode, SparseTermEntryProto, TypedAnnotation,
    TypedDocumentResult, TypedResultOptions,
};
use turbo_manual_examples::{
    Answer, Settings, finish,
    lines::{cell, text_of},
};

pub const SETTINGS: [&str; 5] = ["guess", "mode", "model", "query", "text+"];
pub const MODEL: &str = "opensearch-neural-sparse-encoding-v1";
/// In the pinned OpenSearch vocabulary, ID 100 groups unknown pieces.
const UNKNOWN: u32 = 100;
const WORDS: [&str; 2] = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped"];
const SPARSE: [&str; 7] = [
    "turbo-structure:blocks",
    WORDS[0],
    WORDS[1],
    "turbo:structure-boundaries",
    "turbo:subwords",
    "turbo:chunker",
    "turbo:sparse",
];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub fn source(text: &str, start: u32, end: u32) -> Result<&str, String> {
    text.get(start as usize..end as usize).filter(|s| !s.is_empty()).ok_or_else(|| "invalid source span".to_owned())
}

type Asked<T> = Result<T, Box<dyn std::error::Error>>;

async fn analyzed(server: &str, text: &str, model: &str, steps: &[&str]) -> Asked<TypedDocumentResult> {
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: text.to_owned(),
        model: model.to_owned(),
        steps: steps.iter().map(|s| (*s).to_owned()).collect(),
        typed_result: Some(TypedResultOptions { offsets: OffsetMode::Utf8 as i32, ..Default::default() }),
        chunk_budget: steps.contains(&"turbo:chunker").then(|| ChunkBudget { max_tokens: 510, ..Default::default() }),
        ..Default::default()
    };
    let mut client = AnalysisServiceClient::connect(server.to_owned()).await?;
    let mut stream = client.analyze_document_progressive(request).await?.into_inner();
    let mut done = None;
    while let Some(event) = stream.message().await? {
        if let Some(Event::Complete(answer)) = event.event {
            done = Some(answer);
        }
    }
    Ok(done.ok_or("no final answer")?.typed.ok_or("no typed document")?)
}

fn layer<'a>(doc: &'a TypedDocumentResult, id: &str) -> Result<&'a [TypedAnnotation], String> {
    doc.layers
        .iter()
        .find(|l| l.id == id && l.instance.is_empty() && l.status == LayerWireStatus::Ok as i32)
        .map(|l| l.annotations.as_slice())
        .ok_or_else(|| format!("missing or incomplete {id}"))
}

/// The terms of a text, from the heaviest down.
fn weights(doc: &TypedDocumentResult) -> Result<Vec<SparseTermEntryProto>, String> {
    let [row] = layer(doc, "turbo:sparse-terms<turbo:view>")? else { return Err("expected one document".into()) };
    let Some(Value::SparseTerms(s)) = &row.value else { return Err("expected sparse terms".into()) };
    let mut entries = s.entries.clone();
    if entries.iter().any(|e| !e.weight.is_finite() || e.weight <= 0.) {
        return Err("invalid term weight".into());
    }
    entries.sort_by(|a, b| b.weight.total_cmp(&a.weight).then(a.term_id.cmp(&b.term_id)));
    Ok(entries)
}

/// The number, start and end of each piece.
fn pieces(doc: &TypedDocumentResult) -> Result<Vec<(u32, usize, usize)>, String> {
    let read = |a: &TypedAnnotation| match (&a.value, a.spans.first()) {
        (Some(Value::Subword(s)), Some(at)) => {
            let id = u32::try_from(s.vocab_id).map_err(|_| "a piece of a word has no number".to_owned())?;
            Ok((id, at.start as usize, at.end as usize))
        }
        _ => Err("expected a piece of a word".to_owned()),
    };
    layer(doc, "turbo:subwords")?.iter().map(read).collect()
}

/// The number of each word that is one piece of the vocabulary. The words stand in one text with a space between them.
pub fn numbers(words: &[&str], pieces: &[(u32, usize, usize)]) -> Vec<Option<u32>> {
    let mut at = 0;
    words
        .iter()
        .map(|word| {
            let (start, end) = (at, at + word.len());
            at = end + 1;
            pieces.iter().find(|p| p.1 == start && p.2 == end && p.0 != UNKNOWN).map(|p| p.0)
        })
        .collect()
}

async fn keywords(server: &str, text: &str) -> Answer {
    let doc = analyzed(server, text, "", &[WORDS[0], WORDS[1], "turbo-stem:terms", "turbo-keywords:yake"]).await?;
    let mut out = String::from("YAKE, in reading order\n");
    let phrases = layer(&doc, "turbo:keywords")?;
    if phrases.is_empty() {
        out.push_str("No keywords found.\n");
    }
    for a in phrases {
        let Some(Value::Keyword(k)) = &a.value else { return Err("expected keyword".into()) };
        if !k.score.is_finite() {
            return Err("invalid keyword score".into());
        }
        out.push_str(&format!("{:.4}  {}\n", k.score, cell(&k.phrase)));
    }
    Ok(out)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let sparse = match settings.one("mode") {
        Some("sparse") => true,
        Some("keywords") | None => false,
        _ => return Err("choose keywords or sparse".into()),
    };
    let text = text_of(settings)?;
    if text.trim().is_empty() || text.chars().count() > 600 {
        return Err("use 1 to 600 characters".into());
    }
    let server = settings.server();
    if !sparse {
        if ["guess", "model", "query"].iter().any(|key| settings.one(key).is_some()) {
            return Err("the keywords use no model, guesses or search".into());
        }
        return keywords(&server, &text).await;
    }
    if settings.one("model").unwrap_or(MODEL) != MODEL {
        return Err(format!("use {MODEL}").into());
    }
    let guess = settings.one("guess").unwrap_or("").to_lowercase();
    let mut words: Vec<&str> = Vec::new();
    for word in guess.split([',', ' ']).filter(|w| !w.is_empty()) {
        if !words.contains(&word) {
            words.push(word);
        }
    }
    let query = settings.one("query").unwrap_or("").trim();
    if words.len() > 40 || guess.len() > 300 || query.chars().count() > 100 {
        return Err("use at most 40 guesses and a search of at most 100 characters".into());
    }
    let doc = analyzed(&server, &text, MODEL, &SPARSE).await?;
    if pieces(&doc)?.len() > 510 {
        return Err("use at most 510 pieces".into());
    }
    let entries = weights(&doc)?;
    let added = entries.iter().filter(|e| e.span.is_none()).count();
    let mut out = format!("{} terms, {added} added. Highest weights (up to 12)\n", entries.len());
    for e in entries.iter().take(12) {
        let word = match (e.span.as_ref(), e.occurrences.first()) {
            (None, None) => "[added]".to_owned(),
            (Some(_), Some(span)) => {
                let first = source(&text, span.start, span.end)?;
                if e.term_id == UNKNOWN { "[UNK]".to_owned() } else { cell(first) }
            }
            _ => return Err("incomplete occurrence data".into()),
        };
        out.push_str(&format!("{}  {:.4}  {}  {}\n", e.term_id, e.weight, word, e.occurrences.len()));
    }
    let find = |id: u32| entries.iter().find(|e| e.term_id == id);
    if !words.is_empty() {
        let cut = analyzed(&server, &words.join(" "), MODEL, &[WORDS[0], WORDS[1], "turbo:subwords"]).await?;
        out.push_str("Guesses\n");
        for (word, id) in words.iter().zip(numbers(&words, &pieces(&cut)?)) {
            let reading = match id.map(|id| (id, find(id))) {
                None => "not one piece of the vocabulary".to_owned(),
                Some((id, Some(e))) if e.span.is_none() => format!("{id}  {:.4}  added", e.weight),
                Some((id, Some(e))) => format!("{id}  {:.4}  in the passage", e.weight),
                Some((id, None)) => format!("{id}  no weight"),
            };
            out.push_str(&format!("{}  {reading}\n", cell(word)));
        }
    }
    if !query.is_empty() {
        let asked = weights(&analyzed(&server, query, MODEL, &SPARSE).await?)?;
        let shared = asked.iter().filter_map(|q| find(q.term_id).map(|e| (q, e))).collect::<Vec<_>>();
        // From 0.0, because the sum of no numbers at all is -0.0 and prints its sign.
        let score = shared.iter().fold(0.0, |sum, (q, e)| sum + f64::from(q.weight) * f64::from(e.weight));
        let terms = if shared.len() == 1 { "term" } else { "terms" };
        out.push_str(&format!("Search for {}: {score:.4} from {} shared {terms}\n", cell(query), shared.len()));
    }
    Ok(out)
}
