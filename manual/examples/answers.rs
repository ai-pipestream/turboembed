//! Compare the score for a passage with the answer found inside it.
use turbo_client::proto::result::{
    AnalyzeQueryRequest, OffsetMode, QueryFieldProfileProto, QueryTermFormProto, RerankAndHighlightRequest,
    RerankAndHighlightResponse, RerankCandidateInputProto, RerankHighlightMode,
    analysis_service_client::AnalysisServiceClient,
};
use turbo_manual_examples::{Answer, Settings, finish, lines::cell, named_model};

pub const SETTINGS: [&str; 4] = ["model", "qa-model", "query", "text+"];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub fn extract(text: &str, start: u32, end: u32) -> Result<String, String> {
    let points: Vec<_> = text.chars().collect();
    let span = points.get(start as usize..end as usize).filter(|s| !s.is_empty()).ok_or("invalid answer range")?;
    Ok(span.iter().collect())
}

pub fn report(request: &RerankAndHighlightRequest, reply: &RerankAndHighlightResponse) -> Answer {
    if reply.query != request.query
        || reply.offsets != OffsetMode::CodePoint as i32
        || reply.results.len() != request.candidates.len()
    {
        return Err("wrong question, offsets or number of passages".into());
    }
    let mut seen = vec![false; reply.results.len()];
    let mut out = String::new();
    for r in &reply.results {
        let i = r.input_index as usize;
        let p = request.candidates.get(i).ok_or("missing passage")?;
        if std::mem::replace(&mut seen[i], true)
            || r.doc_id != p.doc_id
            || !(0.0..=1.0).contains(&r.calibrated_probability)
        {
            return Err("invalid passage or score".into());
        }
        let reading = match (r.qa_abstained, r.highlights.as_slice()) {
            (true, []) => "abstained".to_owned(),
            (false, [h]) => {
                let span = extract(&p.text, h.span_start, h.span_end)?;
                if span != h.surface {
                    return Err("answer does not match the passage".into());
                }
                format!("{}..{}  {}", h.span_start, h.span_end, cell(&span))
            }
            _ => return Err("expected an answer or an explicit abstention".into()),
        };
        out.push_str(&format!(
            "{}  {:.5}  {}\n    {}\n",
            cell(&r.doc_id),
            r.calibrated_probability,
            reading,
            cell(&p.text)
        ));
    }
    Ok(out)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let query = settings.one("query").unwrap_or("").trim();
    let texts = settings.all("text");
    if query.is_empty()
        || query.chars().count() > 48
        || !(1..=5).contains(&texts.len())
        || texts.iter().any(|s| s.trim().is_empty() || s.chars().count() > 120)
    {
        return Err("give a question up to 48 characters and one to five passages of up to 120 each".into());
    }
    let request = RerankAndHighlightRequest {
        query: query.into(),
        rerank_model: named_model(settings, "model", |b| b.task == "TASK_RERANK").await?,
        qa_model: named_model(settings, "qa-model", |b| b.task == "TASK_EXTRACTIVE_QA").await?,
        highlight_mode: RerankHighlightMode::ExtractiveQa as i32,
        offsets: OffsetMode::CodePoint as i32,
        max_snippets_per_candidate: 1,
        highlight_top_k: texts.len() as u32,
        candidates: texts
            .iter()
            .enumerate()
            .map(|(i, text)| RerankCandidateInputProto {
                doc_id: format!("p{}", i + 1),
                text: text.to_string(),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    let mut client = AnalysisServiceClient::connect(settings.server()).await?;
    let words = client
        .analyze_query(AnalyzeQueryRequest {
            query: query.into(),
            offsets: OffsetMode::CodePoint as i32,
            field_profiles: vec![QueryFieldProfileProto {
                field: "words".into(),
                language: "en".into(),
                term_form: QueryTermFormProto::QueryTermFormFolded as i32,
                ..Default::default()
            }],
            ..Default::default()
        })
        .await?
        .into_inner();
    let field = words.fields.iter().find(|f| f.field == "words").ok_or("missing question terms")?;
    let terms = field.bm25_terms.iter().map(|t| cell(&t.term)).collect::<Vec<_>>().join(" ");
    let reply = client.rerank_and_highlight(request.clone()).await?.into_inner();
    Ok(format!("Folded words: {terms}\n{}", report(&request, &reply)?))
}
