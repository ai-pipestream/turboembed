//! Create a fresh in-memory index for a single query, then delete it.
//! An error creating the index never authorizes a deletion.
use std::hash::{BuildHasher, RandomState};
use turbo_client::proto::result::{CapabilitiesRequest, analysis_service_client::AnalysisServiceClient};
use turbo_client::proto::search::{
    CreateIndexRequest, DeleteCollectionRequest, DeleteIndexRequest, FusionStrategy, IndexDocumentRequest, IndexSpec,
    JoinClause, ListCollectionsRequest, ModelIdentity, PhraseClause, QueryNode, SearchRequest, SearchResponse,
    SpaceSpec, TermClause, query_node::Clause, turbo_search_service_client::TurboSearchServiceClient,
};
use turbo_manual_examples::{Answer, Settings, finish, lines::cell};

pub const SETTINGS: [&str; 3] = ["fusion", "query", "text+"];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub fn fresh_name() -> String {
    let random = RandomState::new();
    format!("lesson-{:016x}{:016x}", random.hash_one(0), random.hash_one(1))
}

pub fn request(index_name: String, query: &str, fusion: &str) -> Result<SearchRequest, String> {
    let terms: Vec<_> = query.split_whitespace().map(str::to_lowercase).collect();
    if !(2..=5).contains(&terms.len()) || !terms.iter().all(|s| s.bytes().all(|b| b.is_ascii_lowercase())) {
        return Err("use two to five English words, letters only".into());
    }
    let fusion = match fusion {
        "score" => FusionStrategy::Score,
        "rank" => FusionStrategy::ReciprocalRank,
        _ => return Err("choose score or rank".into()),
    };
    let words = TermClause { terms: terms.clone(), top_k: 32, ..Default::default() };
    let phrase = PhraseClause { terms, slop: 0, top_k: 32 };
    let children =
        vec![QueryNode { clause: Some(Clause::Term(words)) }, QueryNode { clause: Some(Clause::Phrase(phrase)) }];
    let join = JoinClause { fusion: fusion as i32, children, rrf_k: 60.0, ..Default::default() };
    Ok(SearchRequest {
        index_name,
        query_ast: Some(QueryNode { clause: Some(Clause::Join(join)) }),
        top_k: 5,
        ..Default::default()
    })
}

pub fn scores(answer: &SearchResponse) -> Answer {
    if answer.hits.is_empty() {
        return Ok("No matching chunks.\n".into());
    }
    let mut out = String::from("words + phrase = score\n");
    for hit in &answer.hits {
        let parts = &hit.attribution.as_ref().ok_or("missing attribution")?.join_contributions;
        if parts.is_empty() || parts.keys().any(|&k| k > 1) {
            return Err("this server did not return the two-clause breakdown".into());
        }
        let words = *parts.get(&0).unwrap_or(&0.);
        let phrase = *parts.get(&1).unwrap_or(&0.);
        if !words.is_finite()
            || !phrase.is_finite()
            || !hit.score.is_finite()
            || words < 0.
            || phrase < 0.
            || (words + phrase) as f32 != hit.score
        {
            return Err("the returned parts do not explain the score".into());
        }
        out.push_str(&format!(
            "{words:.5} + {phrase:.5} = {:.5}  {}  {}\n",
            hit.score,
            cell(&hit.doc_id),
            cell(&hit.text)
        ));
    }
    Ok(out)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let texts = settings.all("text");
    if !(1..=8).contains(&texts.len()) || texts.iter().any(|s| s.trim().is_empty() || s.chars().count() > 240) {
        return Err("give one to eight documents of up to 240 characters each".into());
    }
    let index = fresh_name();
    let req = request(
        index.clone(),
        settings.one("query").ok_or("give --query")?,
        settings.one("fusion").unwrap_or("score"),
    )?;
    let mut analysis = AnalysisServiceClient::connect(settings.server()).await?;
    let caps = analysis.capabilities(CapabilitiesRequest {}).await?.into_inner();
    let b = caps
        .bundles
        .into_iter()
        .find(|b| b.task == "TASK_EMBED")
        .ok_or("load an embedding bundle for the index space")?;
    let m = b.model.ok_or("no model identity")?;
    let space = SpaceSpec {
        model: Some(ModelIdentity { id: m.id, revision: m.revision, sha256: m.sha256 }),
        dim: *b.widths.first().ok_or("no width")?,
        ..Default::default()
    };
    let spec = IndexSpec {
        index_name: index.clone(),
        collection_name: index.clone(),
        space: Some(space),
        ..Default::default()
    };
    let mut client = TurboSearchServiceClient::connect(settings.server()).await?;
    let docs: Vec<_> = texts
        .iter()
        .enumerate()
        .map(|(i, t)| IndexDocumentRequest {
            index_name: index.clone(),
            doc_id: format!("doc-{}", i + 1),
            text: t.to_string(),
            ..Default::default()
        })
        .collect();
    let in_use = client.list_collections(ListCollectionsRequest {}).await?.into_inner();
    if in_use.collections.iter().any(|c| c.collection_name == index) {
        return Err("a collection already uses that name, try again".into());
    }
    client
        .create_index(CreateIndexRequest { spec: Some(spec), ..Default::default() })
        .await
        .map_err(|e| format!("create {index}: {e}"))?;
    let result: Answer = async {
        let uploaded = client
            .index_documents(turbo_client::request_stream(docs))
            .await
            .map_err(|e| format!("upload unconfirmed, check collection {index} after the server finishes: {e}"))?
            .into_inner();
        if uploaded.index_name != index || uploaded.indexed_documents as usize != texts.len() {
            return Err("incomplete index upload".into());
        }
        let reply = client.search(req).await?.into_inner();
        if reply.resolved_index != index {
            return Err("unexpected index".into());
        }
        let count = |n, label: &str| format!("{n} {label}{}", if n == 1 { "" } else { "s" });
        let documents = count(uploaded.indexed_documents, "document");
        let chunks = count(uploaded.indexed_chunks, "chunk");
        Ok(format!("{documents}, {chunks}\n{}", scores(&reply)?))
    }
    .await;
    // Deleting an index does not remove its collection of word counts.
    let drop_index = client.delete_index(DeleteIndexRequest { index_name: index.clone() }).await;
    let cleanup: Answer = async {
        if result.is_ok()
            || client
                .list_collections(ListCollectionsRequest {})
                .await?
                .into_inner()
                .collections
                .iter()
                .any(|c| c.collection_name == index)
        {
            client.delete_collection(DeleteCollectionRequest { collection_name: index.clone() }).await?;
        }
        Ok(String::new())
    }
    .await;
    if drop_index.is_err() || cleanup.is_err() {
        return Err(format!(
            "could not confirm cleanup of {index}, check both index and collection: {:?} {:?}",
            drop_index.err(),
            cleanup.err()
        )
        .into());
    }
    Ok(format!("{}Deleted {index}.\n", result?))
}
