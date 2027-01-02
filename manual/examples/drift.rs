//! Learn terms, use them as the fixed baseline of a fresh collection,
//! and check each streamed report against the indexing reply.
use std::hash::{BuildHasher, RandomState};
use std::time::Duration;
use turbo_client::proto::result::{CapabilitiesRequest, analysis_service_client::AnalysisServiceClient};
use turbo_client::proto::search::{
    CreateIndexRequest, DeleteCollectionRequest, DeleteIndexRequest, IndexDocumentRequest, IndexSpec,
    ListCollectionsRequest, ModelIdentity, SetCollectionRequest, SpaceSpec, WatchCollectionRequest,
    turbo_search_service_client::TurboSearchServiceClient,
};
use turbo_client::proto::vocabulary::{
    DeleteVocabularyArtifactRequest, DownloadVocabularyRequest, LearnVocabularyDocument, LearnVocabularyHeader,
    LearnVocabularyRequest, ListDictionaryFormatsRequest, ListVocabulariesRequest, learn_vocabulary_request::Frame,
    turbo_vocabulary_service_client::TurboVocabularyServiceClient, vocabulary_artifact_chunk,
};
use turbo_client::request_stream;
use turbo_manual_examples::{Answer, Settings, default_embed_bundle, finish, lines::cell};

pub const SETTINGS: [&str; 2] = ["seed+", "text+"];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

// The store hashes the complete TSV including its language tag. Give this
// run a private subtag so two readers of the same sample get separate files.
pub fn names() -> (String, String) {
    let random = RandomState::new();
    let bits = format!("{:016x}{:016x}", random.hash_one(0), random.hash_one(1));
    let language = format!("en-x-{}-{}-{}-{}", &bits[..8], &bits[8..16], &bits[16..24], &bits[24..]);
    (format!("drift-{bits}"), language)
}

pub fn terms(tsv: &str, count: u64) -> Result<Vec<String>, String> {
    let words: Vec<_> = tsv
        .lines()
        .skip(3)
        .filter_map(|line| {
            let (word, rest) = line.split_once('\t')?;
            (rest.starts_with("term\t") && !word.is_empty() && word.bytes().all(|b| b.is_ascii_lowercase()))
                .then(|| word.to_owned())
        })
        .collect();
    if words.is_empty() || words.len() as u64 != count {
        return Err("incomplete vocabulary".into());
    }
    Ok(words)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let seed = settings.all("seed");
    let texts = settings.all("text");
    for batch in [&seed, &texts] {
        if !(1..=5).contains(&batch.len())
            || batch.iter().any(|s| {
                s.trim().is_empty() || s.len() > 80 || !s.bytes().all(|b| b.is_ascii_alphabetic() || b == b' ')
            })
        {
            return Err("use one to five lines of up to 80 English letters and spaces in each box".into());
        }
    }
    let mut voc = TurboVocabularyServiceClient::connect(settings.server()).await?;
    let limits = voc
        .list_dictionary_formats(ListDictionaryFormatsRequest {})
        .await?
        .into_inner()
        .limits
        .ok_or("no store information")?;
    if !limits.admin || !limits.store {
        return Err("use an isolated local server with --admin and --vocabulary-dir".into());
    }
    let mut analysis = AnalysisServiceClient::connect(settings.server()).await?;
    let caps = analysis.capabilities(CapabilitiesRequest {}).await?.into_inner();
    let model = default_embed_bundle(caps).map_err(|why| format!("the server {why}"))?;
    let m = model.model.ok_or("missing model identity")?;
    let space = SpaceSpec {
        model: Some(ModelIdentity { id: m.id, revision: m.revision, sha256: m.sha256 }),
        dim: *model.widths.first().ok_or("missing width")?,
        ..Default::default()
    };
    let mut search = TurboSearchServiceClient::connect(settings.server()).await?;
    let (name, language) = names();
    if search
        .list_collections(ListCollectionsRequest {})
        .await?
        .into_inner()
        .collections
        .iter()
        .any(|c| c.collection_name == name)
    {
        return Err("collection name already in use".into());
    }
    let existing = voc.list_vocabularies(ListVocabulariesRequest {}).await?.into_inner().vocabularies;
    let header = LearnVocabularyHeader { language: language.clone(), lowercase: true, ..Default::default() };
    let frames = std::iter::once(Frame::Header(header))
        .chain(seed.iter().map(|s| Frame::Document(LearnVocabularyDocument { text: s.to_string() })))
        .map(|f| LearnVocabularyRequest { frame: Some(f) })
        .collect::<Vec<_>>();
    let v = voc
        .learn_vocabulary(request_stream(frames))
        .await
        .map_err(|e| format!("check vocabulary with language {language}: {e}"))?
        .into_inner();
    if v.language != language || v.artifact_id.is_empty() || existing.iter().any(|a| a.artifact_id == v.artifact_id) {
        return Err("could not confirm a fresh vocabulary, left it alone".into());
    }
    let mut index = false;
    let mut collection = false;
    let result: Answer = async {
        let listed = voc.list_vocabularies(ListVocabulariesRequest {}).await?.into_inner();
        if !listed.vocabularies.contains(&v) {
            return Err("stored vocabulary missing".into());
        }
        let mut download = voc
            .download_vocabulary(DownloadVocabularyRequest { artifact_id: v.artifact_id.clone() })
            .await?
            .into_inner();
        if download.message().await?.and_then(|c| c.frame)
            != Some(vocabulary_artifact_chunk::Frame::Vocabulary(v.clone()))
        {
            return Err("wrong vocabulary".into());
        }
        let mut bytes = Vec::new();
        while let Some(frame) = download.message().await? {
            let Some(vocabulary_artifact_chunk::Frame::Data(data)) = frame.frame else {
                return Err("unexpected vocabulary frame".into());
            };
            if bytes.len() + data.len() > 65536 {
                return Err("unexpected vocabulary size".into());
            }
            bytes.extend(data);
        }
        let baseline_terms = terms(std::str::from_utf8(&bytes)?, v.term_count)?;
        let mut out = format!("Baseline: {}\n", baseline_terms.join(", "));
        let spec = IndexSpec {
            index_name: name.clone(),
            collection_name: name.clone(),
            space: Some(space),
            ..Default::default()
        };
        search.create_index(CreateIndexRequest { spec: Some(spec), ..Default::default() }).await?;
        index = true;
        search
            .set_collection(SetCollectionRequest {
                collection_name: name.clone(),
                baseline_terms,
                oov_alert_threshold: 0.0,
            })
            .await?;
        collection = true;
        let mut watch = search
            .watch_collection(WatchCollectionRequest { collection_name: name.clone(), min_oov_ratio: 0.0 })
            .await?
            .into_inner();
        for (i, text) in texts.iter().enumerate() {
            let doc = IndexDocumentRequest {
                index_name: name.clone(),
                doc_id: format!("doc-{}", i + 1),
                text: text.to_string(),
                ..Default::default()
            };
            let indexed = search.index_documents(request_stream([doc])).await?.into_inner();
            let event =
                tokio::time::timeout(Duration::from_secs(10), watch.message()).await??.ok_or("watch ended early")?;
            let r = event.report.ok_or("missing drift report")?;
            if event.collection_name != name
                || event.source_index != name
                || indexed.indexed_documents != 1
                || indexed.drift.as_ref() != Some(&r)
            {
                return Err("the report does not match the upload".into());
            }
            let outside = if r.new_terms.is_empty() { "(none)".into() } else { r.new_terms.join(", ") };
            out.push_str(&format!("{}  {:.1}%  {}  {}\n", i + 1, 100.0 * r.oov_ratio, cell(&outside), cell(text)));
        }
        Ok(out)
    }
    .await;
    let mut failed = Vec::new();
    if index && search.delete_index(DeleteIndexRequest { index_name: name.clone() }).await.is_err() {
        failed.push("index");
    }
    if collection && search.delete_collection(DeleteCollectionRequest { collection_name: name.clone() }).await.is_err()
    {
        failed.push("collection");
    }
    if voc
        .delete_vocabulary_artifact(DeleteVocabularyArtifactRequest { artifact_id: v.artifact_id.clone() })
        .await
        .is_err()
    {
        failed.push("vocabulary");
    }
    if !failed.is_empty() {
        return Err(format!("check {} for {name} and {}", failed.join(", "), v.artifact_id).into());
    }
    let out = result.map_err(|e| format!("run {name} failed, check for leftovers: {e}"))?;
    Ok(format!("{out}Removed index and collection {name} and vocabulary {}.\n", v.artifact_id))
}
