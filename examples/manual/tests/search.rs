//! Verify both joins and the lifetime of the index on a real listener.
use turbo_client::proto::search::{
    CreateIndexRequest, IndexSpec, ListCollectionsRequest, ListIndexesRequest, ModelIdentity, SpaceSpec,
    turbo_search_service_client::TurboSearchServiceClient,
};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

#[allow(dead_code)]
#[path = "../../../manual/examples/search.rs"]
mod search;

#[test]
fn only_two_to_five_words_and_the_two_taught_joins() {
    for query in ["", "red", "red kite!", "a b c d e f"] {
        assert!(search::request("idx".into(), query, "score").is_err());
    }
    assert!(search::request("idx".into(), "Red Kite", "unknown").is_err());
}

#[tokio::test]
async fn each_join_leaves_the_readers_index_alone() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("name=tiny-bert,bundle={path},device=cpu,sessions=1")).unwrap();
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), vec![model], DEFAULT_MAX_MESSAGE_BYTES, Serve::default())
            .await
            .unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    let mut client = TurboSearchServiceClient::connect(at.clone()).await.unwrap();
    let model = ModelIdentity { id: "reader".into(), revision: "v1".into(), sha256: "ab".repeat(32) };
    let space = SpaceSpec { model: Some(model), dim: 16, ..Default::default() };
    let spec = IndexSpec { index_name: "lesson-reader".into(), space: Some(space), ..Default::default() };
    client.create_index(CreateIndexRequest { spec: Some(spec), ..Default::default() }).await.unwrap();
    for (fusion, query, expected) in [
        ("score", "red kite", "0.24562 + 0.24562 = 0.49125  doc-1"),
        ("rank", "red kite", "0.01613 + 0.01639 = 0.03252  doc-1"),
        ("rank", "blue whale", "No matching chunks."),
    ] {
        let got = search::run(&Settings::of(&[
            ("server", &at),
            ("model", "tiny-bert"),
            ("query", query),
            ("fusion", fusion),
            ("text", "A red kite circled the hill."),
            ("text", "The kite was red."),
            ("text", "A red fox slept."),
        ]))
        .await
        .unwrap();
        assert!(got.contains(expected) && got.contains("Deleted lesson-"), "{got}");
        let left = client.list_indexes(ListIndexesRequest {}).await.unwrap().into_inner().indexes;
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].index_name, "lesson-reader");
        assert!(client.list_collections(ListCollectionsRequest {}).await.unwrap().into_inner().collections.is_empty());
    }
    server.stop().await;
}
