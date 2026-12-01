//! Index names and alias names are one namespace: no path gives an alias the
//! name of an index, or an index the name of an alias, so a name always
//! reaches the index it was given to.

use tonic::Code;
use turbo_scratch::Scratch;

use crate::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use crate::proto::search::turbo_search_service_client::TurboSearchServiceClient;
use crate::proto::search::*;
use crate::search::exec_tests::tiny_embed;
use crate::search::retry_tests::{Client, TEXT, doc, send, server_with_index, spec};
use crate::{Serve, Server};

fn create(name: &str) -> CreateIndexRequest {
    CreateIndexRequest { spec: Some(spec(name, 64)), load_from_path: String::new() }
}

fn set_alias(alias: &str, index: &str) -> SetAliasRequest {
    SetAliasRequest { alias: alias.into(), index_name: index.into() }
}

/// The names `ListIndexes` reports, sorted.
async fn index_names(client: &mut Client) -> Vec<String> {
    let listed = client.list_indexes(ListIndexesRequest::default()).await.unwrap().into_inner();
    let mut names: Vec<String> = listed.indexes.into_iter().map(|s| s.index_name).collect();
    names.sort();
    names
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_alias_cannot_take_the_name_of_an_index() {
    let (srv, mut client) = server_with_index("a").await;
    client.create_index(create("b")).await.unwrap();

    let err = client.set_alias(set_alias("a", "b")).await.unwrap_err();
    assert_eq!(err.code(), Code::AlreadyExists, "{err:?}");
    let written = send(&mut client, vec![doc("a", "d1", TEXT)]).await.unwrap();
    assert_eq!(written.index_name, "a", "`a` still names index `a`");
    assert!(srv.search_registry.aliases.read().unwrap().is_empty());

    // An alias may still be moved from one index to another.
    client.set_alias(set_alias("live", "a")).await.unwrap();
    client.set_alias(set_alias("live", "b")).await.unwrap();
    assert_eq!(srv.search_registry.resolve_index("live").unwrap().0, "b");
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_index_cannot_take_the_name_of_an_alias() {
    let (srv, mut client) = server_with_index("b").await;
    client.set_alias(set_alias("live", "b")).await.unwrap();

    let err = client.create_index(create("live")).await.unwrap_err();
    assert_eq!(err.code(), Code::AlreadyExists, "{err:?}");
    assert_eq!(index_names(&mut client).await, ["b"]);

    // A Reindex may neither build a target under an alias's name nor bind
    // its alias to the name of an index.
    send(&mut client, vec![doc("b", "d1", TEXT)]).await.unwrap();
    let reindex = |target: &str, alias: &str| ReindexRequest {
        source_index: "b".into(),
        target_spec: Some(spec(target, 32)),
        swap_alias: alias.into(),
    };
    let err = client.reindex(reindex("live", "")).await.unwrap_err();
    assert_eq!(err.code(), Code::AlreadyExists, "target named as an alias: {err:?}");
    let err = client.reindex(reindex("c", "b")).await.unwrap_err();
    assert_eq!(err.code(), Code::AlreadyExists, "alias named as an index: {err:?}");
    let err = client.reindex(reindex("c", "c")).await.unwrap_err();
    assert_eq!(err.code(), Code::AlreadyExists, "alias named as its own target: {err:?}");
    assert_eq!(index_names(&mut client).await, ["b"], "a refused Reindex publishes nothing");
    assert_eq!(srv.search_registry.resolve_index("live").unwrap().0, "b");
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_loaded_snapshot_cannot_take_the_name_of_an_alias() {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-search-names-{}", std::process::id())));
    std::fs::create_dir_all(&dir).unwrap();
    let srv = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![tiny_embed()],
        MAX,
        Serve { admin: true, ..Serve::default() },
    )
    .await
    .unwrap();
    srv.set_search_snapshot_dir(&dir);
    let mut client = TurboSearchServiceClient::connect(format!("http://{}", srv.local_addr())).await.unwrap();
    client.create_index(create("b")).await.unwrap();
    client.persist_index(PersistIndexRequest { index_name: "b".into(), path: "b.snap".into() }).await.unwrap();
    client.set_alias(set_alias("live", "b")).await.unwrap();

    let load = CreateIndexRequest { spec: Some(spec("live", 64)), load_from_path: "b.snap".into() };
    let err = client.create_index(load).await.unwrap_err();
    assert_eq!(err.code(), Code::AlreadyExists, "{err:?}");
    assert_eq!(index_names(&mut client).await, ["b"]);
    srv.stop().await;
}
