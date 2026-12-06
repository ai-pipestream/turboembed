//! Index names and alias names are one namespace: no path gives an alias the
//! name of an index, or an index the name of an alias, so a name always
//! reaches the index it was given to.

use std::time::Duration;

use tonic::Code;
use turbo_scratch::Scratch;

use crate::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use crate::proto::result::CapabilitiesRequest;
use crate::proto::result::analysis_service_client::AnalysisServiceClient;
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reindex_name_collisions_do_not_wait_for_an_embedding_session() {
    let (srv, mut client) = server_with_index("source").await;
    srv.load().await.unwrap();
    send(&mut client, vec![doc("source", "d1", TEXT)]).await.unwrap();
    client.set_alias(set_alias("live", "source")).await.unwrap();

    let mut analysis = AnalysisServiceClient::connect(format!("http://{}", srv.local_addr())).await.unwrap();
    let caps = analysis.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    let bundle = caps.bundles.iter().find(|bundle| bundle.name == "tiny-embed").unwrap();
    let model = bundle.model.as_ref().unwrap();
    let mut target_spec = spec("target", 32);
    let space = target_spec.space.as_mut().unwrap();
    space.dim = bundle.widths[0];
    space.model =
        Some(ModelIdentity { id: model.id.clone(), revision: model.revision.clone(), sha256: model.sha256.clone() });
    target_spec.embed_bundle = "tiny-embed".into();

    let held = srv.hold("tiny-embed").unwrap();
    for (target, alias) in [("live", ""), ("target", "source"), ("target", "target")] {
        target_spec.index_name = target.into();
        let request = ReindexRequest {
            source_index: "source".into(),
            target_spec: Some(target_spec.clone()),
            swap_alias: alias.into(),
        };
        let err = tokio::time::timeout(Duration::from_secs(2), client.reindex(request))
            .await
            .expect("a known collision must answer while the only embedding session is held")
            .unwrap_err();
        assert_eq!(err.code(), Code::AlreadyExists, "target={target}, alias={alias}: {err:?}");
    }
    drop(held);
    assert_eq!(index_names(&mut client).await, ["source"]);
    let aliases = client.list_aliases(ListAliasesRequest {}).await.unwrap().into_inner().aliases;
    assert_eq!(aliases, [AliasEntry { alias: "live".into(), index_name: "source".into() }]);
    let rebuilt = client
        .reindex(ReindexRequest {
            source_index: "source".into(),
            target_spec: Some(target_spec),
            swap_alias: "live".into(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(rebuilt.summary.unwrap().document_count, 1);
    assert_eq!(srv.search_registry.resolve_index("live").unwrap().0, "target");
    srv.stop().await;
}

/// Publication checks the alias again under the writers. An index that
/// took the alias's name after the check made before staging is still
/// refused, and neither the target nor the alias is published.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_publication_refuses_an_alias_that_became_an_index_name() {
    use crate::search::registry::{ALREADY_EXISTS_FIELD, HybridIndex};

    let (srv, mut client) = server_with_index("source").await;
    let spec = spec("target", 64);
    let built = HybridIndex::empty(&srv.state, spec.clone()).unwrap();
    client.create_index(create("live")).await.unwrap();

    let call = crate::search::retry::ReindexCall {
        source_index: "source",
        spec: &spec,
        swap_alias: "live",
        deadline: &crate::deadline::Deadline::none(),
    };
    let err = crate::search::retry::publish_or_retry(&srv.search_registry, built, call).unwrap_err();
    assert_eq!(err.field, ALREADY_EXISTS_FIELD, "{err:?}");
    assert_eq!(err.message, "alias `live` conflicts with a search index name");
    assert_eq!(index_names(&mut client).await, ["live", "source"]);
    assert!(srv.search_registry.aliases.read().unwrap().is_empty());
    srv.stop().await;
}

#[tokio::test]
async fn reindex_without_a_swap_alias_preserves_all_aliases() {
    let (srv, mut client) = server_with_index("src").await;
    client.set_alias(set_alias("live", "src")).await.unwrap();
    send(&mut client, vec![doc("src", "d1", TEXT)]).await.unwrap();

    let request =
        ReindexRequest { source_index: "src".into(), target_spec: Some(spec("dst", 32)), ..Default::default() };
    let summary = client.reindex(request).await.unwrap().into_inner().summary.unwrap();
    assert_eq!(summary.index_name, "dst");
    assert_eq!(summary.document_count, 1);
    assert_eq!(index_names(&mut client).await, ["dst", "src"]);
    let aliases = client.list_aliases(ListAliasesRequest {}).await.unwrap().into_inner().aliases;
    assert_eq!(aliases, [AliasEntry { alias: "live".into(), index_name: "src".into() }]);
    srv.stop().await;
}
