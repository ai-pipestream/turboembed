//! The `Reindex` retry checks taken before staging and at publish, where
//! another identical call may have published first (#2634).

use std::sync::{Arc, mpsc};
use std::time::Duration;

use tonic::Code;

use crate::deadline::Deadline;
use crate::proto::search::*;
use crate::search::registry::{HybridIndex, SearchRegistry};
use crate::search::retry::{ReindexCall, publish_or_retry, rebuilt_target, target_free};
use crate::search::retry_tests::{Client, TEXT, doc, send, server_with_index, spec};

fn req(alias: &str) -> ReindexRequest {
    ReindexRequest { source_index: "src".into(), target_spec: Some(spec("dst", 32)), swap_alias: alias.into() }
}

fn call<'a>(spec: &'a IndexSpec, swap_alias: &'a str, deadline: &'a Deadline) -> ReindexCall<'a> {
    ReindexCall { source_index: "src", spec, swap_alias, deadline }
}

async fn expired() -> Deadline {
    let d = Deadline::with_timeout(Duration::from_millis(1));
    tokio::time::sleep(Duration::from_millis(5)).await;
    d
}

async fn reindexed(client: &mut Client) -> IndexSummary {
    send(client, vec![doc("src", "d1", TEXT)]).await.unwrap();
    client.reindex(req("live")).await.unwrap().into_inner().summary.unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_publish_that_loses_to_an_identical_reindex_answers_with_its_target() {
    let (srv, mut client) = server_with_index("src").await;
    let first = reindexed(&mut client).await;
    let reg = &srv.search_registry;
    let built = || HybridIndex::empty(&srv.state, spec("dst", 32)).unwrap();

    let (dst, dst64, none, late) = (spec("dst", 32), spec("dst", 64), Deadline::none(), expired().await);

    let won = publish_or_retry(reg, built(), call(&dst, "live", &none)).unwrap();
    assert_eq!(won, first, "the identical call that published first answers this one");
    let late = publish_or_retry(reg, built(), call(&dst, "live", &late));
    assert!(late.is_err(), "past its deadline the loser cannot answer OK");
    let other = publish_or_retry(reg, built(), call(&dst, "", &none)).unwrap_err();
    assert_eq!(other.field, crate::search::registry::ALREADY_EXISTS_FIELD, "another request stays refused");
    let other_spec = publish_or_retry(reg, built(), call(&dst64, "live", &none)).unwrap_err();
    assert_eq!(other.field, crate::search::registry::ALREADY_EXISTS_FIELD, "another request stays refused");
    assert_eq!(other_spec.field, crate::search::registry::ALREADY_EXISTS_FIELD, "another spec stays refused");
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_check_before_staging_answers_a_retry_and_refuses_any_other_index() {
    let (srv, mut client) = server_with_index("src").await;
    let first = reindexed(&mut client).await;
    let reg = &srv.search_registry;

    let (dst, dst64, free, none, late) =
        (spec("dst", 32), spec("dst", 64), spec("free", 32), Deadline::none(), expired().await);

    assert_eq!(target_free(reg, call(&dst, "live", &none)).unwrap(), Some(first));
    assert!(target_free(reg, call(&dst, "live", &late)).is_err());
    let other = target_free(reg, call(&dst64, "live", &none)).unwrap_err();
    assert_eq!(other.field, crate::search::registry::ALREADY_EXISTS_FIELD, "another spec");
    assert_eq!(target_free(reg, call(&free, "", &none)).unwrap(), None);
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_self_swapped_source_deleted_while_still_held_is_not_a_retry() {
    let (srv, mut client) = server_with_index("src").await;
    send(&mut client, vec![doc("src", "d1", TEXT)]).await.unwrap();
    client.set_alias(SetAliasRequest { alias: "live".into(), index_name: "src".into() }).await.unwrap();
    let req = || ReindexRequest {
        source_index: "live".into(),
        target_spec: Some(spec("next", 32)),
        swap_alias: "live".into(),
    };
    client.reindex(req()).await.unwrap();

    // Something still holds the old source when it is deleted.
    let (_, held) = srv.search_registry.resolve_index("src").unwrap();
    client.delete_index(DeleteIndexRequest { index_name: "src".into() }).await.unwrap();
    assert_eq!(client.reindex(req()).await.unwrap_err().code(), Code::AlreadyExists);
    drop(held);
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_sealed_target_and_an_all_skipped_source_write() {
    let (srv, mut client) = server_with_index("src").await;
    reindexed(&mut client).await;
    // A retry of the source's write writes nothing, so the Reindex is still a retry.
    send(&mut client, vec![doc("src", "d1", TEXT)]).await.unwrap();
    client.reindex(req("live")).await.unwrap();

    client.seal_index(SealIndexRequest { index_name: "dst".into() }).await.unwrap();
    assert_eq!(client.reindex(req("live")).await.unwrap_err().code(), Code::AlreadyExists, "the target was sealed");
    srv.stop().await;
}

/// [`rebuilt_target`] on another thread; its answer arrives on the channel.
fn check_on_a_thread(reg: &Arc<SearchRegistry>) -> mpsc::Receiver<Option<IndexSummary>> {
    let (tx, rx) = mpsc::channel();
    let checker = Arc::clone(reg);
    std::thread::spawn(move || {
        let (dst, none) = (spec("dst", 32), Deadline::none());
        let _ = tx.send(rebuilt_target(&checker, call(&dst, "live", &none)));
    });
    rx
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_retry_check_waits_out_a_write_that_changes_nothing_without_holding_the_registry() {
    let (srv, mut client) = server_with_index("src").await;
    let first = reindexed(&mut client).await;
    let reg = Arc::clone(&srv.search_registry);
    for name in ["src", "dst"] {
        let (_, ix) = reg.resolve_index(name).unwrap();
        // A write that changes nothing, such as an identical replay, holds the lock.
        let write = ix.write().unwrap();
        let answer = check_on_a_thread(&reg);
        assert!(answer.recv_timeout(Duration::from_millis(200)).is_err(), "`{name}` busy: no answer yet");
        // While the check waits, other calls still reach the registry.
        let give_up = std::time::Instant::now() + Duration::from_secs(5);
        while reg.aliases.try_write().is_err() || reg.indexes.try_write().is_err() {
            assert!(std::time::Instant::now() < give_up, "the check held the registry while it waited on `{name}`");
            std::thread::yield_now();
        }
        assert!(reg.resolve_index("src").is_ok());
        drop(write);
        let answer = answer.recv_timeout(Duration::from_secs(5)).expect("the check answers once the write ends");
        assert_eq!(answer, Some(first.clone()), "the write changed nothing, so the retry answers");
    }
    srv.stop().await;
}
