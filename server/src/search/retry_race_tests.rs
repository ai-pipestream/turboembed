//! The `Reindex` retry checks taken before staging and at publish, where
//! another identical call may have published first (#2634).

use std::sync::{Arc, OnceLock, mpsc};
use std::time::{Duration, Instant};

use tonic::Code;

use crate::deadline::Deadline;
use crate::priority::Priority;
use crate::proto::search::*;
use crate::search::exec::run_reindex;
use crate::search::registry::{HybridIndex, SearchRegistry};
use crate::search::retry::{
    ReindexCall, WHILE_SUMMARY, poll_until, publish_or_retry, read_until, rebuilt_target, resolve_until, target_free,
};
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
        let _ = tx.send(rebuilt_target(&checker, call(&dst, "live", &none)).unwrap());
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

/// A lock a write holds while a `Reindex` waits: the source, as a commit
/// into it would, or one of the registry's maps, as a publish would.
#[derive(Clone, Copy, Debug)]
enum Held {
    Source,
    Indexes,
    Aliases,
}

/// Runs a `Reindex` while another thread holds `held`, and lets go only once
/// the call has ended. A task on the call's own RPC worker takes ten turns
/// and then ends the call: at its deadline, on a clock only that task moves,
/// or, when `cancel`, by a client cancellation. So the call ends only if the
/// worker runs other tasks while the call waits, however slow the machine.
/// It must return within 1.2 s of that.
async fn reindex_behind(srv: &crate::Server, held: Held, cancel: bool) {
    /// Lets go of the lock of a call that does not end, so the test fails
    /// instead of hanging.
    const NEVER_ENDS: Duration = Duration::from_secs(30);
    let reg = Arc::clone(&srv.search_registry);
    let (_, src) = reg.resolve_index("src").unwrap();
    let (taken, release) = (mpsc::channel(), mpsc::channel::<()>());
    let holder = {
        let reg = Arc::clone(&reg);
        std::thread::spawn(move || {
            let hold = || {
                taken.0.send(()).unwrap();
                let _ = release.1.recv_timeout(NEVER_ENDS);
            };
            match held {
                Held::Source => drop((src.write().unwrap(), hold())),
                Held::Indexes => drop((reg.indexes.write().unwrap(), hold())),
                Held::Aliases => drop((reg.aliases.write().unwrap(), hold())),
            }
        })
    };
    taken.1.recv().unwrap();
    let timeout = Duration::from_millis(300);
    tokio::time::pause();
    let deadline = if cancel { Deadline::none() } else { Deadline::with_timeout(timeout) };
    let ended = Arc::new(OnceLock::new());
    let ender = {
        let (client_drop, ended) = (deadline.clone(), Arc::clone(&ended));
        tokio::spawn(async move {
            for _ in 0..10 {
                // The tokio clock stands still, so the turns are 10 ms apart on a thread's.
                tokio::task::spawn_blocking(|| std::thread::sleep(Duration::from_millis(10))).await.unwrap();
            }
            ended.set(Instant::now()).unwrap();
            if cancel { client_drop.trip() } else { tokio::time::advance(timeout).await }
        })
    };
    let out = run_reindex(reg, Arc::clone(&srv.state), req("live"), Priority::Bulk, deadline).await;
    let returned = Instant::now();
    let _ = release.0.send(());
    holder.join().unwrap();
    ender.abort();
    tokio::time::resume();
    let err = out.expect_err(&format!("{held:?}, cancel {cancel}: the RPC worker stopped while the call waited"));
    assert!(err.message.contains("deadline"), "{held:?}: {}", err.message);
    let ended = ended.get().unwrap_or_else(|| panic!("{held:?}, cancel {cancel}: the call gave up before its end"));
    let late = returned - *ended;
    assert!(late < Duration::from_millis(1200), "{held:?}, cancel {cancel}: returned {late:?} after its end");
}

#[tokio::test(flavor = "current_thread")]
async fn a_reindex_behind_a_held_lock_leaves_the_rpc_worker_free_and_ends_at_its_deadline_or_cancel() {
    let (srv, mut client) = server_with_index("src").await;
    // Before the first build, the source is resolved and read.
    for held in [Held::Indexes, Held::Aliases, Held::Source] {
        reindex_behind(&srv, held, false).await;
        reindex_behind(&srv, held, true).await;
    }
    // A retry also checks the target it built.
    reindexed(&mut client).await;
    for held in [Held::Indexes, Held::Aliases, Held::Source] {
        reindex_behind(&srv, held, false).await;
        reindex_behind(&srv, held, true).await;
    }
    srv.stop().await;
}

#[test]
fn the_retry_checks_never_wait_on_a_held_registry_past_the_deadline() {
    let reg = Arc::new(SearchRegistry::new());
    for (what, map) in [("rebuilt_target", "indexes"), ("rebuilt_target", "aliases"), ("target_free", "indexes")] {
        let _indexes = (map == "indexes").then(|| reg.indexes.write().unwrap());
        let _aliases = (map == "aliases").then(|| reg.aliases.write().unwrap());
        let (tx, rx) = mpsc::channel();
        let reg = Arc::clone(&reg);
        let check = std::thread::spawn(move || {
            let spec = spec("dst", 32);
            let deadline = Deadline::with_timeout(Duration::from_millis(200));
            let call = call(&spec, "", &deadline);
            let out = if what == "target_free" { target_free(&reg, call) } else { rebuilt_target(&reg, call) };
            let _ = tx.send(out.map(|_| ()));
        });
        let out = rx.recv_timeout(Duration::from_millis(1500));
        let err = out.unwrap_or_else(|_| panic!("{what} waited on the held {map} map past its deadline"));
        let err = err.expect_err(what);
        assert!(err.message.contains("deadline"), "{what} behind {map}: {}", err.message);
        drop((_indexes, _aliases));
        check.join().unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_target_deleted_while_the_check_waits_is_free() {
    let (srv, mut client) = server_with_index("src").await;
    reindexed(&mut client).await;
    let reg = Arc::clone(&srv.search_registry);
    // The held alias map keeps the check from looking up `dst`.
    let held = reg.aliases.write().unwrap();
    let (tx, rx) = mpsc::channel();
    let check = {
        let reg = Arc::clone(&reg);
        std::thread::spawn(move || {
            let spec = spec("dst", 32);
            let deadline = Deadline::with_timeout(Duration::from_secs(5));
            let _ = tx.send(target_free(&reg, call(&spec, "live", &deadline)).map_err(|e| e.message));
        })
    };
    std::thread::sleep(Duration::from_millis(100));
    // `dst` is deleted before the check can look again.
    reg.indexes.write().unwrap().remove("dst");
    drop(held);
    let out = rx.recv_timeout(Duration::from_secs(5)).expect("the check answers once the alias map is free");
    check.join().unwrap();
    assert_eq!(out, Ok(None), "a deleted target is free, not ALREADY_EXISTS");
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reindex_from_an_empty_source_name_is_an_invalid_argument() {
    let (srv, mut client) = server_with_index("src").await;
    let req = ReindexRequest { source_index: String::new(), target_spec: Some(spec("dst", 32)), ..Default::default() };
    let err = client.reindex(req).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument, "{err:?}");
    srv.stop().await;
}

#[tokio::test]
async fn a_fresh_publish_stops_waiting_for_either_publication_writer() {
    let (srv, mut client) = server_with_index("src").await;
    client.set_alias(SetAliasRequest { alias: "live".into(), index_name: "src".into() }).await.unwrap();
    for (hold_alias, cancel) in [(true, false), (true, true), (false, false), (false, true)] {
        let reg = Arc::clone(&srv.search_registry);
        let dst = spec("dst", 32);
        let built = HybridIndex::empty(&srv.state, dst.clone()).unwrap();
        let deadline = if cancel { Deadline::none() } else { Deadline::with_timeout(Duration::from_millis(150)) };
        let cancel_token = deadline.clone();
        let indexes = (!hold_alias).then(|| reg.indexes.write().unwrap());
        let aliases = hold_alias.then(|| reg.aliases.write().unwrap());
        let worker_reg = Arc::clone(&reg);
        let (started, entered) = mpsc::channel();
        let (send, done) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            started.send(()).unwrap();
            let result = publish_or_retry(&worker_reg, built, call(&dst, "live", &deadline));
            send.send(result).unwrap();
        });
        entered.recv_timeout(Duration::from_secs(3)).unwrap();
        if cancel {
            assert!(matches!(done.recv_timeout(Duration::from_millis(50)), Err(mpsc::RecvTimeoutError::Timeout)));
            cancel_token.trip();
        }
        let outcome = done.recv_timeout(Duration::from_secs(2));
        drop((aliases, indexes));
        worker.join().unwrap();
        let error = outcome.expect("publication worker must exit while the writer is held").unwrap_err();
        assert!(error.message.contains("deadline"), "{error:?}");
        assert!(reg.resolve_index("dst").is_err());
        assert_eq!(reg.resolve_index("live").unwrap().0, "src");
    }
    let first = reindexed(&mut client).await;
    assert_eq!(srv.search_registry.resolve_index("live").unwrap().0, "dst");
    assert_eq!(client.reindex(req("live")).await.unwrap().into_inner().summary.unwrap(), first);
    srv.stop().await;
}

#[tokio::test]
async fn an_already_expired_fresh_publish_with_free_writers_changes_nothing() {
    let (srv, mut client) = server_with_index("src").await;
    client.set_alias(SetAliasRequest { alias: "live".into(), index_name: "src".into() }).await.unwrap();
    let dst = spec("dst", 32);
    let deadline = expired().await;
    for alias in ["live", ""] {
        let built = HybridIndex::empty(&srv.state, dst.clone()).unwrap();
        let error = publish_or_retry(&srv.search_registry, built, call(&dst, alias, &deadline)).unwrap_err();
        assert!(error.message.contains("deadline"), "{error:?}");
        assert!(srv.search_registry.resolve_index("dst").is_err());
        assert_eq!(srv.search_registry.resolve_index("live").unwrap().0, "src");
    }
    srv.stop().await;
}

#[test]
fn a_lock_freed_after_the_call_ended_is_never_taken() {
    let reg = Arc::new(SearchRegistry::new());
    let spec = spec("dst", 32);
    for what in ["read_until", "resolve_until", "target_free"] {
        let held = reg.indexes.write().unwrap();
        let deadline = Deadline::none();
        let (tx, rx) = mpsc::channel();
        let waiter = {
            let (reg, deadline, spec) = (Arc::clone(&reg), deadline.clone(), spec.clone());
            std::thread::spawn(move || {
                let out = match what {
                    "read_until" => read_until(&reg.indexes, &deadline).map(|_| ()),
                    "resolve_until" => resolve_until(&reg, "src", &deadline).map(|_| ()),
                    _ => target_free(&reg, call(&spec, "", &deadline)).map(|_| ()),
                };
                let _ = tx.send(out.map_err(|e| e.message));
            })
        };
        // The waiter is polling the held map. The client goes away, and only
        // then does the writer let go, both between two of its polls.
        std::thread::sleep(Duration::from_millis(100));
        deadline.trip();
        drop(held);
        let out = rx.recv_timeout(Duration::from_secs(5)).expect("the waiter ends");
        waiter.join().unwrap();
        let err = out.expect_err(&format!("{what} took a lock freed after its call ended"));
        assert!(err.contains("deadline"), "{what}: {err}");
    }
}

#[test]
fn a_call_cancelled_while_it_takes_a_lock_gets_no_guard() {
    let reg = SearchRegistry::new();
    let deadline = Deadline::none();
    // The client goes away at the moment the lock is taken.
    let out = poll_until(&deadline, || {
        let guard = reg.indexes.try_read().expect("the lock is free");
        deadline.trip();
        Some(guard)
    });
    let err = out.err().expect("a guard taken as the call ended is dropped");
    assert!(err.message.contains("deadline"), "{}", err.message);
    assert!(reg.indexes.try_write().is_ok(), "the dropped guard released the index map");
}

/// The reply summary is built before the registry writers are taken, so a
/// call that ends while it is built publishes neither the index nor the alias.
#[tokio::test]
async fn a_call_that_ends_while_its_summary_is_built_publishes_nothing() {
    let (srv, mut client) = server_with_index("src").await;
    client.set_alias(SetAliasRequest { alias: "live".into(), index_name: "src".into() }).await.unwrap();
    let dst = spec("dst", 32);
    for alias in ["live", ""] {
        let built = HybridIndex::empty(&srv.state, dst.clone()).unwrap();
        let deadline = Deadline::none();
        WHILE_SUMMARY.with(|h| {
            h.set(Some(|registry, deadline| {
                let indexes = registry.indexes.try_write().expect("index writer is free during summary preparation");
                let aliases = registry.aliases.try_write().expect("alias writer is free during summary preparation");
                drop((aliases, indexes));
                deadline.trip();
            }));
        });
        let error = publish_or_retry(&srv.search_registry, built, call(&dst, alias, &deadline)).unwrap_err();
        assert!(error.message.contains("deadline"), "{alias:?}: {error:?}");
        assert!(srv.search_registry.resolve_index("dst").is_err(), "{alias:?}");
        assert_eq!(srv.search_registry.resolve_index("live").unwrap().0, "src", "{alias:?}");
    }
    srv.stop().await;
}

#[tokio::test]
async fn publication_refuses_a_target_name_claimed_by_an_alias() {
    let (srv, mut client) = server_with_index("src").await;
    let dst = spec("dst", 32);
    let built = HybridIndex::empty(&srv.state, dst.clone()).unwrap();
    client.set_alias(SetAliasRequest { alias: "dst".into(), index_name: "src".into() }).await.unwrap();

    let registry = &srv.search_registry;
    let error = publish_or_retry(registry, built, call(&dst, "", &Deadline::none())).unwrap_err();
    assert_eq!(error.field, crate::search::registry::ALREADY_EXISTS_FIELD, "{error:?}");
    assert_eq!(error.message, "`dst` is an alias of search index `src`");
    assert!(registry.indexes.read().unwrap().keys().eq(["src"]));
    assert_eq!(*registry.aliases.read().unwrap(), [("dst".into(), "src".into())].into());

    srv.stop().await;
}

#[tokio::test]
async fn publication_refuses_a_swap_alias_claimed_by_an_index() {
    let (srv, mut client) = server_with_index("src").await;
    let dst = spec("dst", 32);
    let built = HybridIndex::empty(&srv.state, dst.clone()).unwrap();
    client
        .create_index(CreateIndexRequest { spec: Some(spec("live", 32)), load_from_path: String::new() })
        .await
        .unwrap();

    let registry = &srv.search_registry;
    let error = publish_or_retry(registry, built, call(&dst, "live", &Deadline::none())).unwrap_err();
    assert_eq!(error.field, crate::search::registry::ALREADY_EXISTS_FIELD, "{error:?}");
    assert_eq!(error.message, "alias `live` conflicts with a search index name");
    assert!(registry.indexes.read().unwrap().keys().eq(["live", "src"]));
    assert!(registry.aliases.read().unwrap().is_empty());

    srv.stop().await;
}
