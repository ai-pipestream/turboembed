//! A writer can commit while PersistIndex is staging an earlier generation.
use std::ffi::OsStr;
use std::future::{Future, poll_fn};
use std::sync::{Mutex, mpsc};
use std::time::Duration;

use tokio::sync::mpsc::UnboundedSender;
use turbo_scratch::Scratch;

use crate::proto::search::turbo_search_service_client::TurboSearchServiceClient;
use crate::proto::search::{CreateIndexRequest, PersistIndexRequest, SetAliasRequest};
use crate::search::retry_tests::{doc, send, spec};
use crate::search::snapshot::{decode_snapshot, load_index_from_dir};
use crate::{Serve, Server};

const NAME: &str = "two-persist-generations.snap";
enum Event {
    WaitingForTurn,
    Staged(mpsc::Sender<()>),
}
static OBSERVER: Mutex<Option<UnboundedSender<Event>>> = Mutex::new(None);

pub(super) async fn observe_wait<F: Future>(path: &str, acquire: F) -> F::Output {
    let mut observer = if path == NAME { OBSERVER.lock().unwrap().clone() } else { None };
    let mut acquire = std::pin::pin!(acquire);
    poll_fn(|cx| {
        let result = acquire.as_mut().poll(cx);
        if result.is_pending()
            && let Some(observer) = observer.take()
        {
            observer.send(Event::WaitingForTurn).unwrap();
        }
        result
    })
    .await
}

async fn next(events: &mut tokio::sync::mpsc::UnboundedReceiver<Event>) -> Event {
    tokio::time::timeout(Duration::from_secs(5), events.recv()).await.unwrap().unwrap()
}

/// Observe the real staging write before it proceeds to sync and rename.
pub(super) fn after_write(name: &OsStr) {
    if name != NAME {
        return;
    }
    let observer = OBSERVER.lock().unwrap().clone();
    if let Some(observer) = observer {
        let (resume, resumed) = mpsc::channel();
        observer.send(Event::Staged(resume)).unwrap();
        resumed.recv_timeout(Duration::from_secs(20)).expect("test did not release staged write");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn index_write_commits_while_earlier_snapshot_is_staged() {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-persist-writer-{}", std::process::id())));
    let srv = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        Vec::new(),
        crate::config::DEFAULT_MAX_MESSAGE_BYTES,
        Serve { admin: true, ..Serve::default() },
    )
    .await
    .unwrap();
    srv.set_search_snapshot_dir(&dir);
    let mut client = TurboSearchServiceClient::connect(format!("http://{}", srv.local_addr())).await.unwrap();
    client.create_index(CreateIndexRequest { spec: Some(spec("live", 64)), ..Default::default() }).await.unwrap();
    send(&mut client, vec![doc("live", "one", "First document.")]).await.unwrap();

    client.set_alias(SetAliasRequest { alias: "latest".into(), index_name: "live".into() }).await.unwrap();
    let (observer, mut stages) = tokio::sync::mpsc::unbounded_channel();
    *OBSERVER.lock().unwrap() = Some(observer);
    let persist = |name: &'static str| {
        let mut client = client.clone();
        tokio::spawn(async move {
            client
                .persist_index(PersistIndexRequest { index_name: name.into(), path: NAME.into() })
                .await
                .unwrap()
                .into_inner()
        })
    };
    let first = persist("live");
    let limit = Duration::from_secs(5);
    let Event::Staged(release_first) = next(&mut stages).await else { panic!("first write was not staged") };
    let staging = std::fs::read_dir(&dir).unwrap().next().unwrap().unwrap().path();
    let captured = std::fs::read(staging.join("snapshot")).unwrap();
    let old = decode_snapshot(&captured).unwrap();
    assert_eq!(old.docs.iter().map(|d| d.doc_id.as_str()).collect::<Vec<_>>(), ["one"]);

    let mut writer = client.clone();
    let commit = tokio::time::timeout(limit, send(&mut writer, vec![doc("live", "two", "Second document.")])).await;
    if commit.is_err() {
        release_first.send(()).unwrap();
        panic!("IndexDocuments could not commit during real snapshot I/O");
    }
    assert_eq!(commit.unwrap().unwrap().indexed_documents, 1);
    let second = persist("latest");
    assert!(matches!(next(&mut stages).await, Event::WaitingForTurn), "alias must wait on the first save");
    // A save captures only once it has the turn, so a write committed while
    // it waits is in what it publishes and an older capture cannot follow it.
    let third = tokio::time::timeout(limit, send(&mut writer, vec![doc("live", "three", "Third document.")])).await;
    assert_eq!(third.expect("IndexDocuments could not commit while a save waits").unwrap().indexed_documents, 1);
    release_first.send(()).unwrap();
    let Event::Staged(release_second) = next(&mut stages).await else { panic!("second write was not staged") };
    let ack = first.await.unwrap();
    assert_eq!(ack.index_name, "live");
    assert_eq!(ack.bytes_written, captured.len() as u64);
    assert_eq!(std::fs::read(dir.join(NAME)).unwrap(), captured);

    release_second.send(()).unwrap();
    let ack = second.await.unwrap();
    assert_eq!(ack.index_name, "live");
    *OBSERVER.lock().unwrap() = None;
    assert_eq!(ack.bytes_written, std::fs::metadata(dir.join(NAME)).unwrap().len());
    let saved = load_index_from_dir(&dir, NAME, None, true).unwrap();
    assert_eq!(saved.docs.iter().map(|d| d.doc_id.as_str()).collect::<Vec<_>>(), ["one", "two", "three"]);
    srv.stop().await;
}
