//! `PersistIndex` writes only a snapshot `CreateIndex` can load back
//! (#3000).

use std::sync::Arc;

use turbo_scratch::Scratch;

use crate::api::TURBO_E_CAPACITY;
use crate::search::registry::{HybridIndex, RetainedDocument};
use crate::search::retry_tests::spec;
use crate::search::snapshot::{load_index_from_dir, persist_index_to_dir, persist_index_to_dir_with};
use crate::search::snapshot_staging::{SYNCS_PER_WRITE, syncs_in};
use crate::state::State;

const LIMIT: usize = 128 << 20;

fn index_with_text(len: usize) -> HybridIndex {
    let state = Arc::new(State::new(Vec::new(), Vec::new()));
    let mut ix = HybridIndex::empty(&state, spec("big", 64)).unwrap();
    ix.docs.push(RetainedDocument {
        doc_id: "d".into(),
        text: "a".repeat(len),
        graph: Vec::new(),
        raw_chunks: Vec::new(),
        chunks: Vec::new(),
        attributes: Default::default(),
        layout_boxes: Vec::new(),
    });
    ix
}

#[test]
fn library_snapshot_modes_write_the_same_restorable_bytes() {
    let root = Scratch::at(std::env::temp_dir().join(format!("turbo-snapshot-library-{}", std::process::id())));
    let ix = index_with_text(64);
    let expected = crate::search::snapshot::encode_snapshot(&ix);
    for (mode, sync) in [("legacy", None), ("explicit-off", Some(false)), ("explicit-on", Some(true))] {
        let dir = root.join(mode);
        let written = match sync {
            None => persist_index_to_dir(&ix, &dir, "index.snap"),
            Some(sync) => persist_index_to_dir_with(&ix, &dir, "index.snap", sync),
        }
        .unwrap();
        assert_eq!(written, expected.len() as u64, "{mode}");
        assert_eq!(std::fs::read(dir.join("index.snap")).unwrap(), expected, "{mode}");
        let loaded = load_index_from_dir(&dir, "index.snap", None, true).unwrap();
        assert_eq!(loaded.docs[0].text, ix.docs[0].text, "{mode}");
        // Only an explicit `true` syncs; the library default stays unsynced.
        let syncs = if sync == Some(true) { SYNCS_PER_WRITE } else { 0 };
        assert_eq!(syncs_in(&dir), syncs, "{mode}");
    }
}

#[test]
fn a_snapshot_over_the_load_limit_is_refused_and_nothing_is_written() {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-kserve-snapshot-size-{}", std::process::id())));
    let e = persist_index_to_dir(&index_with_text(LIMIT), dir.path(), "big.snap").unwrap_err();
    assert_eq!(e.code, TURBO_E_CAPACITY, "{e:?}");
    assert!(e.message.contains("max_snapshot_bytes"), "{e:?}");
    assert_eq!(std::fs::read_dir(dir.path()).map(Iterator::count).unwrap_or(0), 0, "a refused snapshot left a file");

    // Whatever is persisted loads back.
    let written = persist_index_to_dir(&index_with_text(LIMIT - 4096), dir.path(), "fits.snap").unwrap();
    assert!(written <= LIMIT as u64, "{written}");
    let loaded = load_index_from_dir(dir.path(), "fits.snap", None, true).unwrap();
    assert_eq!(loaded.docs[0].text.len(), LIMIT - 4096);
}

#[test]
fn a_failed_snapshot_publish_leaves_no_staging_and_keeps_the_occupant() {
    // The destination is a directory that holds a file, which is what
    // another write's staging looks like while that write is running.
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-snapshot-failed-{}", std::process::id())));
    let occupant = dir.join("occupied.snap").join("snapshot");
    std::fs::create_dir_all(dir.join("occupied.snap")).unwrap();
    std::fs::write(&occupant, b"in progress").unwrap();

    let err = persist_index_to_dir(&index_with_text(64), &dir, "occupied.snap").unwrap_err();
    assert_eq!(err.code, crate::api::TURBO_E_INTERNAL, "{err:?}");
    assert!(err.message.contains("atomic rename snapshot file"), "{err:?}");
    let err = load_index_from_dir(&dir, "occupied.snap", None, true).err().unwrap();
    assert_eq!(err.code, crate::api::TURBO_E_INVALID_ARGUMENT, "{err:?}");
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    assert_eq!(std::fs::read(&occupant).unwrap(), b"in progress");
}

#[test]
fn concurrent_snapshot_writes_publish_complete_inputs() {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-snapshot-concurrent-{}", std::process::id())));
    let sizes = [1 << 20, 2 << 20, 3 << 20, 4 << 20];
    let indexes = sizes.map(|size| {
        let mut index = index_with_text(0);
        index.docs[0].text = char::from(b'a' + (size >> 20) as u8).to_string().repeat(size);
        index
    });
    let barrier = std::sync::Barrier::new(indexes.len());
    std::thread::scope(|scope| {
        let writers: Vec<_> = indexes
            .iter()
            .map(|index| {
                scope.spawn(|| {
                    barrier.wait();
                    persist_index_to_dir(index, &dir, "shared.snap").unwrap();
                    let loaded = load_index_from_dir(&dir, "shared.snap", None, true).unwrap();
                    let text = &loaded.docs[0].text;
                    let expected = indexes.iter().find(|index| index.docs[0].text.len() == text.len()).unwrap();
                    assert!(text == &expected.docs[0].text, "published snapshot contains mixed data");
                })
            })
            .collect();
        for writer in writers {
            writer.join().unwrap();
        }
    });
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    assert!(dir.join("shared.snap").is_file());
}

#[test]
fn a_snapshot_named_like_staging_is_restored_and_saved_over() {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-snapshot-staging-name-{}", std::process::id())));
    std::fs::create_dir_all(&dir).unwrap();
    let names = ["~tcase01.tmp", "~T000001.TMP", "~t000002.tmp"];
    for (at, name) in names.iter().enumerate() {
        let saved = crate::search::snapshot::encode_snapshot(&index_with_text(32 + at));
        std::fs::write(dir.join(name), &saved).unwrap();
    }
    for (at, name) in names.iter().enumerate() {
        assert_eq!(load_index_from_dir(&dir, name, None, true).unwrap().docs[0].text.len(), 32 + at);
        persist_index_to_dir(&index_with_text(64 + at), &dir, name).unwrap();
        assert_eq!(load_index_from_dir(&dir, name, None, true).unwrap().docs[0].text.len(), 64 + at);
    }
    persist_index_to_dir(&index_with_text(16), &dir, "ordinary.snap").unwrap();
    assert_eq!(load_index_from_dir(&dir, "ordinary.snap", None, true).unwrap().docs[0].text.len(), 16);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), names.len() + 1);
}

#[test]
fn legacy_turbo_tmp_snapshot_remains_readable_and_does_not_block_other_writes() {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-snapshot-legacy-tmp-{}", std::process::id())));
    std::fs::create_dir_all(&dir).unwrap();
    let legacy = crate::search::snapshot::encode_snapshot(&index_with_text(32));
    std::fs::write(dir.join("turbo.tmp"), &legacy).unwrap();

    let loaded = load_index_from_dir(&dir, "turbo.tmp", None, true).unwrap();
    assert_eq!(loaded.docs[0].text.len(), 32);

    persist_index_to_dir(&index_with_text(48), &dir, "other.snap").unwrap();
    assert_eq!(load_index_from_dir(&dir, "other.snap", None, true).unwrap().docs[0].text.len(), 48);
    assert_eq!(load_index_from_dir(&dir, "turbo.tmp", None, true).unwrap().docs[0].text.len(), 32);

    persist_index_to_dir(&index_with_text(16), &dir, "turbo.tmp").unwrap();
    assert_eq!(load_index_from_dir(&dir, "turbo.tmp", None, true).unwrap().docs[0].text.len(), 16);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn persist_index_writes_the_same_snapshot_with_the_syncs_on_or_off() {
    use crate::proto::search::turbo_search_service_client::TurboSearchServiceClient;
    use crate::proto::search::{CreateIndexRequest, PersistIndexRequest};
    use crate::{Serve, Server};

    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-snapshot-sync-setting-{}", std::process::id())));
    std::fs::create_dir_all(&dir).unwrap();
    let serve = Serve { admin: true, ..Serve::default() };
    let max = crate::config::DEFAULT_MAX_MESSAGE_BYTES;
    let srv = Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), max, serve).await.unwrap();
    srv.set_search_snapshot_dir(&dir);
    let mut client = TurboSearchServiceClient::connect(format!("http://{}", srv.local_addr())).await.unwrap();
    client.create_index(CreateIndexRequest { spec: Some(spec("z", 64)), load_from_path: String::new() }).await.unwrap();

    assert!(!srv.search_registry.snapshot_sync.load(std::sync::atomic::Ordering::Relaxed), "sync is off by default");
    let mut written = Vec::new();
    for (sync, name) in [(true, "synced.snap"), (false, "unsynced.snap"), (true, "unsynced.snap")] {
        srv.set_search_snapshot_sync(sync);
        let before = syncs_in(&dir);
        let request = PersistIndexRequest { index_name: "z".into(), path: name.into() };
        let reply = client.persist_index(request).await.unwrap().into_inner();
        assert_eq!(syncs_in(&dir) - before, if sync { SYNCS_PER_WRITE } else { 0 }, "sync {sync}");
        let bytes = std::fs::read(dir.join(name)).unwrap();
        assert_eq!(reply.bytes_written, bytes.len() as u64, "sync {sync}");
        assert_eq!(load_index_from_dir(&dir, name, None, true).unwrap().spec.index_name, "z", "sync {sync}");
        written.push(bytes);
    }
    assert!(written.iter().all(|bytes| bytes == &written[0]));
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
    srv.stop().await;

    // The startup setting reaches the registry.
    let serve = Serve { admin: true, search_snapshot_sync: Some(true), ..Serve::default() };
    let srv = Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), max, serve).await.unwrap();
    assert!(srv.search_registry.snapshot_sync.load(std::sync::atomic::Ordering::Relaxed));
    srv.stop().await;
}
