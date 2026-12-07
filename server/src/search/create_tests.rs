//! CreateIndex stops waiting to publish when its RPC ends.

use std::sync::Arc;
use std::time::Duration;

use tonic::{Code, Request};
use turbo_scratch::Scratch;

use crate::deadline::Deadline;
use crate::proto::search::turbo_search_service_server::TurboSearchService;
use crate::proto::search::{CreateIndexRequest, PersistIndexRequest};
use crate::search::retry_tests::spec;
use crate::search::{SearchRegistry, SearchService};
use crate::state::State;

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap()
}

fn service() -> SearchService {
    SearchService {
        state: Arc::new(State::new(vec![], vec![])),
        registry: Arc::new(SearchRegistry::new()),
        admin: true,
        snapshot_writers: Default::default(),
    }
}

fn create(name: &str, path: &str) -> CreateIndexRequest {
    CreateIndexRequest { spec: Some(spec(name, 64)), load_from_path: path.into() }
}

#[test]
fn cancelled_create_from_spec_releases_the_worker_before_the_index_writer() {
    let runtime = runtime();
    let service = service();
    let deadline = Deadline::none();
    let mut request = Request::new(create("new", ""));
    request.extensions_mut().insert(deadline.clone());
    let (writer_busy, contention) = tokio::sync::oneshot::channel();
    *service.registry.create_index_writer_busy.lock().unwrap() = Some(writer_busy);
    let held = service.registry.indexes.write().unwrap();
    let result = runtime.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), async {
            let call = service.create_index(request);
            tokio::pin!(call);
            tokio::select! {
                r = &mut call => panic!("CreateIndex finished before observing writer contention: {r:?}"),
                signal = contention => signal.expect("worker must report writer contention"),
            }
            deadline.trip();
            call.await
        })
        .await
    });
    drop(held);
    assert_eq!(
        result.expect("worker must report contention and return before unlock").unwrap_err().code(),
        Code::DeadlineExceeded
    );
    assert!(service.registry.resolve_index("new").is_err());
    let reply = runtime.block_on(service.create_index(Request::new(create("new", "")))).unwrap();
    assert_eq!(reply.into_inner().summary.unwrap().index_name, "new");
}

#[test]
fn snapshot_create_deadline_releases_the_worker_before_the_alias_writer() {
    let runtime = runtime();
    let service = service();
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-create-deadline-{}", std::process::id())));
    std::fs::create_dir_all(&dir).unwrap();
    service.registry.set_snapshot_dir(dir.to_path_buf());
    runtime.block_on(async {
        service.create_index(Request::new(create("source", ""))).await.unwrap();
        service
            .persist_index(Request::new(PersistIndexRequest { index_name: "source".into(), path: "saved".into() }))
            .await
            .unwrap();
    });
    let held = service.registry.aliases.write().unwrap();
    let mut request = Request::new(create("restored", "saved"));
    request.set_timeout(Duration::from_millis(100));
    let result =
        runtime.block_on(async { tokio::time::timeout(Duration::from_secs(2), service.create_index(request)).await });
    drop(held);
    assert_eq!(result.expect("worker must return before unlock").unwrap_err().code(), Code::DeadlineExceeded);
    assert!(service.registry.resolve_index("restored").is_err());
    let reply = runtime.block_on(service.create_index(Request::new(create("restored", "saved")))).unwrap();
    assert_eq!(reply.into_inner().summary.unwrap().index_name, "restored");
}
