//! Streamed corpus training abandons unpublished artifacts on disconnect.
use std::time::Duration;

use turbo_scratch::Scratch;

use crate::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use crate::proto::training::streaming_training_request::Part;
use crate::proto::training::streaming_training_start::Job;
use crate::proto::training::streaming_training_update::Update;
use crate::proto::training::turbo_training_service_client::TurboTrainingServiceClient;
use crate::proto::training::*;
use crate::proto::vocabulary::ListVocabulariesRequest;
use crate::proto::vocabulary::turbo_vocabulary_service_client::TurboVocabularyServiceClient;
use crate::search::exec_tests::tiny_embed;
use crate::{Serve, Server};

/// Bounds a hang, not a speed: the job's distillation alone takes about 7 s
/// in a debug build on a busy four-core machine.
const WATCHDOG: Duration = Duration::from_secs(60);

fn upload() -> impl tokio_stream::Stream<Item = StreamingTrainingRequest> {
    let corpus = CorpusTraining {
        vocabulary: Some(CorpusVocabulary { lowercase: true, min_term_frequency: 1, ..Default::default() }),
        model: Some(TrainStaticModelRequest {
            name: "learned".into(),
            teacher: "tiny-embed".into(),
            pca_dims: 16,
            max_length: 32,
            ..Default::default()
        }),
        index: Some(CorpusIndex { index_name: "articles".into(), ..Default::default() }),
    };
    let parts = [
        Part::Start(StreamingTrainingStart { job: Some(Job::Corpus(corpus)) }),
        Part::Document(CorpusDocument { doc_id: "a".into(), text: "The scans show clear weather.".into() }),
        Part::Document(CorpusDocument { doc_id: "b".into(), text: "Neuroimaging reads the scans.".into() }),
    ];
    tokio_stream::iter(parts.map(|p| StreamingTrainingRequest { part: Some(p) }))
}

#[test]
fn dropping_the_corpus_stream_while_waiting_for_writer_guards() {
    disconnect_at_publication(false);
}

#[test]
fn dropping_the_corpus_stream_while_waiting_for_a_turn() {
    disconnect_at_publication(true);
}

fn disconnect_at_publication(wait_for_turn: bool) {
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let dir =
        Scratch::at(std::env::temp_dir().join(format!("turbo-corpus-publish-{wait_for_turn}-{}", std::process::id())));
    let training = dir.join("training");
    let config = Serve {
        admin: true,
        training: Some(training.clone()),
        vocabulary: Some(dir.join("vocab")),
        ..Serve::default()
    };
    let (srv, mut client, mut vocab) = rt.block_on(async {
        let srv = Server::start("127.0.0.1:0".parse().unwrap(), vec![tiny_embed()], MAX, config).await.unwrap();
        srv.load().await.unwrap();
        let at = format!("http://{}", srv.local_addr());
        let client = TurboTrainingServiceClient::connect(at.clone()).await.unwrap();
        let vocab = TurboVocabularyServiceClient::connect(at).await.unwrap();
        (srv, client, vocab)
    });
    let admission = &srv.search_registry.admission;
    let other_turn = wait_for_turn.then(|| admission.try_turn().unwrap());
    let (busy, contended) = tokio::sync::oneshot::channel();
    if !wait_for_turn {
        *srv.search_registry.publish_writer_busy.lock().unwrap() = Some(busy);
    }
    // A reader allows the upload's early namespace check, but blocks the final writer.
    let held = srv.search_registry.indexes.read().unwrap();
    let mut live = rt.block_on(async {
        let mut response = client.streaming_training(upload()).await.unwrap().into_inner();
        tokio::time::timeout(WATCHDOG, async {
            let waiting = async {
                if wait_for_turn {
                    // The other turn has not gated readers. Only this publisher can be queued here.
                    while admission.held_back.load(super::SeqCst) == 0 {
                        tokio::time::sleep(Duration::from_millis(1)).await;
                    }
                } else {
                    contended.await.unwrap();
                }
            };
            tokio::pin!(waiting);
            loop {
                tokio::select! {
                    () = &mut waiting => break,
                    update = response.message() => assert!(update.unwrap().is_some(), "job ended before publication"),
                }
            }
        })
        .await
        .expect("worker must reach the expected publication wait");
        assert!(training.join("learned").is_dir());
        drop(response);
        tokio::time::timeout(Duration::from_secs(3), async {
            while std::fs::read_dir(&training).unwrap().next().is_some() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("cancelled job must remove its model before writer unlock");
        assert!(
            vocab.list_vocabularies(ListVocabulariesRequest {}).await.unwrap().into_inner().vocabularies.is_empty()
        );
        assert!(!held.contains_key("articles"));
        assert!(srv.hold("learned").is_err());
        assert!(srv.hold("tiny-embed").is_ok());
        assert_eq!(admission.turn_taken.load(super::SeqCst), wait_for_turn);
        assert!(!admission.holding.load(super::SeqCst), "the cancelled job left readers held back");
        assert_eq!(admission.held_back.load(super::SeqCst), 0, "the cancelled job is still counted as waiting");
        // Admission of a fresh upload proves the cancelled worker gave back its
        // training slot before we release the registry. Only BUSY is transient.
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                match client.streaming_training(upload()).await {
                    Err(status)
                        if status
                            .metadata()
                            .get("turbo-code")
                            .and_then(|v| v.to_str().ok())
                            .and_then(|s| s.parse::<i32>().ok())
                            == Some(crate::api::TURBO_E_BUSY) =>
                    {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                    result => break result.unwrap().into_inner(),
                }
            }
        })
        .await
        .expect("worker must free the slot before writer unlock")
    });
    drop(other_turn);
    drop(held);
    rt.block_on(async {
        let mut kept = None;
        // A turn that is never given back would park this job for good: fail
        // instead of hanging.
        tokio::time::timeout(WATCHDOG, async {
            while let Some(update) = live.message().await.unwrap() {
                if let Some(Update::Corpus(done)) = update.update {
                    assert!(kept.replace(done).is_none());
                }
            }
        })
        .await
        .expect("the live job must publish once the registry is released");
        let done = kept.expect("a live stream must receive its publication receipt");
        assert_eq!(done.index_name, "articles");
        assert_eq!(done.indexed_documents, 2);
        assert!(done.vocabulary_created);
        let stored = vocab.list_vocabularies(ListVocabulariesRequest {}).await.unwrap().into_inner().vocabularies;
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].artifact_id, done.vocabulary_artifact_id);
        assert!(srv.search_registry.resolve_index("articles").is_ok());
        assert!(srv.hold("learned").is_ok());
        srv.stop().await;
    });
}

#[test]
fn cancellation_on_either_side_of_the_vocabulary_commit() {
    use std::cell::Cell;

    use crate::api::{Failure, TURBO_E_RUNTIME};
    use crate::search::registry::{HybridIndex, SearchRegistry};
    use crate::search::retry_tests::spec;
    use crate::state::State;

    let registry = SearchRegistry::new();
    let state = State::new(vec![], vec![]);
    let index = || HybridIndex::empty(&state, spec("new", 64)).unwrap();
    let cancelled = || Failure::new(TURBO_E_RUNTIME, 0, "cancelled");
    // The first check under the writers succeeds; the client leaves before
    // the check immediately preceding the vocabulary commit.
    let checked_under_writer = Cell::new(false);
    let result = registry.publish_after(
        index(),
        || {
            if registry.indexes.try_read().is_err() && checked_under_writer.replace(true) {
                return Err(cancelled());
            }
            Ok(())
        },
        || panic!("must not store the vocabulary after cancellation"),
    );
    assert!(checked_under_writer.get());
    assert!(result.is_err());
    assert!(registry.resolve_index("new").is_err());

    let alive = Cell::new(true);
    registry
        .publish_after(
            index(),
            || alive.get().then_some(()).ok_or_else(cancelled),
            || {
                // Once the store commits, the index must follow even if the client leaves.
                assert!(registry.admission.turn_taken.load(super::SeqCst));
                alive.set(false);
                Ok(())
            },
        )
        .unwrap();
    assert!(!alive.get());
    assert!(registry.resolve_index("new").is_ok());
}

#[test]
fn a_vocabulary_store_that_fails_publishes_no_index() {
    use crate::api::{Failure, TURBO_E_INTERNAL};
    use crate::search::registry::{HybridIndex, SearchRegistry};
    use crate::search::retry_tests::spec;
    use crate::state::State;

    let registry = SearchRegistry::new();
    let state = State::new(vec![], vec![]);
    let index = HybridIndex::empty(&state, spec("new", 64)).unwrap();
    let failed = registry
        .publish_after(index, || Ok(()), || Err(Failure::new(TURBO_E_INTERNAL, 0, "the store cannot be written")))
        .unwrap_err();
    assert_eq!((failed.code, failed.message.as_str()), (TURBO_E_INTERNAL, "the store cannot be written"));
    assert!(registry.resolve_index("new").is_err(), "an index was published without its vocabulary");
    assert!(!registry.admission.turn_taken.load(super::SeqCst));
}
