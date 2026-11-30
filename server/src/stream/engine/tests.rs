//! What the engine does with the queue a reader left it, at each end
//! of the input and with the client gone.

use tonic::Code;

use super::*;
use crate::proto::result::analyze_stream_response::Outcome as Answer;
use crate::stream::testing::read;
use crate::stream::{MAX_BATCH_LINGER, MAX_INFLIGHT_ITEMS_PER_STREAM};

type Answers = mpsc::Receiver<std::result::Result<AnalyzeStreamResponse, Status>>;

/// The engine run to its end over the queue the reader left for a
/// stream of two documents whose body ends in `end`. `client` is given
/// the answers' receiving end before the engine starts, to keep or to
/// drop. Returns the server's counts, and what the client kept.
async fn run(end: Option<Status>, client: impl FnOnce(Answers) -> Option<Answers>) -> (Arc<Shared>, Option<Answers>) {
    let (shared, work) = read(end).await;
    let (answers, answered) = mpsc::channel(8);
    let answered = client(answered);
    // The linger is one no test outlasts: what the engine dispatches
    // here it dispatches for the end of the input, never for a linger
    // that ran out on a slow machine.
    let config = Config {
        order: AnalyzeOrder::Input,
        window: MAX_INFLIGHT_ITEMS_PER_STREAM,
        linger: MAX_BATCH_LINGER,
        deadline: Deadline::none(),
    };
    let dead = Dead::new();
    Engine::new(shared.clone(), config).run(work, answers, dead.clone()).await;
    assert!(dead.is_set());
    (shared, answered)
}

#[tokio::test]
async fn a_cancelled_input_ends_the_stream_cancelled_and_nothing_is_dispatched() {
    let (shared, answered) = run(Some(Status::cancelled("reset")), Some).await;
    let mut answered = answered.unwrap();
    assert_eq!(answered.recv().await.unwrap().unwrap_err().code(), Code::Cancelled);
    assert!(answered.recv().await.is_none());
    assert_eq!(shared.stats().dispatched, 0);
    assert_eq!(shared.metrics.cancelled_before_exec(), 1);
}

#[tokio::test]
async fn a_half_closed_input_is_dispatched_once_and_both_documents_answer() {
    let (shared, answered) = run(None, Some).await;
    let mut answered = answered.unwrap();
    let a = answered.recv().await.unwrap().unwrap();
    assert_eq!(a.id, "a");
    assert!(!matches!(a.outcome, None | Some(Answer::Failure(_))), "{a:?}");
    let b = answered.recv().await.unwrap().unwrap();
    assert_eq!(b.id, "b");
    assert!(matches!(b.outcome, Some(Answer::Failure(_))), "{b:?}");
    assert!(answered.recv().await.is_none());
    let stats = shared.stats();
    assert_eq!((stats.dispatched, stats.cancelled), (1, 0));
    assert_eq!(shared.metrics.cancelled_before_exec(), 0);
}

/// A client that half-closed and then went away: the end of the input
/// and the closed answers are ready together, and the engine may take
/// either first. Whichever it takes, nothing is dispatched. Each round
/// is a new stream, so a dispatch that happens on one branch order
/// alone shows within the rounds.
#[tokio::test]
async fn nothing_is_dispatched_once_the_answers_are_closed() {
    for round in 0..300 {
        let (shared, _) = run(None, |answered| {
            drop(answered);
            None
        })
        .await;
        assert_eq!(shared.stats().dispatched, 0, "round {round}");
    }
}
