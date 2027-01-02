//! `input_tokens` on a rerank ModelInfer call: the tokens the call's own
//! pairs gave the model, alone and batched with another call.

use std::time::Duration;

use turbo::bundle::Bundle;
use turbo::tokenizer::Tokenizer;
use turbo_kserve::proto::ModelInferRequest;
use turbo_kserve::proto::infer_parameter::ParameterChoice;

use crate::request_batching::common::*;
use crate::request_batching::support::*;

/// A rerank call's `input_tokens` is every window of its own pairs
/// (`turbo_session_pair_tokens`): per window the pair's three specials,
/// the kept query and the window's slice of the passage. "query" and
/// "passage" are one token each in the tiny vocabulary, so the counts are
/// worked out by hand: with three query tokens, 26 of the 32 positions
/// are the passage's, so "passage passage" is one window of 3 + 3 + 2 = 8
/// and 45 passages are the windows 0..26 and 26..45, 32 + 25 = 57. A
/// stride of 13 adds 13..39, another 32. Two calls batched into one run
/// each answer the sum of their own pairs, as they do alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rerank_calls_answer_the_tokens_of_their_own_windows() {
    let bundle = make_rerank_bundle("PAIR_BERT");
    let tokenizer = Tokenizer::load(&Bundle::open(&bundle.0).unwrap()).unwrap();
    let (query, short, long) = ("query query query", "passage passage", "passage ".repeat(45));
    let s = serve_model(&bundle.0, 1, 0, vec![batching(Duration::from_secs(1))]).await;
    for (stride, by_hand) in [(0, [8, 57]), (13, [8, 89])] {
        let call = |id: &str, passages: &[&str]| -> ModelInferRequest {
            let mut req = rerank(id, query, passages);
            req.parameters = [("query_tokens", 8), ("max_tokens", 32), ("stride", stride)]
                .into_iter()
                .map(|(name, v)| (name.to_string(), int(v)))
                .collect();
            req
        };
        let passages: [&[&str]; 2] = [&[short], &[long.as_str(), short]];
        let reqs = passages.map(|p| call(if p.len() == 1 { "short" } else { "over-window" }, p));
        let want = [by_hand[0], by_hand[1] + by_hand[0]];
        for (p, want) in passages.iter().zip(want) {
            let windows: i64 = p
                .iter()
                .flat_map(|t| tokenizer.encode_pair(query, t, 8, 32, stride as u32).unwrap())
                .map(|w| w.ids.len() as i64)
                .sum();
            assert_eq!(windows, want, "stride {stride}, {p:?}: the tokenizer's own windows");
        }

        let unbatched = alone(&bundle.0, 0, &reqs).await;
        let before = passes(&s);
        let batched = together(&s, &reqs, None).await;
        assert_eq!(passes(&s) - before, 1.0, "stride {stride}: the two calls share one run");
        for ((a, b), (req, want)) in unbatched.iter().zip(&batched).zip(reqs.iter().zip(want)) {
            assert_eq!(input_tokens(a), want, "stride {stride}, {} alone", req.id);
            assert_eq!(input_tokens(b), want, "stride {stride}, {} batched", req.id);
            assert_same(b, a, &req.id);
        }
    }
    s.stop().await;
}

/// The `input_tokens` a successful call answered.
fn input_tokens(answered: &Answered) -> i64 {
    let resp = answered.as_ref().unwrap_or_else(|e| panic!("refused: {e:?}"));
    match resp.parameters.get("input_tokens").and_then(|p| p.parameter_choice.as_ref()) {
        Some(ParameterChoice::Int64Param(n)) => *n,
        other => panic!("input_tokens: {other:?} in {:?}", resp.parameters),
    }
}
