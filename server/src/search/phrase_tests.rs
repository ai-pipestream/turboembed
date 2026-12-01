//! A phrase hit's span is where the phrase matched, not the stretch from
//! the first to the last occurrence of any of its words.

use crate::proto::search::query_node::Clause;
use crate::proto::search::*;
use crate::search::retry_tests::{Client, doc, send, server_with_index};

const TEXT: &str = "red apple pie was eaten slowly while the big red house stood near a green apple tree";

/// The text each hit's phrase span covers.
async fn phrase_spans(client: &mut Client, terms: &[&str], slop: u32) -> Vec<String> {
    let phrase = PhraseClause { terms: terms.iter().map(|&t| t.into()).collect(), slop, top_k: 5 };
    let req = SearchRequest {
        index_name: "p".into(),
        query_ast: Some(QueryNode { clause: Some(Clause::Phrase(phrase)) }),
        top_k: 10,
        ..Default::default()
    };
    let hits = client.search(req).await.unwrap().into_inner().hits;
    hits.iter()
        .flat_map(|h| h.attribution.iter().flat_map(|a| &a.matched_spans))
        .filter_map(|m| m.span.as_ref())
        .map(|s| TEXT[s.start as usize..s.end as usize].to_owned())
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_phrase_span_is_the_phrase() {
    let (srv, mut client) = server_with_index("p").await;
    send(&mut client, vec![doc("p", "d1", TEXT)]).await.unwrap();
    assert_eq!(phrase_spans(&mut client, &["red", "house"], 0).await, ["red house"]);
    assert_eq!(phrase_spans(&mut client, &["green", "tree"], 1).await, ["green apple tree"]);
    assert_eq!(phrase_spans(&mut client, &["house", "red"], 2).await, ["red house"], "a reordered match");
    srv.stop().await;
}
