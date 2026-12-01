//! A phrase hit's span is where the phrase matched, not the stretch from
//! the first to the last occurrence of any of its words.

use crate::proto::search::query_node::Clause;
use crate::proto::search::*;
use crate::search::retry_tests::{Client, doc, send, server_with_index, spec};

const TEXT: &str = "red apple pie was eaten slowly while the big red house stood near a green apple tree";

/// The text of `index` (whose one document is `text`) each hit's phrase
/// span covers.
async fn spans_in(client: &mut Client, index: &str, text: &str, terms: &[&str], slop: u32) -> Vec<String> {
    let phrase = PhraseClause { terms: terms.iter().map(|&t| t.into()).collect(), slop, top_k: 5 };
    let req = SearchRequest {
        index_name: index.into(),
        query_ast: Some(QueryNode { clause: Some(Clause::Phrase(phrase)) }),
        top_k: 10,
        ..Default::default()
    };
    let hits = client.search(req).await.unwrap().into_inner().hits;
    hits.iter()
        .flat_map(|h| h.attribution.iter().flat_map(|a| &a.matched_spans))
        .filter_map(|m| m.span.as_ref())
        .map(|s| text[s.start as usize..s.end as usize].to_owned())
        .collect()
}

async fn phrase_spans(client: &mut Client, terms: &[&str], slop: u32) -> Vec<String> {
    spans_in(client, "p", TEXT, terms, slop).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_phrase_span_is_the_phrase() {
    let (srv, mut client) = server_with_index("p").await;
    send(&mut client, vec![doc("p", "d1", TEXT)]).await.unwrap();
    assert_eq!(phrase_spans(&mut client, &["red", "house"], 0).await, ["red house"]);
    assert_eq!(phrase_spans(&mut client, &["green", "tree"], 1).await, ["green apple tree"]);
    assert_eq!(phrase_spans(&mut client, &["house", "red"], 2).await, ["red house"], "a reordered match");

    // A repeated word takes a token of its own for each copy, so the span
    // reaches the second `red`, and a chunk with one `red` is no hit.
    let text = "the big red blue red today";
    client.create_index(CreateIndexRequest { spec: Some(spec("q", 64)), load_from_path: String::new() }).await.unwrap();
    send(&mut client, vec![doc("q", "d1", text), doc("q", "d2", "one red blue two")]).await.unwrap();
    for slop in [0, 2] {
        assert_eq!(
            spans_in(&mut client, "q", text, &["red", "blue", "red"], slop).await,
            ["red blue red"],
            "slop {slop}"
        );
    }
    srv.stop().await;
}
