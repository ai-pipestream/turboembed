//! The text filters ignore case for every letter, not only ASCII, and the
//! span of a match is its byte range in the chunk text even when folding
//! changes a character's length.

use crate::proto::search::query_node::Clause;
use crate::proto::search::*;
use crate::search::clauses::{find_folded, fold};
use crate::search::retry_tests::{Client, doc, send, server_with_index};

/// The text `find_folded` matches for `needle` in `text`.
fn matched<'a>(text: &'a str, needle: &str) -> Option<&'a str> {
    find_folded(text, &fold(needle)).map(|(s, e)| &text[s..e])
}

#[test]
fn a_match_ignores_case_for_every_letter_and_maps_back_to_the_text() {
    let text = "Visit MUNICH and MÜNCHEN and ΑΘΉΝΑ and МОСКВА today";
    for (needle, want) in [
        ("munich", "MUNICH"),
        ("Munich", "MUNICH"),
        ("MÜNCHEN", "MÜNCHEN"),
        ("München", "MÜNCHEN"),
        ("münchen", "MÜNCHEN"),
        ("αθήνα", "ΑΘΉΝΑ"),
        ("МОСКВА", "МОСКВА"),
        ("москва", "МОСКВА"),
    ] {
        assert_eq!(matched(text, needle), Some(want), "{needle}");
    }
    assert_eq!(matched(text, "paris"), None);
}

#[test]
fn a_folding_that_changes_length_keeps_the_span_on_the_text() {
    // `ß` folds to `ss` and `İ` (two bytes) to `i̇` (three): the match is
    // found in the folding and its span still lands on whole characters of
    // the text, after the longer foldings before it.
    assert_eq!(matched("İİ Straße heute", "STRASSE"), Some("Straße"));
    assert_eq!(matched("İİ Straße heute", "heute"), Some("heute"));
    assert_eq!(matched("Maße", "ss"), Some("ß"), "a match inside one folding covers the character");
    // Final and medial sigma fold alike.
    assert_eq!(matched("ΟΔΥΣΣΕΥΣ", "οδυσσευς"), Some("ΟΔΥΣΣΕΥΣ"));
    assert_eq!(matched("", "a"), None);
    assert_eq!(matched("abc", ""), Some(""));
}

async fn contains(client: &mut Client, needle: &str) -> Vec<(u32, u32)> {
    let filter = FilterClause { contains_text: needle.into(), ..Default::default() };
    let req = SearchRequest {
        index_name: "f".into(),
        query_ast: Some(QueryNode { clause: Some(Clause::Filter(filter)) }),
        top_k: 10,
        ..Default::default()
    };
    let hits = client.search(req).await.unwrap().into_inner().hits;
    hits.iter()
        .flat_map(|h| h.attribution.iter().flat_map(|a| &a.matched_spans))
        .filter_map(|m| m.span.as_ref().map(|s| (s.start, s.end)))
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn contains_text_ignores_case_outside_ascii_too() {
    let (srv, mut client) = server_with_index("f").await;
    let text = "Visit MUNICH and İİ MÜNCHEN today";
    send(&mut client, vec![doc("f", "d1", text)]).await.unwrap();
    let at = |word: &str| {
        let s = text.find(word).unwrap();
        vec![(s as u32, (s + word.len()) as u32)]
    };
    assert_eq!(contains(&mut client, "munich").await, at("MUNICH"));
    assert_eq!(contains(&mut client, "MÜNCHEN").await, at("MÜNCHEN"));
    assert_eq!(contains(&mut client, "münchen").await, at("MÜNCHEN"));
    assert_eq!(contains(&mut client, "today").await, at("today"), "after a longer folding");
    assert!(contains(&mut client, "paris").await.is_empty());
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn natural_query_filters_fold_unicode_and_report_document_offsets() {
    let (srv, mut client) = server_with_index("f").await;
    let prefix = "Introduction. ";
    let text = "Introduction. Neural retrieval in İİ PARIſ.";
    let mut matching = doc("f", "matching", text);
    matching.chunks.push(ChunkInput {
        chunk_id: "matching#0".into(),
        span_start: prefix.len() as u32,
        span_end: text.len() as u32,
        ..Default::default()
    });
    send(&mut client, vec![matching, doc("f", "competing", "Neural retrieval in Berlin.")]).await.unwrap();

    let baseline = client
        .search(SearchRequest {
            index_name: "f".into(),
            natural_query: "neural retrieval".into(),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(baseline.hits.len(), 2);

    let response = client
        .search(SearchRequest {
            index_name: "f".into(),
            natural_query: "neural retrieval in Paris".into(),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert!(response.extracted_filters.iter().any(|f| f.kind == "place" && f.summary == "Paris"));
    assert_eq!(response.hits.len(), 1);
    assert_eq!(response.hits[0].chunk_id, "matching#0");
    let attribution = response.hits[0].attribution.as_ref().unwrap();
    let filter = attribution.matched_spans.iter().find(|m| m.source == "filter" && m.label == "Paris").unwrap();
    let start = text.find("PARIſ").unwrap();
    assert_eq!(filter.span, Some(SpanProto { start: start as u32, end: (start + "PARIſ".len()) as u32 }));
    srv.stop().await;
}
