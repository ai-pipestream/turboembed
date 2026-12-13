//! A web-address chunk the lexer skips does not join two times in the
//! document grammar, and the one-pass query analyzer reads the same rows
//! with the same spans (#3870). A chunk without `://` and a plain gap are
//! controls whose rows do not change, and a year outside the chunk keeps
//! its reading.
use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, OnePassQueryAnalyzer, StructuredFilterPayload};

/// Each temporal mention as its surface and UTF-8 byte span, in text order.
fn document(text: &str) -> Vec<(String, usize, usize)> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let times = TimeAnnotator::english().find(text, ViewId::SOURCE, Some(reference));
    times.spans.iter().map(|(_, s)| (text[s.range()].to_owned(), s.start as usize, s.end as usize)).collect()
}

fn query(analyzer: &OnePassQueryAnalyzer, text: &str) -> Vec<(String, usize, usize)> {
    let plan = analyzer.analyze(text).unwrap();
    plan.filters
        .iter()
        .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
        .map(|f| {
            assert_eq!(&text[f.span.range()], f.surface, "{text:?}");
            (f.surface.clone(), f.span.start as usize, f.span.end as usize)
        })
        .collect()
}

#[test]
fn a_skipped_address_chunk_does_not_bridge_two_times() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    for (text, want) in [
        ("meet at 3pm https://x.example/a?b=2016 tomorrow", &[("3pm", 8, 11), ("tomorrow", 39, 47)][..]),
        ("meet at 3pm x.example/a?b=2016 tomorrow", &[("3pm", 8, 11), ("=2016", 25, 30), ("tomorrow", 31, 39)][..]),
        ("meet at 3pm gap 2016 tomorrow", &[("3pm", 8, 11), ("2016", 16, 20), ("tomorrow", 21, 29)][..]),
        ("a https://x.example/a?b=2016 2017", &[("2017", 29, 33)][..]),
    ] {
        let want: Vec<_> = want.iter().map(|&(surface, start, end)| (surface.to_owned(), start, end)).collect();
        assert_eq!(document(text), want, "{text}");
        assert_eq!(query(&analyzer, text), want, "{text}");
    }
}
