//! Parity between the whole-text Spanish grammar and the query analyzer
//! when a bare-hour window meets a web-address chunk the document lexer
//! skips. The document never lexes the chunk, so the clock in `hoy a las
//! dos https://x.example/personas` survives; the query tokenizer cuts the
//! chunk into tokens, and a window that showed the grammar one of them
//! lost the clock. The window now stops before the chunk, and a spelled
//! hour before it counts as standing at the clause end.

use turbo_analysis::ViewId;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, StructuredFilterPayload};

fn on_2026_07_14() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language("es")
        .build()
        .unwrap()
}

/// The surface of each temporal filter the query path keeps.
fn query_surfaces(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<String> {
    analyzer
        .analyze(query)
        .unwrap()
        .filters
        .iter()
        .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
        .map(|f| f.surface.clone())
        .collect()
}

/// The text of each mention the whole-text Spanish grammar reads at the
/// same reference.
fn document_mentions(text: &str) -> Vec<String> {
    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let times = TimeAnnotator::spanish().with_reference(reference).find(text, ViewId::SOURCE, Some(reference));
    times.spans.iter().map(|(_, span)| text[span.range()].to_owned()).collect()
}

/// Every row must read the same on both paths.
fn assert_parity(rows: &[&str]) {
    let analyzer = on_2026_07_14();
    let misses: Vec<String> = rows
        .iter()
        .filter_map(|&row| {
            let (query, document) = (query_surfaces(&analyzer, row), document_mentions(row));
            (query != document).then(|| format!("{row}: query {query:?}, document {document:?}"))
        })
        .collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// The issue rows that carry a day anchor keep their clock through a
/// skipped address chunk, spelled or in digits, alone, halved, minus
/// minutes, and with text after the chunk. A chunk whose first fragment
/// spells a count noun (`personas://x`) used to refuse the clock the
/// document keeps.
#[test]
fn a_bare_hour_window_stops_before_a_skipped_address_chunk() {
    assert_parity(&[
        "hoy a las dos https://x.example/personas",
        "hoy a las dos y media https://x.example/personas",
        "hoy a las 2 https://x.example/personas",
        "hoy a las 2 y media https://x.example/personas",
        "hoy a las 2 menos diez https://x.example/personas",
        "hoy a las 2 menos cuarto https://x.example/personas",
        "lunes a las 2 https://x.example/personas",
        "hoy a las 2 https://x.example/personas y mañana",
        "hoy a las 2 personas://x",
        "hoy a las dos personas://x",
    ]);
}

/// The controls: an explicit clock and a glued meridiem read through the
/// chunk, a real noun after the hour still refuses it, a free-text
/// follower still keeps it, and a signed window refuses or keeps exactly
/// as the document refuses or keeps.
#[test]
fn an_address_chunk_does_not_change_the_clock_controls() {
    assert_parity(&[
        "a las 15:00 https://x.example/personas",
        "a las 3 pm https://x.example/personas",
        "hoy a las 2:00 https://x.example/personas",
        "hoy a las dos personas",
        "hoy a las 2 personas",
        "a las 2 personas",
        "hoy a las 2",
        "hoy a las dos y media personas",
        "hoy a las 2 puedes llamarme",
        "fecha https://x.example/la mañana",
        "hoy > las 2 https://x.example/personas",
        "hoy > las 2 y media https://x.example/personas",
        "hoy > las 2 en punto https://x.example/x",
        "hoy > las 2 p m https://x.example/x",
    ]);
}

/// A bare hour with no anchor opens no query window at all, with an
/// address chunk after it exactly as with a counted noun (`a las 2
/// personas`) or free text: the trigger gate, not the peek, bounds the
/// query path here. The document grammar skips the chunk and still reads
/// the clock; those rows stay listed against the issue.
#[test]
fn an_unanchored_bare_hour_before_an_address_opens_no_query_window() {
    let analyzer = on_2026_07_14();
    for row in [
        "a las 2 https://x.example/personas",
        "a las 2 https://x.example/en punto",
        "a las 2 https://x.example/y media",
        "a las 2 https://x.example/menos diez",
    ] {
        assert_eq!(query_surfaces(&analyzer, row), query_surfaces(&analyzer, "a las 2 personas"), "{row}");
    }
    assert_eq!(query_surfaces(&analyzer, "a las 2 https://x.example/personas y mañana"), ["mañana"]);
    for (row, mentions) in [
        ("a las 2 https://x.example/personas", &["2"][..]),
        ("a las 2 https://x.example/en punto", &["2"][..]),
        ("a las 2 https://x.example/y media", &["2"][..]),
        ("a las 2 https://x.example/menos diez", &["2"][..]),
        ("a las 2 https://x.example/personas y mañana", &["2", "mañana"][..]),
    ] {
        assert_eq!(document_mentions(row), mentions, "{row}");
    }
}

/// A clock kept before a chunk carries the checked bounds, in naive
/// seconds on the reference day, and a span that slices back to its
/// surface without naming the chunk.
#[test]
fn a_clock_kept_before_a_chunk_carries_the_reference_day_bounds() {
    let analyzer = on_2026_07_14();
    let row = "hoy a las dos https://x.example/personas";
    let plan = analyzer.analyze(row).unwrap();
    let clocks: Vec<_> =
        plan.filters.iter().filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))).collect();
    assert_eq!(clocks.len(), 1, "{row}: {clocks:?}");
    let f = clocks[0];
    let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{f:?}") };
    assert_eq!(&row[f.span.range()], f.surface, "{row}");
    assert!(!f.surface.contains("x.example"), "{row}: {}", f.surface);
    assert_eq!(
        (t.start_epoch_seconds, t.end_epoch_seconds, t.start_inclusive, t.end_inclusive),
        (Some(1_783_994_400), Some(1_783_998_000), true, false),
        "{row}: {t:?}"
    );
}
