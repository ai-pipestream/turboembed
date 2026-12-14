//! Parity between the whole-text Spanish grammar and the query analyzer for
//! a spelled clock after a cached day phrase at a clause end. The query
//! window shows the grammar the word after the hour, so it tells a counted
//! noun (`hoy a las dos personas`, refused on both paths) from free prose
//! (`hoy a las dos puedes llamarme`, `hoy a las dos` on both paths), the
//! same delegation the digit window already makes for `hoy a las 2 puedes
//! llamarme`.

use turbo_analysis::ViewId;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload, TimeKind};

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

/// The issue rows: a spelled hour after a cached day keeps its clock before
/// free prose, alone and with a minute tail, and the digit and weekday
/// shapes agree. Exact surfaces, spans, bounds and free text are pinned.
#[test]
fn cached_day_spelled_clock_keeps_the_clock_before_free_prose() {
    let analyzer = on_2026_07_14();
    for (query, surface, start, seconds, free) in [
        ("hoy a las dos puedes llamarme", "hoy a las dos", "2026-07-14T02:00", 3600, "puedes llamarme"),
        ("hoy a las dos y media puedes llamarme", "hoy a las dos y media", "2026-07-14T02:30", 60, "puedes llamarme"),
        ("hoy a las dos y cuarto puedes llamarme", "hoy a las dos y cuarto", "2026-07-14T02:15", 60, "puedes llamarme"),
        ("hoy a las dos quiero comer", "hoy a las dos", "2026-07-14T02:00", 3600, "quiero comer"),
        ("hoy a las dos, puedes llamarme", "hoy a las dos", "2026-07-14T02:00", 3600, "puedes llamarme"),
        (
            "hoy a las dos de la tarde puedes llamarme",
            "hoy a las dos de la tarde",
            "2026-07-14T14:00",
            3600,
            "puedes llamarme",
        ),
        ("hoy a las 2 puedes llamarme", "hoy a las 2", "2026-07-14T02:00", 3600, "puedes llamarme"),
        ("lunes a las dos puedes llamarme", "lunes a las dos", "2026-07-20T02:00", 3600, "puedes llamarme"),
        (
            "lunes a las dos y media puedes llamarme",
            "lunes a las dos y media",
            "2026-07-20T02:30",
            60,
            "puedes llamarme",
        ),
        ("mañana a la una puedes llamarme", "mañana a la una", "2026-07-15T01:00", 3600, "puedes llamarme"),
        (
            "esta noche a las siete puedes llamarme",
            "esta noche a las siete",
            "2026-07-14T19:00",
            3600,
            "puedes llamarme",
        ),
        ("ayer a las doce puedes llamarme", "ayer a las doce", "2026-07-13T12:00", 3600, "puedes llamarme"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        let start = DateTime::parse(start).unwrap().local_seconds();
        assert_eq!(f.surface, surface, "{query}");
        assert_eq!(&query[f.span.range()], surface, "{query}");
        assert_eq!(t.kind, TimeKind::DateTime, "{query}");
        assert_eq!(f.comparison, QueryComparisonOp::Range, "{query}");
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(start), Some(start + seconds)), "{query}");
        assert_eq!(plan.free_text, free, "{query}");
    }
}

/// The refusal boundary stays where the grammar draws it: a counted noun
/// after the spelled hour leaves the day (or cached day phrase) alone.
#[test]
fn cached_day_spelled_clock_still_refuses_counted_nouns() {
    let analyzer = on_2026_07_14();
    for query in [
        "hoy a las dos personas",
        "hoy a las dos y media personas",
        "hoy a las dos y cuarto personas",
        "hoy a las dos menos diez personas",
        "hoy a las doce mesas",
        "hoy a la una persona",
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.surface, "hoy", "{query}");
        assert_eq!(&query[f.span.range()], "hoy", "{query}");
        assert_eq!(t.kind, TimeKind::Date, "{query}");
        assert_eq!(t.duration_ms, Some(86_400_000), "{query}");
    }
    let plan = analyzer.analyze("esta noche a las siete y media personas").unwrap();
    let [f] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{f:?}") };
    let start = DateTime::parse("2026-07-14T20:00").unwrap().local_seconds();
    let end = DateTime::parse("2026-07-15T00:00").unwrap().local_seconds();
    assert_eq!(f.surface, "esta noche");
    assert_eq!(t.kind, TimeKind::DateTimeRange);
    assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(start), Some(end)));
}

/// The issue rows plus the controls around them: digits, weekdays, comma
/// clause boundaries, time context after the hour, counted nouns, a second
/// day, address chunks the document lexer skips, and the nearby
/// (`cerca de`) rows the approximate gate accepts and refuses. Every row
/// reads the same on both paths.
#[test]
fn spelled_clock_rows_read_the_same_on_both_paths() {
    assert_parity(&[
        "hoy a las dos puedes llamarme",
        "hoy a las dos y media puedes llamarme",
        "hoy a las dos y cuarto puedes llamarme",
        "hoy a las 2 puedes llamarme",
        "lunes a las dos puedes llamarme",
        "lunes a las dos y media puedes llamarme",
        "mañana a la una puedes llamarme",
        "esta noche a las siete puedes llamarme",
        "ayer a las doce puedes llamarme",
        "hoy a las dos, puedes llamarme",
        "hoy a las dos con Ana",
        "hoy a las dos de la tarde puedes llamarme",
        "hoy a las dos mañana",
        "hoy a las dos quiero comer",
        "hoy a las dos personas",
        "hoy a las dos y media personas",
        "hoy a las 2 personas",
        "hoy a las doce mesas",
        "hoy a las dos https://x.example/personas",
        "hoy a las dos y media https://x.example/personas",
        "hoy a las dos personas://x",
        "hoy a las 2 https://x.example/personas",
        "hoy cerca de las dos y media",
        "cerca de las dos y media",
        "cerca de las dos y media personas",
        "hoy cerca de las 3 personas",
    ]);
}
