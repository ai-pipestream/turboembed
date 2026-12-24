//! A count that closes a span of counts keeps the timestamp's relation
//! bound on both paths (#4869): English `2 through 3 days`, `2 thru 3
//! days`, `2 till 3 days`, `two or 3 days`, `2 -3 days` and `2 -- 3
//! days` before a timestamp read like the controls `2 to 3 days`,
//! `2 - 3 days` and `2 or 3 days`: the closing count is a plain
//! duration and the timestamp keeps `before`/`antes de`. Spanish `2 ó 3
//! días`, `2 hasta 3 días` and `siete u 8 días` read like `2 o 3 días`
//! and `7 u 8 días`. `u` joins counts only in Spanish text: English
//! `2 u 3 days before 2026-07-14T15:00` is one moved instant on both
//! paths, with `2 u` left as search text. A Dutch signed length reads as
//! a length beside `vanaf` and a full timestamp, a month, or a range of
//! days. The Spanish query reads `3 días antes de` a zoned timestamp
//! with no seconds as one moved instant, `antes de el` and `antes de
//! las` before a timestamp to the minute as the document does, and a
//! malformed seconds tail (`:3`, `:300`, `:30:15`, `:30+2`) the same on
//! both paths. Reference: 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::Relation;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// A mention's surface, the document's relation and the query's comparison.
type Want = (&'static str, Relation, QueryComparisonOp);

fn document(lang: &str) -> TimeAnnotator {
    match lang {
        "es" => TimeAnnotator::spanish(),
        "nl" => TimeAnnotator::dutch(),
        _ => TimeAnnotator::english(),
    }
}

fn query(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Every row must read `want` on both paths; every miss is listed.
fn check(lang: &str, rows: &[(&str, &[Want])]) {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let (document, query) = (document(lang), query(lang));
    let mut misses = Vec::new();
    for &(text, want) in rows {
        let times = document.find(text, ViewId::SOURCE, Some(reference));
        let doc: Vec<(&str, Relation)> =
            times.spans.iter().map(|(i, span)| (&text[span.range()], times.get(i).modifier.relation)).collect();
        let plan = query.analyze(text).unwrap();
        let filters: Vec<(&str, QueryComparisonOp)> = plan
            .filters
            .iter()
            .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
            .map(|f| (f.surface.as_str(), f.comparison))
            .collect();
        let want_doc: Vec<_> = want.iter().map(|&(s, r, _)| (s, r)).collect();
        let want_query: Vec<_> = want.iter().map(|&(s, _, op)| (s, op)).collect();
        if doc != want_doc || filters != want_query {
            misses.push(format!("{lang} {text:?}: document {doc:?}, query {filters:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// The query's free text, checked where the rows pin it.
fn free_text(lang: &str, rows: &[(&str, &str)]) {
    for &(text, want) in rows {
        let plan = query(lang).analyze(text).unwrap();
        assert_eq!(plan.free_text, want, "{lang} {text:?}");
    }
}

/// A count span before a timestamp keeps the relation's bound on both
/// paths, whatever word joins the two counts, and a spelled first count
/// or a dash run joins the span like the spaced controls.
#[test]
fn english_count_spans_before_a_timestamp_keep_the_bound() {
    use QueryComparisonOp::{Eq, Lt, Range};
    use Relation::{Before, None as Plain};
    const BOUND: Want = ("before 2026-07-14T15:00", Before, Lt);
    const COUNT: Want = ("3 days", Plain, Eq);
    check(
        "en",
        &[
            ("2 to 3 days before 2026-07-14T15:00", &[COUNT, BOUND]),
            ("2 - 3 days before 2026-07-14T15:00", &[COUNT, BOUND]),
            ("2 or 3 days before 2026-07-14T15:00", &[COUNT, BOUND]),
            ("2 through 3 days before 2026-07-14T15:00", &[COUNT, BOUND]),
            ("2 thru 3 days before 2026-07-14T15:00", &[COUNT, BOUND]),
            ("2 till 3 days before 2026-07-14T15:00", &[COUNT, BOUND]),
            ("two or 3 days before 2026-07-14T15:00", &[COUNT, BOUND]),
            ("2 -3 days before 2026-07-14T15:00", &[COUNT, BOUND]),
            ("2 -- 3 days before 2026-07-14T15:00", &[COUNT, BOUND]),
            // A dash with no count before it leaves the count whole.
            ("backup - 3 days before 2026-07-14T15:00", &[("3 days before 2026-07-14T15:00", Plain, Range)]),
        ],
    );
    free_text(
        "en",
        &[
            ("2 to 3 days before 2026-07-14T15:00", "2"),
            ("2 through 3 days before 2026-07-14T15:00", "2"),
            ("two or 3 days before 2026-07-14T15:00", "two"),
            ("2 -3 days before 2026-07-14T15:00", "2"),
            ("2 -- 3 days before 2026-07-14T15:00", "2"),
        ],
    );
}

/// `u` joins two counts only in Spanish text. In English text it is no
/// joining word: both paths read the plain counted move and leave `2 u`
/// as search text.
#[test]
fn u_joins_counts_only_in_spanish_text() {
    use QueryComparisonOp::Range;
    use Relation::None as Plain;
    const MOVED: Want = ("3 days before 2026-07-14T15:00", Plain, Range);
    check("en", &[("2 u 3 days before 2026-07-14T15:00", &[MOVED])]);
    free_text("en", &[("2 u 3 days before 2026-07-14T15:00", "2 u")]);
}

/// Spanish count spans before a timestamp keep the bound on both paths,
/// with the accented `ó`, `hasta`, and a spelled first count joined by
/// `u`, as the digit controls do.
#[test]
fn spanish_count_spans_before_a_timestamp_keep_the_bound() {
    use QueryComparisonOp::{Eq, Lt};
    use Relation::{Before, None as Plain};
    const ANTES: Want = ("antes de 2026-07-14T15:00", Before, Lt);
    check(
        "es",
        &[
            ("2 o 3 días antes de 2026-07-14T15:00", &[("3 días", Plain, Eq), ANTES]),
            ("2 ó 3 días antes de 2026-07-14T15:00", &[("3 días", Plain, Eq), ANTES]),
            ("2 hasta 3 días antes de 2026-07-14T15:00", &[("3 días", Plain, Eq), ANTES]),
            ("7 u 8 días antes de 2026-07-14T15:00", &[("8 días", Plain, Eq), ANTES]),
            ("siete u 8 días antes de 2026-07-14T15:00", &[("8 días", Plain, Eq), ANTES]),
        ],
    );
    free_text(
        "es",
        &[
            ("2 ó 3 días antes de 2026-07-14T15:00", "2 ó"),
            ("2 hasta 3 días antes de 2026-07-14T15:00", "2"),
            ("siete u 8 días antes de 2026-07-14T15:00", "siete u"),
        ],
    );
}

/// The Spanish query reads `3 días antes de` a zoned timestamp with no
/// seconds as one moved instant, as the document and the English query
/// do, and `antes de el`/`antes de las` before a timestamp to the
/// minute as the document does.
#[test]
fn spanish_moved_instant_and_articles_before_a_zoned_timestamp() {
    use QueryComparisonOp::{Lt, Range};
    use Relation::{Before, None as Plain};
    check(
        "es",
        &[
            ("3 días antes de 2026-07-14T15:00Z", &[("3 días antes de 2026-07-14T15:00Z", Plain, Range)]),
            ("antes de el 2026-07-14T15:00", &[("antes de el 2026-07-14T15:00", Before, Lt)]),
            ("antes de las 2026-07-14T15:00", &[("antes de las 2026-07-14T15:00", Before, Lt)]),
        ],
    );
    // A moved instant has no end in a document and one second in a query.
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let text = "3 días antes de 2026-07-14T15:00Z";
    let times = document("es").find(text, ViewId::SOURCE, Some(reference));
    let doc: Vec<_> = times.spans.iter().map(|(i, _)| (times.get(i).start, times.get(i).end)).collect();
    let plan = query("es").analyze(text).unwrap();
    let filters: Vec<_> = plan
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => Some((t.start_epoch_seconds, t.end_epoch_seconds)),
            _ => None,
        })
        .collect();
    assert_eq!(doc, [(Some(1_783_782_000), None)]);
    assert_eq!(filters, [(Some(1_783_782_000), Some(1_783_782_060))]);
}

/// A malformed seconds tail reads the valid ISO prefix on both paths,
/// the bad tail left as search text.
#[test]
fn malformed_seconds_tails_read_the_same_on_both_paths() {
    use QueryComparisonOp::Lt;
    use Relation::Before;
    check(
        "es",
        &[
            ("antes de 2026-07-14T15:00:3", &[("antes de 2026-07-14T15:00", Before, Lt)]),
            ("antes de 2026-07-14T15:00:300", &[("antes de 2026-07-14T15:00", Before, Lt)]),
            ("antes de 2026-07-14T15:00:30:15", &[("antes de 2026-07-14T15:00:30", Before, Lt)]),
            ("antes de 2026-07-14T15:00:30+2", &[("antes de 2026-07-14T15:00:30", Before, Lt)]),
        ],
    );
    free_text(
        "es",
        &[
            ("antes de 2026-07-14T15:00:3", "3"),
            ("antes de 2026-07-14T15:00:300", "300"),
            ("antes de 2026-07-14T15:00:30:15", "15"),
            ("antes de 2026-07-14T15:00:30+2", "2"),
        ],
    );
}

/// A Dutch signed length reads as a length beside `vanaf` and a full
/// timestamp, a month, or a range of days, on both paths.
#[test]
fn dutch_signed_lengths_read_beside_vanaf_on_both_paths() {
    use QueryComparisonOp::{Gt, Gte, Lt, Range};
    use Relation::{Less, More, None as Plain, Since};
    const RANGE: Want = ("vanaf 1 juli tot 1 september", Plain, Range);
    check(
        "nl",
        &[
            ("rit > 5 uur vanaf 2026-07-14T15:00", &[("> 5 uur", More, Gt), ("vanaf 2026-07-14T15:00", Since, Gte)]),
            ("rit > 5 uur vanaf juli", &[("> 5 uur", More, Gt), ("vanaf juli", Since, Gte)]),
            ("pauze > 30 minuten vanaf juli", &[("> 30 minuten", More, Gt), ("vanaf juli", Since, Gte)]),
            ("rit > 5 uur vanaf 1 juli tot 1 september", &[("> 5 uur", More, Gt), RANGE]),
            ("levertijd < 3 dagen vanaf 1 juli tot 1 september", &[("< 3 dagen", Less, Lt), RANGE]),
            ("garantie > 2 jaar vanaf 1 juli tot 1 september", &[("> 2 jaar", More, Gt), RANGE]),
        ],
    );
}
