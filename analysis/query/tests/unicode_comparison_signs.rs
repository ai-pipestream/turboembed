//! Unicode comparison signs (`≤`, `≥`, `⩽`, `⩾`) match their ASCII
//! equivalents (`<=`, `>=`) for dates, clocks, ISO timestamps, and durations
//! in both English and Spanish, with the same operator and boundary guards.

use turbo_analysis_layers::{DAY_SECONDS, Relation, TimeKind};
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

const DAY_MS: i64 = DAY_SECONDS * 1_000;
const HOUR_MS: i64 = 3_600 * 1_000;
const THREE_PM: Option<i64> = Some(54_000);

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

fn on_2026_07_14() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

fn spanish_on_2026_07_14() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn row(analyzer: &OnePassQueryAnalyzer, query: &str) -> Row {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    assert_eq!(&query[filter.span.range()], filter.surface, "{query:?}");
    (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation)
}

#[test]
fn unicode_signs_bound_english_dates_clocks_and_timestamps() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    use Relation::{After, Since, Until};

    let analyzer = on_2026_07_14();
    let iso_at = local("2026-07-14T15:00");
    let cases = [
        ("≤ 2016", "≤ 2016", Lt, None, local("2017-01-01T00:00"), Until),
        ("≤2016", "≤2016", Lt, None, local("2017-01-01T00:00"), Until),
        ("≥ 2016", "≥ 2016", Gte, local("2016-01-01T00:00"), None, Since),
        ("⩽ 2016", "⩽ 2016", Lt, None, local("2017-01-01T00:00"), Until),
        ("⩾ 2016", "⩾ 2016", Gte, local("2016-01-01T00:00"), None, Since),
        ("≥ tomorrow", "≥ tomorrow", Gte, local("2026-07-15T00:00"), None, Since),
        ("≤ tomorrow", "≤ tomorrow", Lt, None, local("2026-07-16T00:00"), Until),
        ("≤ 3pm", "≤ 3pm", Lte, None, THREE_PM, Until),
        ("≤3pm", "≤3pm", Lte, None, THREE_PM, Until),
        ("≥ 3pm", "≥ 3pm", Gte, THREE_PM, None, Since),
        ("⩽ 3pm", "⩽ 3pm", Lte, None, THREE_PM, Until),
        ("⩾ 3pm", "⩾ 3pm", Gte, THREE_PM, None, Since),
        ("≤ the 1990s", "≤ the 1990s", Lt, None, local("2000-01-01T00:00"), Until),
        ("≥ the 1990s", "≥ the 1990s", Gte, local("1990-01-01T00:00"), None, Since),
        ("≤ 2026-07-14T15:00", "≤ 2026-07-14T15:00", Lte, None, iso_at, Until),
        ("≥2026-07-14T15:00", "≥2026-07-14T15:00", Gte, iso_at, None, Since),
        ("flights at ≤ tomorrow", "≤ tomorrow", Lt, None, local("2026-07-16T00:00"), Until),
        ("flights at ≥ tomorrow", "≥ tomorrow", Gte, local("2026-07-15T00:00"), None, Since),
        ("not ≤ 3pm", "not ≤ 3pm", Gt, THREE_PM, None, After),
    ];
    let misses: Vec<String> = cases
        .into_iter()
        .filter_map(|(query, surface, op, start, end, rel)| {
            let got = row(&analyzer, query);
            let want = (surface.to_owned(), op, start, end, rel);
            (got != want).then(|| format!("{query}: got {got:?}, want {want:?}"))
        })
        .collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn unicode_signs_bound_spanish_dates_and_clocks() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    use Relation::{Since, Until};

    let analyzer = spanish_on_2026_07_14();
    let cases = [
        ("≤ 2016", "≤ 2016", Lt, None, local("2017-01-01T00:00"), Until),
        ("≥ mañana", "≥ mañana", Gte, local("2026-07-15T00:00"), None, Since),
        ("≤ el lunes", "≤ el lunes", Lt, None, local("2026-07-21T00:00"), Until),
        ("≥ el lunes", "≥ el lunes", Gte, local("2026-07-20T00:00"), None, Since),
        ("≤ las 9:30", "≤ las 9:30", Lte, None, Some(34_200), Until),
        ("≤ los 9:30", "≤ los 9:30", Lte, None, Some(34_200), Until),
        ("≥ las 9:30", "≥ las 9:30", Gte, Some(34_200), None, Since),
        ("⩽ las 9:30", "⩽ las 9:30", Lte, None, Some(34_200), Until),
        ("⩾ la 0:00", "⩾ la 0:00", Gte, Some(0), None, Since),
        ("lunes ≥ las 3", "lunes ≥ las 3", Gte, local("2026-07-20T03:00"), None, Since),
        ("lunes ≤ la 1", "lunes ≤ la 1", Lte, None, local("2026-07-20T01:00"), Until),
    ];
    let misses: Vec<String> = cases
        .into_iter()
        .filter_map(|(query, surface, op, start, end, rel)| {
            let got = row(&analyzer, query);
            let want = (surface.to_owned(), op, start, end, rel);
            (got != want).then(|| format!("{query}: got {got:?}, want {want:?}"))
        })
        .collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn unicode_signs_bound_english_and_spanish_durations() {
    use QueryComparisonOp::{Gt, Gte, Lte};
    use Relation::{After, Since, Until};

    let english = on_2026_07_14();
    let spanish = spanish_on_2026_07_14();
    for (analyzer, query, op, rel, duration_ms, start_inc, end_inc) in [
        (&english, "≤ 2 hours", Lte, Until, 2 * HOUR_MS, true, true),
        (&english, "≤2 hours", Lte, Until, 2 * HOUR_MS, true, true),
        (&english, "≥ 3 days", Gte, Since, 3 * DAY_MS, true, false),
        (&english, "⩽ 2 hours", Lte, Until, 2 * HOUR_MS, true, true),
        (&english, "⩾ 3 days", Gte, Since, 3 * DAY_MS, true, false),
        (&english, "not ≤ 2 hours", Gt, After, 2 * HOUR_MS, false, false),
        (&spanish, "≤ 2 horas", Lte, Until, 2 * HOUR_MS, true, true),
        (&spanish, "≥ 3 días", Gte, Since, 3 * DAY_MS, true, false),
        (&spanish, "⩽ 2 horas", Lte, Until, 2 * HOUR_MS, true, true),
        (&spanish, "⩾ 3 días", Gte, Since, 3 * DAY_MS, true, false),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
        assert_eq!(filter.surface, query, "{query}");
        assert_eq!(filter.comparison, op, "{query}");
        assert_eq!(t.kind, TimeKind::Duration, "{query}");
        assert_eq!(t.duration_ms, Some(duration_ms), "{query}");
        assert_eq!(t.modifier.relation, rel, "{query}");
        assert_eq!((t.start_inclusive, t.end_inclusive), (start_inc, end_inc), "{query}");
    }
}

#[test]
fn unicode_sign_guards_reject_glued_operators_line_breaks_and_wrong_articles() {
    use QueryComparisonOp::{Eq, Range};
    use Relation::None as Plain;

    let english = on_2026_07_14();
    let spanish = spanish_on_2026_07_14();
    for (analyzer, query, surface, op) in [
        (&english, "!≤ 2016", "2016", Range),
        (&english, "≤≤ 2016", "2016", Range),
        (&english, "-≥ 2016", "2016", Range),
        (&english, "<td>≤ 2016", "2016", Range),
        (&english, "≤\n2016", "2016", Range),
        (&english, "!≤ 2 hours", "2 hours", Eq),
        (&spanish, "!≥ el lunes", "lunes", Range),
        (&spanish, "≤ un 9:30", "9:30", Range),
        (&spanish, "turno ≤\r\nlas 15:00", "15:00", Range),
    ] {
        let got = row(analyzer, query);
        assert_eq!((got.0.as_str(), got.1, got.4), (surface, op, Plain), "{query}: {got:?}");
    }
    for query in ["≤ los 15.00", "≥ el 15.00"] {
        let plan = spanish.analyze(query).unwrap();
        assert!(
            !plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))),
            "{query}: {:?}",
            plan.filters
        );
    }
}
