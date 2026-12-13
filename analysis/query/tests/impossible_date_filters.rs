//! Unanchored temporal rows refuse their bound-style cues in both public
//! profiles: a relation, an approximation, or a range on an operand with
//! no epoch bound and no duration stands as no filter, so the mention
//! stays free text, while valid halves, valid rows, Set schedules and
//! durations keep their exact filters. Plain unresolved dates carry no
//! cue and keep their prior row, the class tracked separately.

use turbo_analysis_layers::{Date, DateTime, Relation, TimeKind};
use turbo_query::StructuredFilterPayload;
use turbo_query::{FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, QueryFilter};

/// The surface, comparison, bounds and relation of a temporal filter.
type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

type Case = (&'static str, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

fn on_2026_07_14() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

fn spanish() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn dutch() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn spanish_profile() -> QueryAnalysisProfile {
    QueryAnalysisProfile::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// The one-pass profile's temporal rows and free text for a query.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                Some((f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation))
            }
            _ => None,
        })
        .collect();
    (rows, plan.free_text)
}

/// The query's one temporal filter, as a row.
fn row(analyzer: &OnePassQueryAnalyzer, query: &str) -> Row {
    let (rows, _) = rows(analyzer, query);
    assert_eq!(rows.len(), 1, "{query}: {rows:?}");
    rows.into_iter().next().unwrap()
}

/// Each query must be one filter over the whole query; every miss is listed.
fn check(cases: &[Case]) {
    let analyzer = on_2026_07_14();
    let misses: Vec<String> = cases
        .iter()
        .filter_map(|&(query, comparison, start, end, relation)| {
            let got = row(&analyzer, query);
            let want = (query.to_owned(), comparison, start, end, relation);
            (got != want).then(|| format!("{query}: got {got:?}, want {want:?}"))
        })
        .collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A range with an impossible date at either end binds nothing as a
/// whole: no boundless filter stands, and the valid half keeps its exact
/// Range beside the free text, in English and Spanish.
#[test]
fn a_range_with_an_impossible_end_keeps_only_the_valid_half() {
    use QueryComparisonOp::{Gte, Lt, Range};
    use Relation::{Before, None as Plain, Since};
    let jan_first = local("2026-01-01T00:00");
    let jan_second = local("2026-01-02T00:00");
    let mar_first = local("2026-03-01T00:00");
    let mar_second = local("2026-03-02T00:00");
    let english = on_2026_07_14();
    for (analyzer, query, free, want) in [
        (
            &english,
            "between 2026-01-01 and 2026-02-30",
            "2026 02 30",
            &[("2026-01-01", Range, jan_first, jan_second, Plain)][..],
        ),
        (
            &english,
            "between 2026-02-30 and 2026-03-01",
            "2026 02 30",
            &[("2026-03-01", Range, mar_first, mar_second, Plain)][..],
        ),
        (
            &english,
            "from 2026-02-30 to 2026-03-01",
            "2026 02 30",
            &[("2026-03-01", Range, mar_first, mar_second, Plain)][..],
        ),
        (
            &english,
            "2026-01-01 to 2026-02-30",
            "2026 02 30",
            &[("2026-01-01", Range, jan_first, jan_second, Plain)][..],
        ),
        (&english, "2026-01-01 - 2026-02-30", "2026 02 30", &[("2026-01-01", Range, jan_first, jan_second, Plain)][..]),
        (
            &english,
            "2026-01-01 through 2026-02-30",
            "2026 02 30",
            &[("2026-01-01", Range, jan_first, jan_second, Plain)][..],
        ),
        (
            &spanish(),
            "desde 2026-02-30 hasta 2026-03-01",
            "2026 02 30",
            &[("hasta 2026-03-01", Lt, None, mar_first, Before)][..],
        ),
        (
            &spanish(),
            "desde 2026-01-01 hasta 2026-02-30",
            "2026 02 30",
            &[("desde 2026-01-01", Gte, jan_first, None, Since)][..],
        ),
    ] {
        let (got, got_free) = rows(analyzer, query);
        let want: Vec<Row> = want.iter().map(|r| (r.0.to_owned(), r.1, r.2, r.3, r.4)).collect();
        assert_eq!(got, want, "{query}");
        assert_eq!(got_free, free, "{query}");
    }
}

/// Dutch range words split the two ends on their own: each valid end
/// keeps its exact day Range, no boundless filter stands, and the
/// impossible end stays a plain unresolved date, the class tracked
/// separately.
#[test]
fn dutch_ranges_read_apart_with_the_valid_half_kept() {
    use QueryComparisonOp::Range;
    use Relation::None as Plain;
    let jan_first = local("2026-01-01T00:00");
    let jan_second = local("2026-01-02T00:00");
    let mar_first = local("2026-03-01T00:00");
    let mar_second = local("2026-03-02T00:00");
    for (query, want) in [
        ("tussen 2026-01-01 en 2026-02-30", &[("2026-01-01", Range, jan_first, jan_second, Plain)][..]),
        ("van 2026-02-30 tot 2026-03-01", &[("2026-03-01", Range, mar_first, mar_second, Plain)][..]),
    ] {
        let (got, _) = rows(&dutch(), query);
        let boundless = got.iter().filter(|r| r.2.is_none() && r.3.is_none()).count();
        assert_eq!(boundless, 1, "{query}: one plain unresolved date stays, got {got:?}");
        for want in want {
            let want: Row = (want.0.to_owned(), want.1, want.2, want.3, want.4);
            assert!(got.contains(&want), "{query}: {want:?} not in {got:?}");
        }
    }
}

/// Fully valid ranges keep one exact Range filter over the whole query.
#[test]
fn valid_ranges_keep_their_exact_filter() {
    use QueryComparisonOp::Range;
    use Relation::None as Plain;
    let jan_first = local("2026-01-01T00:00");
    let mar_second = local("2026-03-02T00:00");
    let feb_eighth = local("2026-02-28T00:00");
    check(&[
        ("between 2026-01-01 and 2026-03-01", Range, jan_first, mar_second, Plain),
        ("from 2026-01-01 to 2026-03-01", Range, jan_first, mar_second, Plain),
        ("2026-01-01 to 2026-03-01", Range, jan_first, mar_second, Plain),
        ("2026-01-01 through 2026-03-01", Range, jan_first, mar_second, Plain),
        ("from 2026-02-28 until 2026-02-28", Range, feb_eighth, local("2026-03-01T00:00"), Plain),
    ]);
    assert_eq!(
        row(&spanish(), "desde 2026-01-01 hasta 2026-03-01"),
        ("desde 2026-01-01 hasta 2026-03-01".to_owned(), Range, jan_first, mar_second, Plain)
    );
}

/// An impossible date never resolves to an epoch bound, and `around` or
/// `circa` around it binds nothing: no filter stands and the whole query
/// stays free text. The non-leap `2026-02-29` never resolves either.
#[test]
fn approximation_of_an_impossible_date_leaves_free_text() {
    let english = on_2026_07_14();
    for (analyzer, query, free) in [
        (&english, "around 2026-02-30", "around 2026 02 30"),
        (&english, "circa 2026-02-30", "circa 2026 02 30"),
        (&english, "around 2026-02-29", "around 2026 02 29"),
        (&english, "meetings around 2026-02-30", "meetings around 2026 02 30"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
        assert_eq!(plan.free_text, free, "{query}");
    }
}

/// Spanish reads the approximation cue apart from the date, so the cue
/// stays free text and the boundless Approx row still binds nothing: no
/// filter may carry the Approx relation.
#[test]
fn spanish_approximation_of_an_impossible_date_refuses_the_approx_row() {
    for query in ["alrededor de 2026-02-30", "cerca de 2026-02-30", "alrededor de 2026-02-29"] {
        let plan = spanish().analyze(query).unwrap();
        assert!(
            plan.filters.iter().all(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => t.modifier.relation != Relation::Approx,
                _ => true,
            }),
            "{query}: {:?}",
            plan.filters
        );
        assert!(plan.free_text.contains("alrededor") || plan.free_text.contains("cerca"), "{query}");
    }
}

/// An approximation on a resolvable date is unchanged: comparison, bounds,
/// relation and exact span stay, in English and in Spanish.
#[test]
fn approximation_of_a_valid_date_keeps_its_bound() {
    use QueryComparisonOp::Range;
    use Relation::Approx;
    let day = local("2026-02-28T00:00");
    let next_day = local("2026-03-01T00:00");
    check(&[
        ("around 2026-02-28", Range, day, next_day, Approx),
        ("circa 2026-02-28", Range, day, next_day, Approx),
        ("around 2028-02-29", Range, local("2028-02-29T00:00"), local("2028-03-01T00:00"), Approx),
    ]);
    assert_eq!(
        row(&spanish(), "alrededor de 2026-02-28"),
        ("alrededor de 2026-02-28".to_owned(), Range, day, next_day, Approx)
    );
    assert_eq!(
        row(&spanish(), "cerca de 2026-02-28"),
        ("cerca de 2026-02-28".to_owned(), Range, day, next_day, Approx)
    );
}

/// A cue the grammar leaves on a schedule or a duration is unchanged, and
/// a valid clock stays approximate next to schedule words.
#[test]
fn approximation_keeps_set_schedules_and_durations() {
    let english = on_2026_07_14();
    for (analyzer, query, surface, kind, relation, free) in [
        (&english, "around 5pm every day", "5pm every day", TimeKind::Set, Relation::None, "around"),
        (&english, "around 3 hours", "3 hours", TimeKind::Duration, Relation::None, "around"),
        (&english, "circa 3 hours", "3 hours", TimeKind::Duration, Relation::None, "circa"),
        (&spanish(), "cerca de las dos semanas", "dos semanas", TimeKind::Duration, Relation::None, "cerca"),
        (&spanish(), "alrededor de 5pm every day", "alrededor de 5pm", TimeKind::Time, Relation::Approx, "every day"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
        assert_eq!(filter.surface, surface, "{query}");
        assert_eq!(&query[filter.span.range()], surface, "{query}");
        assert_eq!(t.kind, kind, "{query}");
        assert_eq!(t.modifier.relation, relation, "{query}");
        assert_eq!(plan.free_text, free, "{query}");
    }
}

/// A temporal filter row of the document profile as (surface, kind,
/// relation, start, end).
type ProfileRow = (String, TimeKind, Relation, Option<i64>, Option<i64>);

fn temporal_row(filter: &QueryFilter) -> Option<ProfileRow> {
    let FilterKind::Temporal(t) = &filter.kind else { return None };
    Some((filter.surface.clone(), t.kind, t.modifier.relation, t.start_epoch_seconds, t.end_epoch_seconds))
}

/// Whether a temporal row's cue binds nothing: no epoch bound, no
/// duration, and a bound-style cue (a relation, an approximation, or a
/// range kind). A plain unresolved date carries no cue and does not count.
fn is_boundless(filter: &QueryFilter) -> bool {
    let FilterKind::Temporal(t) = &filter.kind else { return false };
    if t.kind == TimeKind::Set
        || t.start_epoch_seconds.is_some()
        || t.end_epoch_seconds.is_some()
        || t.duration_ms.is_some()
    {
        return false;
    }
    t.kind == TimeKind::DateRange
        || matches!(
            t.modifier.relation,
            Relation::Before
                | Relation::Until
                | Relation::Since
                | Relation::After
                | Relation::More
                | Relation::Less
                | Relation::Approx
        )
}

/// The second public profile runs the document pipeline through
/// `extract/temporals.rs` instead of the one-pass binding, and it refuses
/// the same boundless rows.
#[test]
fn the_document_profile_refuses_unanchored_bound_cues() {
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    for query in [
        "after 2026-02-30",
        "2026-02-30 or later",
        "after the 2026-02-30",
        ">= the 2026-02-30",
        "between 2026-01-01 and 2026-02-30",
        "between 2026-02-30 and 2026-03-01",
        "from 2026-02-30 to 2026-03-01",
        "2026-01-01 to 2026-02-30",
        "around 2026-02-30",
        "circa 2026-02-30",
    ] {
        let plan = profile.analyze(query).unwrap();
        let boundless: Vec<_> = plan.filters.iter().filter(|f| is_boundless(f)).collect();
        assert!(boundless.is_empty(), "{query}: {boundless:?}");
    }
    for query in ["después del 2026-02-30", "desde 2026-02-30 hasta 2026-03-01", "alrededor de 2026-02-30"] {
        let plan = spanish_profile().analyze(query).unwrap();
        let boundless: Vec<_> = plan.filters.iter().filter(|f| is_boundless(f)).collect();
        assert!(boundless.is_empty(), "{query}: {boundless:?}");
    }
}

/// The valid half of a mixed range keeps its exact filter in the document
/// profile, and fully valid ranges, approximations and relations keep
/// theirs.
#[test]
fn the_document_profile_keeps_valid_halves_and_valid_rows() {
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    let jan_first = local("2026-01-01T00:00");
    let jan_second = local("2026-01-02T00:00");
    let mar_first = local("2026-03-01T00:00");
    let mar_second = local("2026-03-02T00:00");
    for (query, want) in [
        (
            "between 2026-01-01 and 2026-02-30",
            &[("2026-01-01", TimeKind::DateRange, Relation::None, jan_first, jan_second)][..],
        ),
        (
            "between 2026-02-30 and 2026-03-01",
            &[("2026-03-01", TimeKind::DateRange, Relation::None, mar_first, mar_second)][..],
        ),
        (
            "from 2026-02-30 to 2026-03-01",
            &[("2026-03-01", TimeKind::DateRange, Relation::None, mar_first, mar_second)][..],
        ),
        ("2026-01-01 to 2026-02-30", &[("2026-01-01", TimeKind::DateRange, Relation::None, jan_first, jan_second)][..]),
        (
            "between 2026-01-01 and 2026-03-01",
            &[("between 2026-01-01 and 2026-03-01", TimeKind::DateRange, Relation::None, jan_first, mar_second)][..],
        ),
        ("after 2026-02-28", &[("after 2026-02-28", TimeKind::DateRange, Relation::After, mar_first, None)][..]),
        (
            "around 2026-02-28",
            &[("around 2026-02-28", TimeKind::Date, Relation::Approx, local("2026-02-28T00:00"), mar_first)][..],
        ),
    ] {
        let plan = profile.analyze(query).unwrap();
        let temporal: Vec<_> = plan.filters.iter().filter_map(temporal_row).collect();
        let want: Vec<_> = want.iter().map(|r| (r.0.to_owned(), r.1, r.2, r.3, r.4)).collect();
        assert_eq!(temporal, want, "{query}");
    }
}

/// Schedules and durations keep their rows in the document profile.
#[test]
fn the_document_profile_keeps_schedules_and_durations() {
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    for (query, kind) in [("after 5pm every day", TimeKind::Set), ("more than 3 days", TimeKind::Duration)] {
        let plan = profile.analyze(query).unwrap();
        let temporal: Vec<_> = plan.filters.iter().filter_map(temporal_row).collect();
        assert_eq!(temporal.len(), 1, "{query}: {temporal:?}");
        assert_eq!(temporal[0].1, kind, "{query}");
    }
}
