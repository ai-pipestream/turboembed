//! Both profiles leave impossible dates in free text even when the
//! grammar parses a cue separately. Valid endpoints still bind.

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
    use Relation::{None as Plain, Since, Until};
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
            // `hasta` takes in the day it names, as `to` does (#4211).
            &[("hasta 2026-03-01", Lt, None, mar_second, Until)][..],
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

/// Dutch range words split the two ends. Only the valid day binds.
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
        let want: Vec<Row> = want.iter().map(|r| (r.0.to_owned(), r.1, r.2, r.3, r.4)).collect();
        assert_eq!(got, want, "{query}");
    }
}

/// Fully valid ranges keep one exact Range filter over the whole query.
#[test]
fn valid_ranges_keep_their_exact_filter() {
    use QueryComparisonOp::Range;
    use Relation::None as Plain;
    let jan_first = local("2026-01-01T00:00");
    let mar_second = local("2026-03-02T00:00");
    let feb_28 = local("2026-02-28T00:00");
    check(&[
        ("between 2026-01-01 and 2026-03-01", Range, jan_first, mar_second, Plain),
        ("from 2026-01-01 to 2026-03-01", Range, jan_first, mar_second, Plain),
        ("2026-01-01 to 2026-03-01", Range, jan_first, mar_second, Plain),
        ("2026-01-01 through 2026-03-01", Range, jan_first, mar_second, Plain),
        ("from 2026-02-28 until 2026-02-28", Range, feb_28, local("2026-03-01T00:00"), Plain),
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

// These queries only contain calendar values. Every surviving date needs a bound.
fn is_boundless(filter: &QueryFilter) -> bool {
    matches!(&filter.kind, FilterKind::Temporal(t) if t.start_epoch_seconds.is_none() && t.end_epoch_seconds.is_none())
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

#[test]
fn impossible_calendar_values_stay_free_in_both_profiles() {
    let english = on_2026_07_14();
    let spanish = spanish();
    let en = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    let es = spanish_profile();
    for (analyzer, profile, query, free) in [
        (&english, &en, "2026-02-30", "2026 02 30"),
        (&english, &en, "2026-02-30 or earlier", "2026 02 30 earlier"),
        (&english, &en, "2026-02-30 onwards", "2026 02 30 onwards"),
        (&english, &en, "before Feb 30", "Feb 30"),
        (&english, &en, "between Feb 30 and Feb 31", "Feb 30 Feb 31"),
        (&english, &en, "April 31 2026", "April 31 2026"),
        (&english, &en, "around April 31", "around April 31"),
        (&english, &en, "before June 31, 2026", "June 31 2026"),
        (&english, &en, "Apr. 31st 2026", "Apr 31st 2026"),
        (&english, &en, "31 April 2026", "31 April 2026"),
        (&english, &en, "31st of September 2026", "31st September 2026"),
        (&english, &en, "February 29 2026", "February 29 2026"),
        (&english, &en, "between 2026-02-30 and 2026-02-31", "2026 02 30 2026 02 31"),
        (&spanish, &es, "31 de abril de 2026", "31 abril 2026"),
        (&spanish, &es, "30 de febrero de 2026", "30 febrero 2026"),
        (&spanish, &es, "2026-02-30 o anterior", "2026 02 30 anterior"),
        (&spanish, &es, "alrededor de 2026-02-29", "alrededor 2026 02 29"),
        (&spanish, &es, "alrededor de 2026-02-30", "alrededor 2026 02 30"),
        (&spanish, &es, "cerca de 2026-02-30", "cerca 2026 02 30"),
        (&spanish, &es, "desde 2026-02-30 hasta 2026-02-31", "2026 02 30 2026 02 31"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
        assert_eq!(plan.free_text, free, "{query}");
        let doc = profile.analyze(query).unwrap();
        assert!(doc.filters.is_empty(), "{query}: {:?}", doc.filters);
        assert_eq!(doc.free_text, free, "{query}");
    }
}

#[test]
fn named_days_keep_only_independent_bounds_in_both_profiles() {
    let one = on_2026_07_14();
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    let midnight = |s| Some(DateTime::midnight(Date::parse(s).unwrap()).local_seconds());
    // No surface override means the filter covers the entire query.
    for (query, kept, free, start, end) in [
        ("between April 31 and May 2", Some("May 2"), "April 31", "2027-05-02", "2027-05-03"),
        ("café April 31 and May 2", Some("May 2"), "café April 31", "2027-05-02", "2027-05-03"),
        ("between April 29 and April 31", Some("April 29"), "April 31", "2027-04-29", "2027-04-30"),
        ("between April 29 and Apr. 31", Some("April 29"), "Apr 31", "2027-04-29", "2027-04-30"),
        ("between Feb 30 and June 2", Some("June 2"), "Feb 30", "2027-06-02", "2027-06-03"),
        ("between Feb 28 and Feb 29 2026", Some("Feb 28"), "Feb 29 2026", "2027-02-28", "2027-03-01"),
        ("31 April 2026 to June 3", Some("June 3"), "31 April 2026", "2027-06-03", "2027-06-04"),
        ("April 31, 2026 to June 3", Some("June 3"), "April 31 2026", "2027-06-03", "2027-06-04"),
        ("April 31 and 2026", Some("2026"), "April 31", "2026-01-01", "2027-01-01"),
        ("April 31 2026-05-02", Some("2026-05-02"), "April 31", "2026-05-02", "2026-05-03"),
        ("between Feb 26 and Feb 28", None, "", "2026-02-26", "2026-03-01"),
        ("April 29 2026", None, "", "2026-04-29", "2026-04-30"),
        ("around April 29", None, "", "2027-04-29", "2027-04-30"),
        ("between April 29 and May 2", None, "", "2026-04-29", "2026-05-03"),
        ("April", None, "", "2027-04-01", "2027-05-01"),
        ("April 2026", None, "", "2026-04-01", "2026-05-01"),
        ("2026", None, "", "2026-01-01", "2027-01-01"),
        ("May 31 2026", None, "", "2026-05-31", "2026-06-01"),
        ("Feb 29", None, "", "2028-02-29", "2028-03-01"),
        ("Feb 29 2028", None, "", "2028-02-29", "2028-03-01"),
    ] {
        let surface = kept.unwrap_or(query);
        let plan = one.analyze(query).unwrap();
        let doc = profile.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let [d] = doc.filters.as_slice() else { panic!("{query}: {:?}", doc.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        let FilterKind::Temporal(other) = &d.kind else { panic!("{query}: {d:?}") };
        assert_eq!(f.comparison, QueryComparisonOp::Range, "{query}");
        for (span, text, time) in [(f.span, &f.surface, t), (d.span, &d.surface, other)] {
            assert_eq!(&query[span.range()], surface, "{query}");
            assert_eq!(text, surface, "{query}");
            assert_eq!((time.start_epoch_seconds, time.end_epoch_seconds), (midnight(start), midnight(end)), "{query}");
            let relation = if query.starts_with("around") { Relation::Approx } else { Relation::None };
            assert_eq!(time.modifier.relation, relation, "{query}");
        }
        assert_eq!(plan.free_text, free, "{query}");
        assert_eq!(doc.free_text, free, "{query}");
        let residual: Vec<_> = doc.free_text_spans.iter().map(|s| &query[s.range()]).collect();
        assert_eq!(residual.join(" "), free, "{query}");
    }
}

#[test]
fn named_months_do_not_claim_numbers_already_used_elsewhere() {
    let one = on_2026_07_14();
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    for (query, surfaces, free) in [
        ("April 31 kg", &["April", "31 kg"][..], ""),
        ("April 31 days", &["April", "31 days"], ""),
        ("Feb 30 days", &["Feb", "30 days"], ""),
        ("between March and April 31 kg", &["between March and April", "31 kg"], ""),
        ("between March and April 31%", &["between March and April", "31%"], ""),
        ("between March and April 31 May 2026", &["between March and April", "31 May 2026"], ""),
        ("April 31 USD", &["April", "31 USD"], ""),
        ("April 31.5", &["April"], "31.5"),
        ("10:31 April", &["10:31", "April"], ""),
        ("April 31 May 2026", &["April", "31 May 2026"], ""),
        ("May 31 April", &["May 31", "April"], ""),
        ("May 30 Feb", &["May 30", "Feb"], ""),
        ("April 31 at 10:31", &["10:31"], "April 31"),
        ("April 31 and 3 kg", &["3 kg"], "April 31"),
    ] {
        let plan = one.analyze(query).unwrap();
        let doc = profile.analyze(query).unwrap();
        let spans: Vec<_> = plan.filters.iter().map(|f| &query[f.span.range()]).collect();
        let other: Vec<_> = doc.filters.iter().map(|f| &query[f.span.range()]).collect();
        assert_eq!(spans, surfaces, "{query}");
        assert_eq!(other, surfaces, "{query}");
        assert_eq!(plan.free_text, free, "{query}");
        assert_eq!(doc.free_text, free, "{query}");
    }
}

#[test]
fn valid_calendar_values_and_single_endpoints_bind_in_both_profiles() {
    use QueryComparisonOp::{Eq, Lt, Range};
    use Relation::{Approx, Before, None as Plain};
    use TimeKind::{Date as Day, DateRange, Duration, Set};
    let english = on_2026_07_14();
    let spanish = spanish();
    let en = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    let es = spanish_profile();
    let feb = local("2026-02-28T00:00");
    let mar = local("2026-03-01T00:00");
    let second = local("2026-03-02T00:00");
    for (analyzer, profile, query, surface, free, op, kind, relation, start, end) in [
        (
            &english,
            &en,
            "between Feb 30 and Mar 1",
            "Mar 1",
            "Feb 30",
            Range,
            Day,
            Plain,
            local("2027-03-01T00:00"),
            local("2027-03-02T00:00"),
        ),
        (
            &english,
            &en,
            "2026-02-30 to 2026-03-02",
            "2026-03-02",
            "2026 02 30",
            Range,
            DateRange,
            Plain,
            second,
            local("2026-03-03T00:00"),
        ),
        (&english, &en, "before Feb 28", "before Feb 28", "", Lt, DateRange, Before, None, local("2027-02-28T00:00")),
        (
            &english,
            &en,
            "between Feb 28 and Mar 1",
            "between Feb 28 and Mar 1",
            "",
            Range,
            DateRange,
            Plain,
            feb,
            second,
        ),
        (&english, &en, "2026-02-28", "2026-02-28", "", Range, DateRange, Plain, feb, mar),
        (&english, &en, "every monday", "every monday", "", Eq, Set, Plain, None, None),
        (&english, &en, "3 days", "3 days", "", Eq, Duration, Plain, None, None),
        (&spanish, &es, "cerca de 2026-02-28", "cerca de 2026-02-28", "", Range, Day, Approx, feb, mar),
        (&spanish, &es, "alrededor de 2026-02-28", "alrededor de 2026-02-28", "", Range, Day, Approx, feb, mar),
        (
            &spanish,
            &es,
            "desde 2026-02-28 hasta 2026-03-01",
            "desde 2026-02-28 hasta 2026-03-01",
            "",
            Range,
            DateRange,
            Plain,
            feb,
            second,
        ),
    ] {
        let expected = vec![(surface.to_owned(), op, start, end, relation)];
        assert_eq!(rows(analyzer, query), (expected, free.to_owned()), "{query}");
        let doc = profile.analyze(query).unwrap();
        let got: Vec<_> = doc.filters.iter().filter_map(temporal_row).collect();
        assert_eq!(got, [(surface.to_owned(), kind, relation, start, end)], "{query}");
        assert_eq!(doc.free_text, free, "{query}");
    }
}
