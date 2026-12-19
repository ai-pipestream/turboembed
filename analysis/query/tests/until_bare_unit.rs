//! `until`, `till`, `hasta` and `tot` before a bare `the <unit>` decline
//! the bound when the next words go on naming it: the longer point reads
//! with the cue on its full span, or alone with no cue. A bare unit with
//! no such continuation still bounds. Reference: Tuesday 2026-07-14, ISO
//! weeks from Monday.

use turbo_analysis_layers::Relation;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Lt, Range};
use Relation::{None as Whole, Until};

type Want = (&'static str, &'static str, QueryComparisonOp, Option<&'static str>, Option<&'static str>, Relation);

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Every row that differs from its one temporal filter.
fn misses(lang: &str, rows: &[Want]) -> Vec<String> {
    let analyzer = analyzer(lang);
    let mut misses = Vec::new();
    for &(query, surface, op, start, end, relation) in rows {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else {
            misses.push(format!("{lang} {query}: {:?}", plan.filters));
            continue;
        };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else {
            misses.push(format!("{lang} {query}: {filter:?}"));
            continue;
        };
        let got = (
            filter.surface.as_str(),
            filter.comparison,
            t.start_epoch_seconds,
            t.end_epoch_seconds,
            t.modifier.relation,
        );
        let want = (surface, op, start.map(local), end.map(local), relation);
        if got != want {
            misses.push(format!("{lang} {query}: got {got:?}, want {want:?}"));
        }
    }
    misses
}

const MON_20: Option<&str> = Some("2026-07-20T00:00");
const MON_27: Option<&str> = Some("2026-07-27T00:00");
const AUG_03: Option<&str> = Some("2026-08-03T00:00");
const AUG_01: Option<&str> = Some("2026-08-01T00:00");
const OCT_01: Option<&str> = Some("2026-10-01T00:00");
const NOV_01: Option<&str> = Some("2026-11-01T00:00");
const Y_2008: Option<&str> = Some("2008-01-01T00:00");
const Y_2009: Option<&str> = Some("2009-01-01T00:00");
const Y_2027: Option<&str> = Some("2027-01-01T00:00");

#[test]
fn english_until_before_a_named_unit_reads_the_longer_point() {
    let rows: &[Want] = &[
        ("until the month of october", "october", Range, OCT_01, NOV_01, Whole),
        ("until the week 31", "until the week 31", Lt, None, AUG_03, Until),
        ("until the year 2008", "until the year 2008", Lt, None, Y_2009, Until),
        ("until the week", "until the week", Lt, None, MON_20, Until),
        ("until the month", "until the month", Lt, None, AUG_01, Until),
        ("till the month of october", "october", Range, OCT_01, NOV_01, Whole),
    ];
    let misses = misses("en", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn english_until_before_the_week_after_reads_nothing() {
    let analyzer = analyzer("en");
    for query in ["until the week after", "till the week after", "the week after"] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
    }
}

#[test]
fn dutch_tot_before_a_named_unit_reads_the_longer_point() {
    let rows: &[Want] = &[
        ("tot de week 31", "week 31", Range, MON_27, AUG_03, Whole),
        ("tot het jaar 2008", "jaar 2008", Range, Y_2008, Y_2009, Whole),
        ("tot de maand van oktober", "oktober", Range, OCT_01, NOV_01, Whole),
        ("tot de week", "tot de week", Lt, None, MON_20, Until),
        ("tot het jaar", "tot het jaar", Lt, None, Y_2027, Until),
        ("tot week 31", "tot week 31", Lt, None, AUG_03, Until),
    ];
    let misses = misses("nl", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn spanish_hasta_before_a_named_unit_reads_the_longer_point() {
    let rows: &[Want] = &[
        ("hasta la semana 31", "hasta la semana 31", Lt, None, AUG_03, Until),
        ("hasta el año 2008", "hasta el año 2008", Lt, None, Y_2009, Until),
        ("hasta el mes de octubre", "octubre", Range, OCT_01, NOV_01, Whole),
        ("hasta la semana", "hasta la semana", Lt, None, MON_20, Until),
        ("hasta el mes", "hasta el mes", Lt, None, AUG_01, Until),
    ];
    let misses = misses("es", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A number that names no unit after its article (no rule numbers a
/// month, and no year has week 60) does not go on naming it, so `tot`
/// keeps its bound, as `tot en met` does.
#[test]
fn dutch_tot_before_a_number_that_names_no_unit_keeps_the_bound() {
    let rows: &[Want] = &[
        ("tot de maand 10", "tot de maand", Lt, None, AUG_01, Until),
        ("tot de maand 1", "tot de maand", Lt, None, AUG_01, Until),
        ("tot de week 60", "tot de week", Lt, None, MON_20, Until),
    ];
    let misses = misses("nl", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
