//! A relative period that bounds a range from above, or that follows
//! `until`, `till`, `hasta` or `tot`, takes in the whole period: the
//! filter ends at the start of the following period. A lower bound stays at
//! the period's start, and `before`, `antes de` and `voor` stay strictly
//! before it. Reference: Tuesday 2026-07-14, ISO weeks from Monday.

use turbo_analysis_layers::Relation;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Gte, Lt, Range};
use Relation::{Before, None as Whole, Since, Until};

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

/// Every row that differs, with the duration of a closed range checked
/// against its bounds.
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
        if let (Range, Some(s), Some(e)) = (op, start, end)
            && t.duration_ms != Some((local(e) - local(s)) * 1_000)
        {
            misses.push(format!("{lang} {query}: duration {:?}", t.duration_ms));
        }
    }
    misses
}

const MON_06: Option<&str> = Some("2026-07-06T00:00");
const JUL_01: Option<&str> = Some("2026-07-01T00:00");
const TODAY: Option<&str> = Some("2026-07-14T00:00");
const MON_20: Option<&str> = Some("2026-07-20T00:00");
const MON_27: Option<&str> = Some("2026-07-27T00:00");
const AUG_01: Option<&str> = Some("2026-08-01T00:00");
const SEP_01: Option<&str> = Some("2026-09-01T00:00");

#[test]
fn english_upper_bounds_take_in_the_whole_relative_period() {
    let rows: &[Want] = &[
        ("from last week to next week", "from last week to next week", Range, MON_06, MON_27, Whole),
        ("last week to next week", "last week to next week", Range, MON_06, MON_27, Whole),
        ("from last week until next week", "from last week until next week", Range, MON_06, MON_27, Whole),
        ("from last week through next week", "from last week through next week", Range, MON_06, MON_27, Whole),
        ("between last week and next week", "between last week and next week", Range, MON_06, MON_27, Whole),
        ("from july 1 to next week", "from july 1 to next week", Range, JUL_01, MON_27, Whole),
        ("between july 1 and next week", "between july 1 and next week", Range, JUL_01, MON_27, Whole),
        ("from today to next month", "from today to next month", Range, TODAY, SEP_01, Whole),
        ("from next week to next month", "from next week to next month", Range, MON_20, SEP_01, Whole),
        ("from today to next weekend", "from today to next weekend", Range, TODAY, MON_27, Whole),
        ("from today to this weekend", "from today to this weekend", Range, TODAY, MON_20, Whole),
        ("from today to next quarter", "from today to next quarter", Range, TODAY, Some("2027-01-01T00:00"), Whole),
        ("from today to next year", "from today to next year", Range, TODAY, Some("2028-01-01T00:00"), Whole),
        (
            "from last year to next year",
            "from last year to next year",
            Range,
            Some("2025-01-01T00:00"),
            Some("2028-01-01T00:00"),
            Whole,
        ),
        (
            "from 2020 to next decade",
            "from 2020 to next decade",
            Range,
            Some("2020-01-01T00:00"),
            Some("2040-01-01T00:00"),
            Whole,
        ),
        ("from today to tomorrow", "from today to tomorrow", Range, TODAY, Some("2026-07-16T00:00"), Whole),
        ("until next week", "until next week", Lt, None, MON_27, Until),
        ("till next week", "till next week", Lt, None, MON_27, Until),
        ("till next month", "till next month", Lt, None, SEP_01, Until),
        ("until next weekend", "until next weekend", Lt, None, MON_27, Until),
        ("until this week", "until this week", Lt, None, MON_20, Until),
        ("until next quarter", "until next quarter", Lt, None, Some("2027-01-01T00:00"), Until),
        ("until next year", "until next year", Lt, None, Some("2028-01-01T00:00"), Until),
        ("until next decade", "until next decade", Lt, None, Some("2040-01-01T00:00"), Until),
        ("until tomorrow", "until tomorrow", Lt, None, Some("2026-07-16T00:00"), Until),
        ("until the week after next", "until the week after next", Lt, None, Some("2026-08-03T00:00"), Until),
    ];
    let misses = misses("en", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn spanish_upper_bounds_take_in_the_whole_relative_period() {
    let rows: &[Want] = &[
        (
            "de la semana pasada a la próxima semana",
            "de la semana pasada a la próxima semana",
            Range,
            MON_06,
            MON_27,
            Whole,
        ),
        (
            "desde la semana pasada hasta la próxima semana",
            "desde la semana pasada hasta la próxima semana",
            Range,
            MON_06,
            MON_27,
            Whole,
        ),
        (
            "entre la semana pasada y la próxima semana",
            "entre la semana pasada y la próxima semana",
            Range,
            MON_06,
            MON_27,
            Whole,
        ),
        ("del 1 de julio a la próxima semana", "del 1 de julio a la próxima semana", Range, JUL_01, MON_27, Whole),
        ("desde hoy hasta el próximo mes", "desde hoy hasta el próximo mes", Range, TODAY, SEP_01, Whole),
        (
            "desde hoy hasta el próximo año",
            "desde hoy hasta el próximo año",
            Range,
            TODAY,
            Some("2028-01-01T00:00"),
            Whole,
        ),
        ("hasta la próxima semana", "hasta la próxima semana", Lt, None, MON_27, Until),
        ("hasta el mes que viene", "hasta el mes que viene", Lt, None, SEP_01, Until),
        ("hasta el próximo año", "hasta el próximo año", Lt, None, Some("2028-01-01T00:00"), Until),
        ("hasta mañana", "hasta mañana", Lt, None, Some("2026-07-16T00:00"), Until),
    ];
    let misses = misses("es", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn dutch_upper_bounds_take_in_the_whole_relative_period() {
    let rows: &[Want] = &[
        ("van vorige week tot volgende week", "van vorige week tot volgende week", Range, MON_06, MON_27, Whole),
        ("tussen vorige week en volgende week", "tussen vorige week en volgende week", Range, MON_06, MON_27, Whole),
        ("van 1 juli tot volgende week", "van 1 juli tot volgende week", Range, JUL_01, MON_27, Whole),
        ("van vandaag tot volgende maand", "van vandaag tot volgende maand", Range, TODAY, SEP_01, Whole),
        ("van vandaag tot volgend weekend", "van vandaag tot volgend weekend", Range, TODAY, MON_27, Whole),
        ("van vandaag tot volgend jaar", "van vandaag tot volgend jaar", Range, TODAY, Some("2028-01-01T00:00"), Whole),
        ("tot volgende week", "tot volgende week", Lt, None, MON_27, Until),
        ("tot volgende maand", "tot volgende maand", Lt, None, SEP_01, Until),
        ("tot volgend weekend", "tot volgend weekend", Lt, None, MON_27, Until),
        ("tot morgen", "tot morgen", Lt, None, Some("2026-07-16T00:00"), Until),
    ];
    let misses = misses("nl", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// Lower bounds, `before`, a period on its own, an explicit start and a
/// named date keep their readings.
#[test]
fn lower_bounds_strict_bounds_and_lone_periods_are_unchanged() {
    for (lang, rows) in [
        (
            "en",
            &[
                ("before next week", "before next week", Lt, None, MON_20, Before),
                ("by next week", "by next week", Lt, None, MON_20, Before),
                ("until the start of next week", "until the start of next week", Lt, None, MON_20, Before),
                ("until july 20", "until july 20", Lt, None, MON_20, Before),
                ("until next friday", "until next friday", Lt, None, Some("2026-07-24T00:00"), Before),
                ("from next week", "from next week", Gte, MON_20, None, Since),
                ("since next week", "since next week", Gte, MON_20, None, Since),
                ("next week", "next week", Range, MON_20, MON_27, Whole),
                (
                    "from may to the start of july",
                    "from may to the start of july",
                    Range,
                    Some("2026-05-01T00:00"),
                    JUL_01,
                    Whole,
                ),
            ][..],
        ),
        (
            "es",
            &[
                ("antes de la próxima semana", "antes de la próxima semana", Lt, None, MON_20, Before),
                ("desde la próxima semana", "desde la próxima semana", Gte, MON_20, None, Since),
                ("la próxima semana", "la próxima semana", Range, MON_20, MON_27, Whole),
                ("hasta julio", "hasta julio", Lt, None, JUL_01, Before),
            ][..],
        ),
        (
            "nl",
            &[
                ("voor volgende week", "voor volgende week", Lt, None, MON_20, Before),
                ("vanaf volgende week", "vanaf volgende week", Gte, MON_20, None, Since),
                ("volgende week", "volgende week", Range, MON_20, MON_27, Whole),
                ("tot juli", "tot juli", Lt, None, JUL_01, Before),
                ("tot augustus", "tot augustus", Lt, None, AUG_01, Before),
            ][..],
        ),
    ] {
        let misses = misses(lang, rows);
        assert!(misses.is_empty(), "{}", misses.join("\n"));
    }
}
