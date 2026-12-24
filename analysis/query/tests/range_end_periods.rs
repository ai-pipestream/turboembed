//! A relative period that bounds a range from above, or that follows
//! `until`, `till`, `til`, `hasta` or `tot`, takes in the whole period:
//! the filter ends at the start of the following period. A lower bound
//! stays at the period's start, and `before`, `antes de` and `voor` stay
//! strictly before it. The same cues, and `by`, take in a named day, and
//! the cues but not `by` a named month or year too, so `until X` and
//! `to X` agree. Reference: Tuesday 2026-07-14, ISO weeks from Monday.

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

/// Lower bounds, `before`, `by` before a relative period, a period on its
/// own, an explicit start and a clock keep their readings.
#[test]
fn lower_bounds_strict_bounds_and_lone_periods_are_unchanged() {
    for (lang, rows) in [
        (
            "en",
            &[
                ("before next week", "before next week", Lt, None, MON_20, Before),
                ("by next week", "by next week", Lt, None, MON_20, Before),
                ("until the start of next week", "until the start of next week", Lt, None, MON_20, Before),
                ("until tomorrow 3pm", "until tomorrow 3pm", Lt, None, Some("2026-07-15T15:00"), Before),
                ("by tomorrow 3pm", "by tomorrow 3pm", Lt, None, Some("2026-07-15T15:00"), Before),
                ("before july 20", "before july 20", Lt, None, MON_20, Before),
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
                ("antes del 20 de julio", "antes del 20 de julio", Lt, None, MON_20, Before),
            ][..],
        ),
        (
            "nl",
            &[
                ("voor volgende week", "voor volgende week", Lt, None, MON_20, Before),
                ("vanaf volgende week", "vanaf volgende week", Gte, MON_20, None, Since),
                ("volgende week", "volgende week", Range, MON_20, MON_27, Whole),
                ("voor 20 juli", "voor 20 juli", Lt, None, MON_20, Before),
            ][..],
        ),
    ] {
        let misses = misses(lang, rows);
        assert!(misses.is_empty(), "{}", misses.join("\n"));
    }
}

const JUL_21: Option<&str> = Some("2026-07-21T00:00");
const SAT_18: Option<&str> = Some("2026-07-18T00:00");
const SAT_25: Option<&str> = Some("2026-07-25T00:00");
const Y2028: Option<&str> = Some("2028-01-01T00:00");

#[test]
fn until_takes_in_a_named_day_month_or_year() {
    let rows: &[Want] = &[
        ("until july 20", "until july 20", Lt, None, JUL_21, Until),
        ("till july 20", "till july 20", Lt, None, JUL_21, Until),
        ("Until July 20", "Until July 20", Lt, None, JUL_21, Until),
        ("until july 20th 2026", "until july 20th 2026", Lt, None, JUL_21, Until),
        ("until july 20, please", "until july 20", Lt, None, JUL_21, Until),
        ("until\njuly 20", "until\njuly 20", Lt, None, JUL_21, Until),
        ("until friday", "until friday", Lt, None, SAT_18, Until),
        ("until next friday", "until next friday", Lt, None, SAT_25, Until),
        ("until july", "until july", Lt, None, AUG_01, Until),
        ("until 2027", "until 2027", Lt, None, Y2028, Until),
        ("until week 31", "until week 31", Lt, None, Some("2026-08-03T00:00"), Until),
        ("by friday", "by friday", Lt, None, SAT_18, Until),
        ("by july 20", "by july 20", Lt, None, JUL_21, Until),
        ("By Next Friday", "By Next Friday", Lt, None, SAT_25, Until),
    ];
    let misses = misses("en", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// `til` bounds a single point as `till` and `thru` do: it takes in a
/// named day, month or year, and joins a range as it did after #4067.
/// The en, es and nl profiles share this English cue.
#[test]
fn til_takes_in_a_named_day_month_or_year() {
    let jul_13 = Some("2026-07-13T00:00");
    let mut all = Vec::new();
    for (lang, rows) in [
        (
            "en",
            &[
                ("til friday", "til friday", Lt, None, SAT_18, Until),
                ("Til Friday", "Til Friday", Lt, None, SAT_18, Until),
                ("til next week", "til next week", Lt, None, MON_27, Until),
                ("til july 20", "til july 20", Lt, None, JUL_21, Until),
                ("til july", "til july", Lt, None, AUG_01, Until),
                ("til 2027", "til 2027", Lt, None, Y2028, Until),
                // The bound words `til` now reads like.
                ("till friday", "till friday", Lt, None, SAT_18, Until),
                ("thru friday", "thru friday", Lt, None, SAT_18, Until),
                // Range joining is unchanged.
                ("monday til friday", "monday til friday", Range, jul_13, SAT_18, Whole),
                ("from today til friday", "from today til friday", Range, TODAY, SAT_18, Whole),
                (
                    "from 5pm til 7pm",
                    "from 5pm til 7pm",
                    Range,
                    Some("1970-01-01T17:00"),
                    Some("1970-01-01T19:00"),
                    Whole,
                ),
            ][..],
        ),
        ("es", &[("til friday", "til friday", Lt, None, SAT_18, Until)]),
        ("nl", &[("til friday", "til friday", Lt, None, SAT_18, Until)]),
    ] {
        all.extend(misses(lang, rows));
    }
    assert!(all.is_empty(), "{}", all.join("\n"));
}

/// `til` takes in the end part of a period, as `till` does: the bound is
/// the end of the period, not the start of its end part.
#[test]
fn til_takes_in_the_end_part_of_a_period() {
    let y2027 = Some("2027-01-01T00:00");
    let mut all = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for (period, end) in [
            ("the end of the month", AUG_01),
            ("end of the month", AUG_01),
            ("the end of the week", MON_20),
            ("the end of next week", MON_27),
            ("the end of the year", y2027),
            ("the end of july", AUG_01),
            ("late july", AUG_01),
            ("the end of 2027", Y2028),
        ] {
            for cue in ["til", "till"] {
                let query = format!("open {cue} {period}");
                let plan = analyzer.analyze(&query).unwrap();
                let [filter] = plan.filters.as_slice() else {
                    all.push(format!("{lang} {query}: {:?}", plan.filters));
                    continue;
                };
                let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                    all.push(format!("{lang} {query}: {filter:?}"));
                    continue;
                };
                let got = (filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, plan.free_text.as_str());
                let want = (Lt, None, end.map(local), "open");
                if got != want || filter.surface != format!("{cue} {period}") {
                    all.push(format!("{lang} {query}: got {:?} {got:?}, want {want:?}", filter.surface));
                }
            }
        }
    }
    assert!(all.is_empty(), "{}", all.join("\n"));
}

/// `til` bounds a clock as `till` does, strictly before its time, and no
/// cue word is left in the free text.
#[test]
fn til_bounds_a_clock_like_till() {
    let five_pm = Some("1970-01-01T17:00");
    let mut all = Vec::new();
    for (lang, rows) in [
        (
            "en",
            &[
                ("open til 5pm", "til 5pm", Before, five_pm, "open"),
                ("open till 5pm", "till 5pm", Before, five_pm, "open"),
                ("til 5pm", "til 5pm", Before, five_pm, ""),
                ("till 5pm", "till 5pm", Before, five_pm, ""),
            ][..],
        ),
        ("es", &[("open til 5pm", "til 5pm", Before, five_pm, "open")][..]),
        ("nl", &[("open til 5pm", "til 5pm", Before, five_pm, "open")][..]),
    ] {
        let analyzer = analyzer(lang);
        for &(query, surface, relation, end, free) in rows {
            let plan = analyzer.analyze(query).unwrap();
            let [filter] = plan.filters.as_slice() else {
                all.push(format!("{lang} {query}: {:?}", plan.filters));
                continue;
            };
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                all.push(format!("{lang} {query}: {filter:?}"));
                continue;
            };
            let got = (filter.surface.as_str(), filter.comparison, t.end_epoch_seconds, t.modifier.relation);
            let want = (surface, Lt, end.map(local), relation);
            if got != want || plan.free_text != free {
                all.push(format!("{lang} {query}: got {got:?} free {:?}, want {want:?} free {free:?}", plan.free_text));
            }
        }
    }
    assert!(all.is_empty(), "{}", all.join("\n"));
}

/// `hasta` and `tot` take in a named day, month or year as `until` does.
#[test]
fn hasta_and_tot_take_in_a_named_day_month_or_year() {
    let mut all = Vec::new();
    for (lang, rows) in [
        (
            "es",
            &[
                ("hasta el 20 de julio", "hasta el 20 de julio", Lt, None, JUL_21, Until),
                ("Hasta El 20 De Julio", "Hasta El 20 De Julio", Lt, None, JUL_21, Until),
                ("hasta el viernes", "hasta el viernes", Lt, None, SAT_18, Until),
                ("hasta julio", "hasta julio", Lt, None, AUG_01, Until),
                ("hasta 2027", "hasta 2027", Lt, None, Y2028, Until),
            ][..],
        ),
        (
            "nl",
            &[
                ("tot 20 juli", "tot 20 juli", Lt, None, JUL_21, Until),
                ("Tot 20 Juli", "Tot 20 Juli", Lt, None, JUL_21, Until),
                ("tot vrijdag", "tot vrijdag", Lt, None, SAT_18, Until),
                ("tot juli", "tot juli", Lt, None, AUG_01, Until),
                ("tot augustus", "tot augustus", Lt, None, Some("2026-09-01T00:00"), Until),
                ("tot 2027", "tot 2027", Lt, None, Y2028, Until),
            ][..],
        ),
    ] {
        all.extend(misses(lang, rows));
    }
    assert!(all.is_empty(), "{}", all.join("\n"));
}

/// `by` takes in a relative day as it does a named one: a relative day
/// is a day, not a relative period.
#[test]
fn by_a_relative_day_takes_it_in() {
    let rows: &[Want] = &[
        ("by today", "by today", Lt, None, Some("2026-07-15T00:00"), Until),
        ("by tomorrow", "by tomorrow", Lt, None, Some("2026-07-16T00:00"), Until),
        ("By Tomorrow", "By Tomorrow", Lt, None, Some("2026-07-16T00:00"), Until),
        ("by yesterday", "by yesterday", Lt, None, Some("2026-07-14T00:00"), Until),
        ("by the day after tomorrow", "by the day after tomorrow", Lt, None, Some("2026-07-17T00:00"), Until),
        ("by next business day", "by next business day", Lt, None, Some("2026-07-16T00:00"), Until),
    ];
    let misses = misses("en", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// `by` takes in a named day but not a named month or year, and stays
/// strictly before a relative period.
#[test]
fn by_a_month_or_year_stays_before_it() {
    let rows: &[Want] = &[
        ("by july", "by july", Lt, None, JUL_01, Before),
        ("by 2027", "by 2027", Lt, None, Some("2027-01-01T00:00"), Before),
        ("by next week", "by next week", Lt, None, MON_20, Before),
    ];
    let misses = misses("en", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A point moved by whole days, weeks, months or years (`2 days from now`,
/// `the day after friday`) resolves to one day, so `until`, `hasta`, `tot`
/// and `by` take it in as they take in `tomorrow`, and as `<= 2 days from
/// now` and `to 2 days from now` do. A move with a clock part stays
/// before its point, and so does `before`.
#[test]
fn a_day_moved_by_whole_units_is_taken_in() {
    let jul = |d: &'static str| Some(d);
    let mut all = Vec::new();
    for (lang, rows) in [
        (
            "en",
            &[
                ("until 2 days from now", "until 2 days from now", Lt, None, jul("2026-07-17T00:00"), Until),
                ("till 2 days from now", "till 2 days from now", Lt, None, jul("2026-07-17T00:00"), Until),
                ("until 2 weeks from today", "until 2 weeks from today", Lt, None, jul("2026-07-29T00:00"), Until),
                ("until 3 days ago", "until 3 days ago", Lt, None, jul("2026-07-12T00:00"), Until),
                ("by 2 days from now", "by 2 days from now", Lt, None, jul("2026-07-17T00:00"), Until),
                ("by the day after today", "by the day after today", Lt, None, jul("2026-07-16T00:00"), Until),
                ("by the day after friday", "by the day after friday", Lt, None, jul("2026-07-19T00:00"), Until),
                ("by the day before july 20", "by the day before july 20", Lt, None, MON_20, Until),
                (
                    "by Monday two weeks from now",
                    "by Monday two weeks from now",
                    Lt,
                    None,
                    jul("2026-07-28T00:00"),
                    Until,
                ),
                (
                    "by the day after next month",
                    "by the day after next month",
                    Lt,
                    None,
                    jul("2026-09-02T00:00"),
                    Until,
                ),
                ("until 3 hours from now", "until 3 hours from now", Lt, None, jul("2026-07-14T03:00"), Before),
                (
                    "by 1 day and 2 hours from now",
                    "by 1 day and 2 hours from now",
                    Lt,
                    None,
                    jul("2026-07-15T02:00"),
                    Before,
                ),
                ("before 2 days from now", "before 2 days from now", Lt, None, jul("2026-07-16T00:00"), Before),
            ][..],
        ),
        (
            "es",
            &[
                ("hasta en 2 días", "hasta en 2 días", Lt, None, jul("2026-07-17T00:00"), Until),
                (
                    "hasta 2 días después de hoy",
                    "hasta 2 días después de hoy",
                    Lt,
                    None,
                    jul("2026-07-17T00:00"),
                    Until,
                ),
            ][..],
        ),
        (
            "nl",
            &[
                ("tot over 3 dagen", "tot over 3 dagen", Lt, None, jul("2026-07-18T00:00"), Until),
                ("tot 2 dagen na vandaag", "tot 2 dagen na vandaag", Lt, None, jul("2026-07-17T00:00"), Until),
            ][..],
        ),
    ] {
        all.extend(misses(lang, rows));
    }
    assert!(all.is_empty(), "{}", all.join("\n"));
}

/// `hasta` takes in a quarter or half written with its letter (`Q2 2020`,
/// `H1 2020`), as it does `el segundo trimestre de 2020` and as `until`
/// and `tot` do. `antes de` and a timestamp keep their bound at the start.
#[test]
fn hasta_takes_in_a_lettered_quarter_or_half() {
    let jul_2020 = Some("2020-07-01T00:00");
    let rows: &[Want] = &[
        ("hasta Q2 2020", "hasta Q2 2020", Lt, None, jul_2020, Until),
        ("Hasta Q2 2020", "Hasta Q2 2020", Lt, None, jul_2020, Until),
        ("hasta el Q2 2020", "hasta el Q2 2020", Lt, None, jul_2020, Until),
        ("hasta H1 2020", "hasta H1 2020", Lt, None, jul_2020, Until),
        ("hasta el segundo trimestre de 2020", "hasta el segundo trimestre de 2020", Lt, None, jul_2020, Until),
        ("antes de Q2 2020", "antes de Q2 2020", Lt, None, Some("2020-04-01T00:00"), Before),
        ("hasta 2026-07-20T15:00", "hasta 2026-07-20T15:00", Lt, None, Some("2026-07-20T15:00"), Before),
    ];
    let misses = misses("es", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
