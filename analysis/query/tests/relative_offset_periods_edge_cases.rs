//! Edge-case coverage for adjacent bare relative offsets, Dutch
//! `miljoen` counts and a day that lies in the offset's period. Read on
//! Tuesday 2026-07-14.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryProfileBuilder, StructuredFilterPayload, TimeGrain, TimeKind,
};

type Row = (String, TimeKind, Option<i64>, Option<i64>, TimeGrain);

fn reference() -> Date {
    Date::new(2026, 7, 14).unwrap()
}

fn day(s: &str) -> Option<i64> {
    if let Some(rest) = s.strip_prefix('-') {
        let mut p = rest.split('-');
        let y = -(p.next().unwrap().parse::<i32>().unwrap());
        let m = p.next().unwrap().parse::<u8>().unwrap();
        let d = p.next().unwrap().parse::<u8>().unwrap();
        return Some(Date::new(y, m, d).unwrap().epoch_day() * 86_400);
    }
    Some(DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds())
}

fn one_pass(language: &str, query: &str) -> Vec<Row> {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_reference_date(reference())
        .with_default_language(language)
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .into_iter()
        .filter_map(|f| match f.payload {
            StructuredFilterPayload::Temporal(t) => {
                Some((f.surface, t.kind, t.start_epoch_seconds, t.end_epoch_seconds, t.grain))
            }
            _ => None,
        })
        .collect()
}

/// The same filters through the English query profile.
fn profile(query: &str) -> Vec<Row> {
    let profile = QueryProfileBuilder::new().with_reference_date(reference()).build().unwrap();
    let analysis = profile.analyze(query).unwrap();
    analysis
        .temporal_filters()
        .map(|(f, t)| (f.surface.clone(), t.kind, t.start_epoch_seconds, t.end_epoch_seconds, t.grain))
        .collect()
}

/// Two bare period offsets side by side each keep their own period rather
/// than the first collapsing to a single day before the second settles.
#[test]
fn adjacent_bare_offsets_each_keep_their_period() {
    for (query, first, f_start, f_end, f_grain, second, s_start, s_end, s_grain) in [
        (
            "a month ago in a week",
            "a month ago",
            "2026-06-01",
            "2026-07-01",
            TimeGrain::Month,
            "in a week",
            "2026-07-20",
            "2026-07-27",
            TimeGrain::Week,
        ),
        (
            "in a week a month ago",
            "in a week",
            "2026-07-20",
            "2026-07-27",
            TimeGrain::Week,
            "a month ago",
            "2026-06-01",
            "2026-07-01",
            TimeGrain::Month,
        ),
        (
            "a month ago a week ago",
            "a month ago",
            "2026-06-01",
            "2026-07-01",
            TimeGrain::Month,
            "a week ago",
            "2026-07-06",
            "2026-07-13",
            TimeGrain::Week,
        ),
    ] {
        let rows = one_pass("en", query);
        assert_eq!(rows.len(), 2, "{query}: {rows:?}");
        assert_eq!(
            (rows[0].0.as_str(), rows[0].1, rows[0].2, rows[0].3, rows[0].4),
            (first, TimeKind::DateRange, day(f_start), day(f_end), f_grain),
            "{query} first"
        );
        assert_eq!(
            (rows[1].0.as_str(), rows[1].1, rows[1].2, rows[1].3, rows[1].4),
            (second, TimeKind::DateRange, day(s_start), day(s_end), s_grain),
            "{query} second"
        );
    }
}

/// Dutch `miljoen` counts as a written count alongside `duizend`.
#[test]
fn dutch_miljoen_offset_is_its_period() {
    let rows = one_pass("nl", "een miljoen jaar geleden");
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(
        (rows[0].0.as_str(), rows[0].1, rows[0].2, rows[0].3, rows[0].4),
        ("een miljoen jaar geleden", TimeKind::DateRange, day("-997974-01-01"), day("-997973-01-01"), TimeGrain::Year)
    );
}

/// A day that lies in the period the offset lands in picks its day
/// there, so the offset keeps its period and the two filters have that
/// day in common: `in 3 weeks on the 5th` is August 5, in the week of
/// August 3. Read with the day the offset lands on (August 4), the two
/// filters matched nothing. The count may be digits or words, the day
/// may stand on either side, and the query languages agree.
#[test]
fn a_day_inside_the_offsets_period_leaves_the_period() {
    use TimeGrain::{Month, Quarter, Week, Year};
    for (language, query, offset, start, end, grain, inside) in [
        ("en", "in 3 weeks on the 5th", "in 3 weeks", "2026-08-03", "2026-08-10", Week, "2026-08-05"),
        ("en", "in three weeks on the 5th", "in three weeks", "2026-08-03", "2026-08-10", Week, "2026-08-05"),
        ("en", "in 3 weeks on august 5 at 5pm", "in 3 weeks", "2026-08-03", "2026-08-10", Week, "2026-08-05"),
        ("en", "in 2 weeks on july 27", "in 2 weeks", "2026-07-27", "2026-08-03", Week, "2026-07-27"),
        ("en", "in 2 weeks on august 2", "in 2 weeks", "2026-07-27", "2026-08-03", Week, "2026-08-02"),
        ("en", "in 1 month on the 5th", "in 1 month", "2026-08-01", "2026-09-01", Month, "2026-08-05"),
        ("en", "in a month on august 31 at 11pm", "in a month", "2026-08-01", "2026-09-01", Month, "2026-08-31"),
        ("en", "in 1 quarter on october 1", "in 1 quarter", "2026-10-01", "2027-01-01", Quarter, "2026-10-01"),
        ("en", "in 1 year on july 4", "in 1 year", "2027-01-01", "2028-01-01", Year, "2027-07-04"),
        ("en", "in a year on july 4", "in a year", "2027-01-01", "2028-01-01", Year, "2027-07-04"),
        ("en", "1 year ago on july 4 2025", "1 year ago", "2025-01-01", "2026-01-01", Year, "2025-07-04"),
        ("en", "in 1 week monday morning", "in 1 week", "2026-07-20", "2026-07-27", Week, "2026-07-20"),
        ("en", "in 1 week next monday", "in 1 week", "2026-07-20", "2026-07-27", Week, "2026-07-20"),
        ("en", "monday morning in a week", "in a week", "2026-07-20", "2026-07-27", Week, "2026-07-20"),
        ("en", "the morning of the 5th in 3 weeks", "in 3 weeks", "2026-08-03", "2026-08-10", Week, "2026-08-05"),
        ("es", "en 1 año el 5 de julio", "en 1 año", "2027-01-01", "2028-01-01", Year, "2027-07-05"),
        ("es", "en tres semanas el 5 de agosto", "en tres semanas", "2026-08-03", "2026-08-10", Week, "2026-08-05"),
        ("es", "el lunes por la mañana en una semana", "en una semana", "2026-07-20", "2026-07-27", Week, "2026-07-20"),
        ("nl", "over 1 jaar op 5 juli", "over 1 jaar", "2027-01-01", "2028-01-01", Year, "2027-07-05"),
        ("nl", "over drie weken op 5 augustus", "over drie weken", "2026-08-03", "2026-08-10", Week, "2026-08-05"),
        ("nl", "maandagochtend over een week", "over een week", "2026-07-20", "2026-07-27", Week, "2026-07-20"),
    ] {
        let mut readings = vec![one_pass(language, query)];
        if language == "en" {
            readings.push(profile(query));
        }
        for rows in readings {
            assert_eq!(rows.len(), 2, "{language} {query}: {rows:?}");
            let at = rows.iter().position(|r| r.0 == offset).unwrap_or_else(|| panic!("{language} {query}: {rows:?}"));
            assert_eq!(
                (rows[at].1, rows[at].2, rows[at].3, rows[at].4),
                (TimeKind::DateRange, day(start), day(end), grain),
                "{language} {query}"
            );
            let other = &rows[1 - at];
            let (from, to) = (day(inside), day(inside).map(|s| s + 86_400));
            assert!(from <= other.2 && other.2 < other.3 && other.3 <= to, "{language} {query}: {other:?}");
        }
    }
    // A day before or after the period is still read with the day the
    // offset lands on, as a clock is.
    for (language, query, offset, lands) in [
        ("en", "in 3 weeks on the 20th", "in 3 weeks", "2026-08-04"),
        ("en", "in 1 week on the 5th", "in 1 week", "2026-07-21"),
        ("en", "in 2 weeks on august 3", "in 2 weeks", "2026-07-28"),
        ("en", "in 1 month on september 1", "in 1 month", "2026-08-14"),
        ("en", "in a week tomorrow", "in a week", "2026-07-21"),
        ("en", "3 weeks ago on june 23", "3 weeks ago", "2026-06-23"),
        ("en", "in 3 weeks at 5pm", "in 3 weeks", "2026-08-04"),
        ("es", "hace un mes el 14 de junio", "hace un mes", "2026-06-14"),
        ("nl", "een maand geleden op 14 juni", "een maand geleden", "2026-06-14"),
    ] {
        let mut readings = vec![one_pass(language, query)];
        if language == "en" {
            readings.push(profile(query));
        }
        for rows in readings {
            assert_eq!(rows.len(), 2, "{language} {query}: {rows:?}");
            assert_eq!(
                (rows[0].0.as_str(), rows[0].1, rows[0].2, rows[0].3, rows[0].4),
                (offset, TimeKind::Date, day(lands), day(lands).map(|s| s + 86_400), TimeGrain::Day),
                "{language} {query}"
            );
        }
    }
}

/// A clock with no date lies in no period, so the offset beside it is
/// the day it lands on in every year, 1970 included.
#[test]
fn a_clock_without_a_date_is_never_inside_the_period() {
    for (language, query, offset, lands) in [
        ("en", "55 years ago at 5pm", "55 years ago", "1971-07-14"),
        ("en", "56 years ago at 5pm", "56 years ago", "1970-07-14"),
        ("en", "57 years ago at 5pm", "57 years ago", "1969-07-14"),
        ("en", "56 years ago in the morning", "56 years ago", "1970-07-14"),
        ("en", "at 5pm 56 years ago", "56 years ago", "1970-07-14"),
        ("en", "at 5pm EST 56 years ago", "56 years ago", "1970-07-14"),
        ("en", "678 months ago at 5pm", "678 months ago", "1970-01-14"),
        ("es", "hace 56 años a las 5", "hace 56 años", "1970-07-14"),
        ("es", "a las 17:00 hace 56 años", "hace 56 años", "1970-07-14"),
        ("nl", "56 jaar geleden om 17:00", "56 jaar geleden", "1970-07-14"),
        ("nl", "om 17:00 56 jaar geleden", "56 jaar geleden", "1970-07-14"),
    ] {
        let mut readings = vec![one_pass(language, query)];
        if language == "en" {
            readings.push(profile(query));
        }
        for rows in readings {
            assert_eq!(rows.len(), 2, "{language} {query}: {rows:?}");
            let row = rows.iter().find(|r| r.0 == offset).unwrap_or_else(|| panic!("{language} {query}: {rows:?}"));
            assert_eq!(
                (row.1, row.2, row.3, row.4),
                (TimeKind::Date, day(lands), day(lands).map(|s| s + 86_400), TimeGrain::Day),
                "{language} {query}"
            );
        }
    }
}
