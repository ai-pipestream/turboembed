//! `through`, `thru` and `up to` before a period named from the reference,
//! and Dutch `tot en met`, are an open upper bound that takes in the whole
//! period, as `until` and `tot` are under the range-end rule (#4191):
//! `through next week` is before 2026-07-27. A bare `to` with no range
//! start before it is a goal (`move the meeting to next week`), not a
//! bound. Before a named date these cues keep their reading, and a range
//! keeps its own. Reference: Tuesday 2026-07-14, ISO weeks from Monday.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Lt, Range};

type Want = (&'static str, &'static str, QueryComparisonOp, Option<&'static str>, Option<&'static str>);

fn day(s: &str) -> i64 {
    DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds()
}

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Every row that does not read as the one wanted filter.
fn misses(lang: &str, rows: &[Want]) -> Vec<String> {
    let analyzer = analyzer(lang);
    let mut misses = Vec::new();
    for &(query, surface, op, start, end) in rows {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
                (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
            })
            .collect();
        let want = vec![(surface.to_owned(), op, start.map(day), end.map(day))];
        if got != want {
            misses.push(format!("{lang} {query}: got {got:?}, want {want:?}"));
        }
    }
    misses
}

#[test]
fn a_through_cue_before_a_relative_period_takes_it_in() {
    let rows: &[Want] = &[
        ("through next week", "through next week", Lt, None, Some("2026-07-27")),
        ("Through Next Week", "Through Next Week", Lt, None, Some("2026-07-27")),
        ("up to next week", "up to next week", Lt, None, Some("2026-07-27")),
        ("thru next week", "thru next week", Lt, None, Some("2026-07-27")),
        ("through this week", "through this week", Lt, None, Some("2026-07-20")),
        ("through the weekend", "through the weekend", Lt, None, Some("2026-07-20")),
        ("up to next year", "up to next year", Lt, None, Some("2028-01-01")),
        ("through today", "through today", Lt, None, Some("2026-07-15")),
        ("through next month", "through next month", Lt, None, Some("2026-09-01")),
        ("through tomorrow", "through tomorrow", Lt, None, Some("2026-07-16")),
        ("reports through next week", "through next week", Lt, None, Some("2026-07-27")),
    ];
    let mut wrong = Vec::new();
    for lang in ["en", "es"] {
        wrong.extend(misses(lang, rows));
    }
    wrong.extend(misses(
        "nl",
        &[
            ("tot en met volgende week", "tot en met volgende week", Lt, None, Some("2026-07-27")),
            ("tot en met morgen", "tot en met morgen", Lt, None, Some("2026-07-16")),
            ("tot en met deze week", "tot en met deze week", Lt, None, Some("2026-07-20")),
            ("tot en met vandaag", "tot en met vandaag", Lt, None, Some("2026-07-15")),
        ],
    ));
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn a_named_date_and_a_range_keep_their_reading() {
    let rows: &[Want] = &[
        ("through july 20", "july 20", Range, Some("2026-07-20"), Some("2026-07-21")),
        ("to july 20", "july 20", Range, Some("2026-07-20"), Some("2026-07-21")),
        ("up to july 20", "july 20", Range, Some("2026-07-20"), Some("2026-07-21")),
        ("until next week", "until next week", Lt, None, Some("2026-07-27")),
        ("from today to next week", "from today to next week", Range, Some("2026-07-14"), Some("2026-07-27")),
        ("next week to next month", "next week to next month", Range, Some("2026-07-20"), Some("2026-09-01")),
        (
            "from july 1 through next week",
            "from july 1 through next week",
            Range,
            Some("2026-07-01"),
            Some("2026-07-27"),
        ),
    ];
    let mut wrong = Vec::new();
    for lang in ["en", "es"] {
        wrong.extend(misses(lang, rows));
    }
    wrong.extend(misses(
        "nl",
        &[
            ("tot volgende week", "tot volgende week", Lt, None, Some("2026-07-27")),
            ("tot en met 20 juli", "20 juli", Range, Some("2026-07-20"), Some("2026-07-21")),
            ("terug tot en met volgende week", "volgende week", Range, Some("2026-07-20"), Some("2026-07-27")),
            (
                "van vandaag tot en met volgende week",
                "van vandaag tot en met volgende week",
                Range,
                Some("2026-07-14"),
                Some("2026-07-27"),
            ),
        ],
    ));
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// A bare `to` before a period is a goal, not the end of a range, so the
/// period reads alone as it does with no cue.
#[test]
fn a_bare_to_before_a_period_is_no_bound() {
    let rows: &[Want] = &[
        ("to next week", "next week", Range, Some("2026-07-20"), Some("2026-07-27")),
        ("To Next Week", "Next Week", Range, Some("2026-07-20"), Some("2026-07-27")),
        ("move the meeting to next week", "next week", Range, Some("2026-07-20"), Some("2026-07-27")),
        ("move it to tomorrow", "tomorrow", Range, Some("2026-07-15"), Some("2026-07-16")),
        ("push the deadline to next month", "next month", Range, Some("2026-08-01"), Some("2026-09-01")),
        ("move the meeting\nto next week", "next week", Range, Some("2026-07-20"), Some("2026-07-27")),
    ];
    let mut wrong = Vec::new();
    for lang in ["en", "es"] {
        wrong.extend(misses(lang, rows));
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

fn filters(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<(String, QueryComparisonOp, Option<i64>, Option<i64>)> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
            (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect()
}

/// When the words after the period go on naming the point (a number or a
/// clock after a day or after `the week`, `of`, `after`, a weekday or a
/// part of the day), the period is not the point, and the query gives
/// the filters the point gives with no cue.
#[test]
fn a_period_the_next_words_go_on_naming_reads_as_with_no_cue() {
    let english = [
        ("through the week 31", "the week 31"),
        ("up to the week after", "the week after"),
        ("through the year 2008", "the year 2008"),
        ("through the month of october", "the month of october"),
        ("through tomorrow 3pm", "tomorrow 3pm"),
        ("through tomorrow at 3pm", "tomorrow at 3pm"),
        ("up to today 5pm", "today 5pm"),
        ("through tomorrow morning", "tomorrow morning"),
        ("through next week monday", "next week monday"),
        ("through next week friday", "next week friday"),
        ("through tomorrow 5:30", "tomorrow 5:30"),
        ("through tomorrow at five", "tomorrow at five"),
        ("through tomorrow in the morning", "tomorrow in the morning"),
        ("through tomorrow after 3pm", "tomorrow after 3pm"),
        ("through last week of october", "last week of october"),
        ("through the week 5", "the week 5"),
        // The hour as a word before its mark, and the mark with periods.
        ("through tomorrow five pm", "tomorrow five pm"),
        ("through tomorrow twelve am", "tomorrow twelve am"),
        ("through tomorrow 5 p.m.", "tomorrow 5 p.m."),
        ("through tomorrow at 5.30", "tomorrow at 5.30"),
        // The minutes after a period with no mark, and a clock bound.
        ("through tomorrow 5.30", "tomorrow 5.30"),
        ("through tomorrow by 5pm", "tomorrow by 5pm"),
        ("through tomorrow before 5pm", "tomorrow before 5pm"),
    ];
    let dutch = [
        ("tot en met de week 31", "de week 31"),
        ("tot en met het jaar 2008", "het jaar 2008"),
        ("tot en met de maand van oktober", "de maand van oktober"),
        ("tot en met morgen 15 uur", "morgen 15 uur"),
        ("tot en met volgende week maandag", "volgende week maandag"),
        ("tot en met morgen om vijf", "morgen om vijf"),
        ("tot en met morgen na 15:00", "morgen na 15:00"),
        // The Dutch cue is three words long, so a clock of two words
        // after the day needs the rule to stand down: the hour as a word,
        // a half hour, the short mark, the minutes after a period.
        ("tot en met morgen vijf uur", "morgen vijf uur"),
        ("tot en met morgen tien uur", "morgen tien uur"),
        ("tot en met morgen één uur", "morgen één uur"),
        ("tot en met morgen half vier", "morgen half vier"),
        ("tot en met morgen half 4", "morgen half 4"),
        ("tot en met morgen half één", "morgen half één"),
        ("tot en met morgen rond vijf", "morgen rond vijf"),
        ("tot en met morgen rond 5 uur", "morgen rond 5 uur"),
        ("tot en met morgen om 5.30", "morgen om 5.30"),
        ("tot en met morgen 5.30 uur", "morgen 5.30 uur"),
        ("tot en met morgen 5u", "morgen 5u"),
        ("tot en met vandaag na vijf uur", "vandaag na vijf uur"),
        // A part of the day after `'s`, a half hour after `om`, the
        // minutes after a period with no mark, a clock after `voor`.
        ("tot en met morgen 's middags", "morgen 's middags"),
        ("tot en met morgen 's avonds", "morgen 's avonds"),
        ("tot en met morgen \u{2019}s nachts", "morgen \u{2019}s nachts"),
        ("tot en met vandaag 's morgens", "vandaag 's morgens"),
        ("tot en met morgen om half 4", "morgen om half 4"),
        ("tot en met morgen om half vier", "morgen om half vier"),
        ("tot en met morgen 17.00", "morgen 17.00"),
        ("tot en met morgen 5.30", "morgen 5.30"),
        ("tot en met morgen voor 5 uur", "morgen voor 5 uur"),
    ];
    let mut wrong = Vec::new();
    for (lang, rows) in [("en", &english[..]), ("es", &english[..]), ("nl", &dutch[..])] {
        let analyzer = analyzer(lang);
        for &(query, point) in rows {
            let (got, want) = (filters(&analyzer, query), filters(&analyzer, point));
            if got != want {
                wrong.push(format!("{lang} {query}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// A period that the next words do not join keeps its bound, whatever
/// those words are: the filters are the ones `until` (`tot`) gives, the
/// first of them the upper bound that takes in the period.
#[test]
fn a_period_the_next_words_do_not_join_keeps_the_bound() {
    let english = [
        ("tomorrow at the office", "2026-07-16"),
        ("tomorrow at the", "2026-07-16"),
        ("tomorrow 5", "2026-07-16"),
        ("tomorrow monday", "2026-07-16"),
        ("next week after lunch", "2026-07-27"),
        ("next week after 3pm", "2026-07-27"),
        ("next week of october", "2026-07-27"),
        ("next week morning", "2026-07-27"),
        ("next month monday", "2026-09-01"),
        ("the week monday", "2026-07-20"),
        ("next year friday", "2028-01-01"),
        // No rule numbers a month after its article.
        ("the month 10", "2026-08-01"),
        // A number or a word no clock has, and the Dutch hour mark.
        ("tomorrow 13 pm", "2026-07-16"),
        ("tomorrow twenty pm", "2026-07-16"),
        ("tomorrow 25:30", "2026-07-16"),
        ("tomorrow 5:5", "2026-07-16"),
        ("tomorrow 5 uur", "2026-07-16"),
        ("tomorrow at 99", "2026-07-16"),
        ("tomorrow at twenty", "2026-07-16"),
        ("tomorrow half four", "2026-07-16"),
    ];
    let dutch = [
        ("morgen om het kantoor", "2026-07-16"),
        ("morgen 5", "2026-07-16"),
        ("volgende week ochtend", "2026-07-27"),
        ("volgende maand maandag", "2026-09-01"),
        // No rule numbers a month after its article.
        ("de maand 10", "2026-08-01"),
        ("de maand 1", "2026-08-01"),
        ("de maand 12", "2026-08-01"),
        // A bare hour word, a length, and a half before no hour.
        ("morgen vijf", "2026-07-16"),
        ("morgen een uur", "2026-07-16"),
        ("morgen dertien uur", "2026-07-16"),
        ("morgen 25 uur", "2026-07-16"),
        ("morgen half werk", "2026-07-16"),
        ("morgen half twintig", "2026-07-16"),
        ("morgen half 25", "2026-07-16"),
        ("morgen half 4pm", "2026-07-16"),
        ("morgen 5 pm", "2026-07-16"),
        ("morgen om twintig", "2026-07-16"),
        ("morgen 5u30", "2026-07-16"),
        ("morgen 's werks", "2026-07-16"),
        ("morgen om half werk", "2026-07-16"),
        ("morgen 5.3", "2026-07-16"),
        ("morgen 25.30", "2026-07-16"),
        ("morgen voor vijf", "2026-07-16"),
    ];
    let mut wrong = Vec::new();
    for (lang, cue, until, rows) in [
        ("en", "through", "until", &english[..]),
        ("es", "through", "until", &english[..]),
        ("nl", "tot en met", "tot", &dutch[..]),
    ] {
        let analyzer = analyzer(lang);
        for &(point, end) in rows {
            let strip = |cue: &str, found: Vec<(String, QueryComparisonOp, Option<i64>, Option<i64>)>| {
                found
                    .into_iter()
                    .map(|(surface, op, start, end)| {
                        (surface.strip_prefix(cue).unwrap_or(&surface).trim_start().to_owned(), op, start, end)
                    })
                    .collect::<Vec<_>>()
            };
            let query = format!("{cue} {point}");
            let got = filters(&analyzer, &query);
            let bound = (got.first().map(|f| (f.1, f.2, f.3)), got.first().is_some_and(|f| f.0.starts_with(cue)));
            if bound != (Some((Lt, None, Some(day(end)))), true) {
                wrong.push(format!("{lang} {query}: got {got:?}, want a bound before {end}"));
            }
            let (got, want) = (strip(cue, got), strip(until, filters(&analyzer, &format!("{until} {point}"))));
            if got != want {
                wrong.push(format!("{lang} {query}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}
