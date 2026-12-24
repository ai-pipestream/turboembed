//! `through`, `thru` and `up to` before a whole date, and Dutch `tot en
//! met`, are an open upper bound that takes in the whole date, as `until`
//! and `tot` are under the range-end rule (#4191, #4465): `through next
//! week` is before 2026-07-27 and `through july 20` is before 2026-07-21.
//! A bare `to` with no range start before it is a goal (`move the meeting
//! to next week`), not a bound. A clock or a part of the day after the
//! date makes a point that reads as it does with no cue, and a range
//! keeps its own reading. Reference: Tuesday 2026-07-14, ISO weeks from
//! Monday.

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

/// A named date takes the bound as a period named from the reference
/// does (#4465): the filter is open at the start and ends after the last
/// day the date names.
#[test]
fn a_through_cue_before_a_named_date_takes_it_in() {
    let rows: &[Want] = &[
        ("through july 20", "through july 20", Lt, None, Some("2026-07-21")),
        ("Through July 20", "Through July 20", Lt, None, Some("2026-07-21")),
        ("thru july 20", "thru july 20", Lt, None, Some("2026-07-21")),
        ("up to july 20", "up to july 20", Lt, None, Some("2026-07-21")),
        ("reports through july 20", "through july 20", Lt, None, Some("2026-07-21")),
        ("through july 20 2027", "through july 20 2027", Lt, None, Some("2027-07-21")),
        ("through july 20, 2027", "through july 20, 2027", Lt, None, Some("2027-07-21")),
        ("through july 20th", "through july 20th", Lt, None, Some("2026-07-21")),
        ("through the 20th of july", "through the 20th of july", Lt, None, Some("2026-07-21")),
        // A query crosses one article before the named date (#3811), as
        // the one-pass reader does, whatever noun the article heads:
        // both paths give the same bound for `through the july 20` alone
        // and before `report`.
        ("through the july 20", "through the july 20", Lt, None, Some("2026-07-21")),
        ("through the july 20 report", "through the july 20", Lt, None, Some("2026-07-21")),
        ("through 7/20", "through 7/20", Lt, None, Some("2026-07-21")),
        ("through q3", "through q3", Lt, None, Some("2026-10-01")),
        ("through july", "through july", Lt, None, Some("2026-08-01")),
        ("through 2027", "through 2027", Lt, None, Some("2028-01-01")),
        ("through friday", "through friday", Lt, None, Some("2026-07-18")),
        ("through friday july 24", "through friday july 24", Lt, None, Some("2026-07-25")),
        ("through christmas", "through christmas", Lt, None, Some("2026-12-26")),
        // A period the next words go on naming is a date of its own.
        ("through the week 31", "through the week 31", Lt, None, Some("2026-08-03")),
        ("through the week 5", "through the week 5", Lt, None, Some("2026-02-02")),
        ("through the year 2008", "through the year 2008", Lt, None, Some("2009-01-01")),
        ("through next week monday", "through next week monday", Lt, None, Some("2026-07-21")),
        ("through next week friday", "through next week friday", Lt, None, Some("2026-07-25")),
        ("through last week of october", "through last week of october", Lt, None, Some("2026-11-02")),
    ];
    let mut wrong = Vec::new();
    for lang in ["en", "es"] {
        wrong.extend(misses(lang, rows));
    }
    wrong.extend(misses(
        "nl",
        &[
            ("tot en met 20 juli", "tot en met 20 juli", Lt, None, Some("2026-07-21")),
            ("tot en met 20 juli 2027", "tot en met 20 juli 2027", Lt, None, Some("2027-07-21")),
            ("tot en met juli", "tot en met juli", Lt, None, Some("2026-08-01")),
            ("tot en met vrijdag", "tot en met vrijdag", Lt, None, Some("2026-07-18")),
            ("tot en met kerst", "tot en met kerst", Lt, None, Some("2026-12-26")),
            ("tot en met volgende week maandag", "tot en met volgende week maandag", Lt, None, Some("2026-07-21")),
        ],
    ));
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn a_bare_to_and_a_range_keep_their_reading() {
    let rows: &[Want] = &[
        ("to july 20", "july 20", Range, Some("2026-07-20"), Some("2026-07-21")),
        ("until next week", "until next week", Lt, None, Some("2026-07-27")),
        ("until july 20", "until july 20", Lt, None, Some("2026-07-21")),
        ("from today to next week", "from today to next week", Range, Some("2026-07-14"), Some("2026-07-27")),
        ("next week to next month", "next week to next month", Range, Some("2026-07-20"), Some("2026-09-01")),
        (
            "from july 1 through next week",
            "from july 1 through next week",
            Range,
            Some("2026-07-01"),
            Some("2026-07-27"),
        ),
        ("from july 1 through july 20", "from july 1 through july 20", Range, Some("2026-07-01"), Some("2026-07-21")),
    ];
    let mut wrong = Vec::new();
    for lang in ["en", "es"] {
        wrong.extend(misses(lang, rows));
    }
    wrong.extend(misses(
        "nl",
        &[
            ("tot volgende week", "tot volgende week", Lt, None, Some("2026-07-27")),
            ("tot 20 juli", "tot 20 juli", Lt, None, Some("2026-07-21")),
            ("terug tot en met volgende week", "volgende week", Range, Some("2026-07-20"), Some("2026-07-27")),
            (
                "van vandaag tot en met volgende week",
                "van vandaag tot en met volgende week",
                Range,
                Some("2026-07-14"),
                Some("2026-07-27"),
            ),
            (
                "van 1 juli tot en met 20 juli",
                "van 1 juli tot en met 20 juli",
                Range,
                Some("2026-07-01"),
                Some("2026-07-21"),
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

/// When the words after the date go on naming a point inside it (a clock
/// or a part of the day after a day, `of` or `after` with no date of its
/// own), the date is not the point, and the query gives the filters the
/// point gives with no cue.
#[test]
fn a_period_the_next_words_go_on_naming_reads_as_with_no_cue() {
    let english = [
        ("up to the week after", "the week after"),
        ("through the month of october", "the month of october"),
        ("through tomorrow 3pm", "tomorrow 3pm"),
        ("through tomorrow at 3pm", "tomorrow at 3pm"),
        ("up to today 5pm", "today 5pm"),
        ("through tomorrow morning", "tomorrow morning"),
        ("through tomorrow 5:30", "tomorrow 5:30"),
        ("through tomorrow at five", "tomorrow at five"),
        ("through tomorrow in the morning", "tomorrow in the morning"),
        ("through tomorrow after 3pm", "tomorrow after 3pm"),
        // The hour as a word before its mark, and the mark with periods.
        ("through tomorrow five pm", "tomorrow five pm"),
        ("through tomorrow twelve am", "tomorrow twelve am"),
        ("through tomorrow 5 p.m.", "tomorrow 5 p.m."),
        ("through tomorrow at 5.30", "tomorrow at 5.30"),
        // The minutes after a period with no mark, and a clock bound.
        ("through tomorrow 5.30", "tomorrow 5.30"),
        ("through tomorrow by 5pm", "tomorrow by 5pm"),
        ("through tomorrow before 5pm", "tomorrow before 5pm"),
        // A clock or a part of the day after a named date.
        ("through july 20 3pm", "july 20 3pm"),
        ("through july 20 at 5pm", "july 20 at 5pm"),
        ("through july 20 5 pm", "july 20 5 pm"),
        ("through july 20 2027 3pm", "july 20 2027 3pm"),
        ("through friday morning", "friday morning"),
        ("through friday july 24 3pm", "friday july 24 3pm"),
        ("through friday five pm", "friday five pm"),
        // An open duration goes on with a smaller unit after it.
        ("through in 2 days 3 hours", "in 2 days 3 hours"),
        // The day next to a date takes a clock or a part as a day does.
        ("through the day after tomorrow 3pm", "the day after tomorrow 3pm"),
        ("through the day after tomorrow at 3pm", "the day after tomorrow at 3pm"),
        ("through the day before yesterday 3pm", "the day before yesterday 3pm"),
        ("through the day after july 20 3pm", "the day after july 20 3pm"),
        ("through the day before friday 3pm", "the day before friday 3pm"),
        // A day counted from a date takes a clock as that date does.
        ("through 2 weeks from today 3pm", "2 weeks from today 3pm"),
        ("through a day after tomorrow 3pm", "a day after tomorrow 3pm"),
        ("through 2 weeks from today at 3pm", "2 weeks from today at 3pm"),
        ("through 2 days before friday 3pm", "2 days before friday 3pm"),
        ("through 2 weeks from today noon", "2 weeks from today noon"),
        ("thru july 20 3pm", "july 20 3pm"),
        ("up to july 20 at 5pm", "july 20 at 5pm"),
        // An edge of a date is a point of its own.
        ("through the end of july", "the end of july"),
        ("through mid july", "mid july"),
        ("through early july", "early july"),
    ];
    let dutch = [
        ("tot en met de week 31", "de week 31"),
        ("tot en met het jaar 2008", "het jaar 2008"),
        ("tot en met de maand van oktober", "de maand van oktober"),
        ("tot en met de dag van morgen", "de dag van morgen"),
        ("tot en met het weekend van 10 april", "het weekend van 10 april"),
        ("tot en met morgen 15 uur", "morgen 15 uur"),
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
        // A clock after a named date: the last figure is its hour.
        ("tot en met 20 juli 15 uur", "20 juli 15 uur"),
        ("tot en met 20 juli om 15 uur", "20 juli om 15 uur"),
        ("tot en met vrijdag 15 uur", "vrijdag 15 uur"),
        ("tot en met vrijdag vijf uur", "vrijdag vijf uur"),
        // An open duration goes on with a smaller unit after it.
        ("tot en met over 2 dagen een uur", "over 2 dagen een uur"),
        ("tot en met over 2 dagen 30 minuten", "over 2 dagen 30 minuten"),
        ("tot en met over 2 dagen 3 uren", "over 2 dagen 3 uren"),
        ("tot en met over 2 dagen 15 uur", "over 2 dagen 15 uur"),
        // A day counted from a date takes a clock as that date does.
        ("tot en met 2 weken na vandaag 15 uur", "2 weken na vandaag 15 uur"),
        ("tot en met 2 dagen voor vrijdag om 15 uur", "2 dagen voor vrijdag om 15 uur"),
        ("tot en met 2 weken vanaf vandaag half 4", "2 weken vanaf vandaag half 4"),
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

/// With no whole date after it the cue bounds nothing: a bare number, a
/// length, a count of things and a possessive read as they do with no
/// cue. (`through the july 20 report` moved to the takes-it-in test with
/// #3811: a query relation now crosses the article before a day, as the
/// one-pass reader always has, whatever noun follows.)
#[test]
fn a_through_cue_with_no_date_after_it_bounds_nothing() {
    let rows = [
        ("through 5", "5"),
        ("through 20", "20"),
        ("through 2 days", "2 days"),
        ("through 3 weeks", "3 weeks"),
        ("went through 3 reviews", "went 3 reviews"),
        ("follow through next steps", "follow next steps"),
        ("go through friday's notes", "go friday's notes"),
        ("walk through the 2027 plan", "walk the 2027 plan"),
    ];
    let mut wrong = Vec::new();
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for (query, plain) in rows {
            let (got, want) = (filters(&analyzer, query), filters(&analyzer, plain));
            if got != want || got.iter().any(|f| f.1 == Lt) {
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
        // A number no month has for a day.
        ("july 0", "2026-08-01"),
        ("july 32", "2026-08-01"),
        ("july 45 reports", "2026-08-01"),
        // An hour after a month, and a bare number after a day.
        ("july 5pm", "2026-08-01"),
        ("july 20 5", "2026-07-21"),
        // A number or a word no clock has, and the Dutch hour mark.
        ("tomorrow 13 pm", "2026-07-16"),
        ("tomorrow twenty pm", "2026-07-16"),
        ("tomorrow 25:30", "2026-07-16"),
        ("tomorrow 5:5", "2026-07-16"),
        ("tomorrow 5 uur", "2026-07-16"),
        ("tomorrow at 99", "2026-07-16"),
        ("tomorrow at twenty", "2026-07-16"),
        ("tomorrow half four", "2026-07-16"),
        // A holiday takes no clock or part after it.
        ("christmas 3pm", "2026-12-26"),
        ("christmas morning", "2026-12-26"),
        ("christmas at 5pm", "2026-12-26"),
        ("easter 3pm", "2027-03-29"),
        ("halloween morning", "2026-11-01"),
        ("next christmas 3pm", "2026-12-26"),
        ("christmas eve 3pm", "2026-12-25"),
        ("easter sunday 3pm", "2027-03-29"),
        ("christmas day 3pm", "2026-12-26"),
        ("christmas 2026 3pm", "2026-12-26"),
        ("easter sunday morning", "2027-03-29"),
        // A moved date takes no clock or part after it either.
        ("2 days from now 3pm", "2026-07-17"),
        ("2 days from now morning", "2026-07-17"),
        ("3 days ago 3pm", "2026-07-12"),
        ("in 2 days 3pm", "2026-07-17"),
        ("in 2 days morning", "2026-07-17"),
        ("in 2 days at 3", "2026-07-17"),
        // A day counted from a date takes no part of the day, and no
        // clock after `after`, as the date it is counted from does.
        ("2 weeks from today morning", "2026-07-29"),
        ("2 weeks from today after 3pm", "2026-07-29"),
        ("a day after tomorrow morning", "2026-07-17"),
        ("2 days before christmas 3pm", "2026-12-24"),
        // A foreign duration unit or article does not continue an open duration.
        ("in 2 days 3 uren", "2026-07-17"),
        ("in 2 days een hour", "2026-07-17"),
        ("in 2 days 30 minuten", "2026-07-17"),
        // A nested `the day before`/`after` does not make a counted move take a part of the day.
        ("2 days before the day before yesterday morning", "2026-07-11"),
        ("2 days before the day after tomorrow morning", "2026-07-15"),
        ("a week after the day before friday morning", "2026-07-24"),
        // The day next to a holiday takes none, as the holiday takes none.
        ("the day after christmas 3pm", "2026-12-27"),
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
        ("juli 0", "2026-08-01"),
        ("juli 32", "2026-08-01"),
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
        // A holiday takes no clock or part after it.
        ("kerst ochtend", "2026-12-26"),
        ("kerst 15 uur", "2026-12-26"),
        // A moved date takes no clock or part after it either.
        ("2 dagen geleden 15 uur", "2026-07-13"),
        ("over 2 dagen ochtend", "2026-07-17"),
        ("over 2 dagen 15:00", "2026-07-17"),
        ("over 2 dagen om 3 uur", "2026-07-17"),
        ("over 2 dagen half 4", "2026-07-17"),
        ("over 2 dagen 5u", "2026-07-17"),
        // A foreign duration unit does not continue an open duration.
        ("over 2 dagen 3 hours", "2026-07-17"),
        ("over 2 dagen 30 minutes", "2026-07-17"),
        ("2 weken na vandaag ochtend", "2026-07-29"),
        ("2 weken na vandaag 's middags", "2026-07-29"),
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
