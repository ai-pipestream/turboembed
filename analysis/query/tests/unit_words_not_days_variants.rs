//! More spellings of the rule in `unit_words_not_days.rs`: a unit word is
//! never a day of the month. Other units, a comma, a full stop, capitals
//! and a comparison word around `seconds after 5pm` keep the rule, the
//! nth weekday and the quarter refuse a plural too, and a real ordinal
//! still names its day or its quarter. Reference: 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Eq, Gt, Range};

type Filter = (&'static str, QueryComparisonOp, Option<i64>, Option<i64>);

/// A query, its filters and the free text left over.
type Want = (&'static str, Vec<Filter>, &'static str);

fn at(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

/// A time of day as the seconds after midnight its bounds carry.
fn tod(s: &str) -> Option<i64> {
    at(&format!("1970-01-01T{s}"))
}

/// One filter over the whole query, with no free text.
fn whole(query: &'static str, op: QueryComparisonOp, start: Option<i64>, end: Option<i64>) -> Want {
    (query, vec![(query, op, start, end)], "")
}

fn after_5pm(surface: &'static str) -> Filter {
    (surface, Gt, tod("17:00:00"), None)
}

/// The month of August 2026.
fn august(surface: &'static str) -> Filter {
    (surface, Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))
}

/// Each query gives the filters and free text wanted in every profile
/// named, and each filter spans its own surface. Every miss is listed.
fn check(languages: &[&str], wants: &[Want]) {
    let mut misses = Vec::new();
    for language in languages {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(*language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        for (query, filters, free) in wants {
            let plan = analyzer.analyze(query).unwrap();
            let got: Vec<_> = plan
                .filters
                .iter()
                .map(|f| {
                    let StructuredFilterPayload::Temporal(t) = &f.payload else {
                        panic!("{language} {query:?}: {f:?}")
                    };
                    assert_eq!(&query[f.span.range()], f.surface, "{language} {query:?}");
                    (f.surface.as_str(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
                })
                .collect();
            if got != *filters || plan.free_text != *free {
                misses.push(format!(
                    "{language} {query:?}:\n   got {got:?} free {:?}\n  want {filters:?} free {free:?}",
                    plan.free_text
                ));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A counted minute or second moves the clock in each spelling of its
/// unit, also before a full stop, and `1.5 seconds` moves it to the
/// second the moved instant is in.
#[test]
fn a_counted_unit_moves_the_clock_in_every_spelling() {
    let minutes = |query| whole(query, Range, tod("17:02:00"), tod("17:03:00"));
    check(
        &["en", "es", "nl"],
        &[
            minutes("2 minutes after 5pm"),
            minutes("2 mins after 5pm"),
            minutes("2 min after 5pm"),
            whole("2 mins before 5pm", Range, tod("16:58:00"), tod("16:59:00")),
            whole("1.5 seconds after 5pm", Range, tod("17:00:01"), tod("17:00:02")),
            ("2 seconds after 5pm.", vec![("2 seconds after 5pm", Range, tod("17:00:02"), tod("17:00:03"))], ""),
            whole("more than 2 seconds after 5pm", Gt, tod("17:00:02"), None),
            whole("un segundo después de las 5", Range, tod("05:00:01"), tod("05:00:02")),
            whole("1 segundo después de las 5", Range, tod("05:00:01"), tod("05:00:02")),
            whole("un segundo antes de las 17:00", Range, tod("16:59:59"), tod("17:00:00")),
            whole("1 segundo antes de las 17:00", Range, tod("16:59:59"), tod("17:00:00")),
        ],
    );
}

/// A comma splits the length from the clock, and the length is still no
/// day. `1.5s`, whose glued `s` is no unit word, stays free text.
#[test]
fn a_length_split_from_the_clock_is_no_day() {
    check(
        &["en", "es", "nl"],
        &[
            ("2 seconds, after 5pm", vec![("2 seconds", Eq, None, None), after_5pm("after 5pm")], ""),
            ("2 mins, after 5pm", vec![("2 mins", Eq, None, None), after_5pm("after 5pm")], ""),
            ("1.5s after 5pm", vec![after_5pm("after 5pm")], "1.5s"),
        ],
    );
}

/// `seconds` alone is free text beside the clock's bound in capitals,
/// before a full stop and after a comparison word, and `segundos` is
/// with or without the accent on `después`.
#[test]
fn a_plural_unit_word_before_a_clock_is_no_day() {
    let after_5 = |surface| (surface, Gt, tod("05:00:00"), None);
    check(
        &["en", "es", "nl"],
        &[
            ("SECONDS AFTER 5PM", vec![after_5pm("AFTER 5PM")], "SECONDS"),
            ("SECONDS after 5pm", vec![after_5pm("after 5pm")], "SECONDS"),
            ("seconds after 5pm.", vec![after_5pm("after 5pm")], "seconds"),
            ("segundos despues de las 5", vec![after_5("despues de las 5")], "segundos"),
            ("segundos después de las 5", vec![after_5("después de las 5")], "segundos"),
        ],
    );
    let more_than = |free| ("more than seconds after 5pm", vec![after_5pm("after 5pm")], free);
    check(&["en"], &[more_than("seconds")]);
    check(&["es", "nl"], &[more_than("more than seconds")]);
}

/// A plural is no position of a weekday or a quarter either: `seconds
/// monday of may` is next Monday and May, not the second Monday of May,
/// and the year keeps its bounds beside `the seconds quarter`.
#[test]
fn a_plural_unit_word_is_no_nth_weekday_month_day_or_quarter() {
    let monday_and_may = |free| {
        let monday = ("monday", Range, at("2026-07-20T00:00"), at("2026-07-21T00:00"));
        let may = ("may", Range, at("2027-05-01T00:00"), at("2027-06-01T00:00"));
        ("seconds monday of may", vec![monday, may], free)
    };
    check(&["en", "nl"], &[monday_and_may("seconds")]);
    check(&["es"], &[monday_and_may("seconds of")]);
    check(
        &["es"],
        &[
            ("los segundos de agosto", vec![august("agosto")], "segundos"),
            (
                "segundos trimestre de 2026",
                vec![("2026", Range, at("2026-01-01T00:00"), at("2027-01-01T00:00"))],
                "segundos trimestre",
            ),
        ],
    );
    check(&["nl"], &[("los segundos de agosto", vec![august("agosto")], "los segundos")]);
    check(
        &["en"],
        &[(
            "the seconds quarter of 2026",
            vec![("2026", Range, at("2026-01-01T00:00"), at("2027-01-01T00:00"))],
            "seconds quarter",
        )],
    );
}

/// After `a` only the lone word `second` is a length: `a second of
/// august` is the month, while `a third of august` and `an eighth of
/// august` are days, as `the 2nd after 5pm` and `the second quarter of
/// 2026` are a day and a quarter.
#[test]
fn a_real_ordinal_keeps_its_day_or_quarter_beside_a_second() {
    let day = |surface, from, to| vec![(surface, Range, at(from), at(to))];
    let third = || day("third of august", "2026-08-03T00:00", "2026-08-04T00:00");
    let eighth = || day("eighth of august", "2026-08-08T00:00", "2026-08-09T00:00");
    let second = || vec![august("august")];
    for (language, wants) in [
        ("en", [("a second of august", second(), "second"), ("an eighth of august", eighth(), "")]),
        ("es", [("a second of august", second(), "second of"), ("an eighth of august", eighth(), "an")]),
        ("nl", [("a second of august", second(), "a second"), ("an eighth of august", eighth(), "an")]),
    ] {
        check(&[language], &wants);
    }
    check(&["en", "es"], &[("a third of august", third(), "")]);
    let quarter = |query| whole(query, Range, at("2026-04-01T00:00"), at("2026-07-01T00:00"));
    check(
        &["en", "es", "nl"],
        &[
            whole("the 2nd after 5pm", Gt, at("2026-08-02T17:00"), None),
            quarter("the second quarter of 2026"),
            quarter("el segundo trimestre de 2026"),
        ],
    );
}
