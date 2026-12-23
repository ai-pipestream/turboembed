//! A cue head bounds a clock or fractional move whole only where its
//! own rule can: plain words of the same language, directly before the
//! length, on one line through the end of the phrase. A line break
//! inside the phrase or its date, a hyphen or an invisible separator
//! inside the head, and the tails `and greater` and Dutch `en hoger`,
//! which bound the day themselves, keep the length under its head and
//! the day under its bound.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

use QueryComparisonOp::{Gte, Lt, Lte};

fn at(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

fn today() -> Date {
    Date::new(2026, 7, 14).unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each filter of `query` as its surface, comparison and bounds, with the
/// free text left over.
fn one_pass(language: &str, query: &str) -> (Vec<Row>, String) {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_default_language(language).with_reference_date(today()).build().unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

/// The surfaces of the date and time filters the profile reads.
fn profiled(language: &str, query: &str) -> Vec<String> {
    let profile =
        QueryAnalysisProfile::builder().with_default_language(language).with_reference_date(today()).build().unwrap();
    let result = profile.analyze(query).unwrap();
    result.temporal_filters().map(|(filter, _)| filter.surface.clone()).collect()
}

/// A query, its length under its head, the bound on its day, and the
/// words left in the free text.
type Case<'a> = (&'a str, (&'a str, QueryComparisonOp), Row, &'a str);

fn row(surface: &str, op: QueryComparisonOp, start: Option<i64>, end: Option<i64>) -> Row {
    (surface.to_owned(), op, start, end)
}

/// The bound from the day after Christmas on, said by `surface`.
fn from_december_26(surface: &str) -> Row {
    row(surface, Gte, at("2026-12-26T00:00"), None)
}

/// Each query reads two filters, the length under its head and the bound
/// on the day, and leaves nothing of the head in the free text. The
/// profile reads the same two mentions, the length without its head.
fn check_split(language: &str, cases: &[Case<'_>]) {
    let mut failures = Vec::new();
    for (query, (headed, op), bound, free) in cases {
        let want = (vec![row(headed, *op, None, None), bound.clone()], (*free).to_owned());
        let got = one_pass(language, query);
        if got != want {
            failures.push(format!("{language} {query:?} one pass:\n   got {got:?}\n  want {want:?}"));
        }
        let length = &headed[headed.find(|ch: char| ch.is_ascii_digit()).unwrap()..];
        let want = [length, bound.0.as_str()];
        let got = profiled(language, query);
        if got != want {
            failures.push(format!("{language} {query:?} profile:\n   got {got:?}\n  want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Each query reads one filter over the words from its head on.
fn check_whole(language: &str, cases: &[(&str, Row)]) {
    for (query, bound) in cases {
        assert_eq!(one_pass(language, query), (vec![bound.clone()], String::new()), "{language} {query:?}");
        assert_eq!(profiled(language, query), [bound.0.as_str()], "{language} {query:?}");
    }
}

#[test]
fn a_line_break_inside_the_phrase_keeps_the_head_on_its_length() {
    for eol in ["\n", "\r\n"] {
        let split = |head: &str| format!("{head} 36 hours{eol}after christmas");
        for (head, op) in [("under", Lt), ("below", Lt), ("fewer than", Lt), ("at most", Lte), ("up to", Lte)] {
            let headed = format!("{head} 36 hours");
            check_split("en", &[(&split(head), (&headed, op), from_december_26("after christmas"), "")]);
        }
        check_split(
            "en",
            &[
                (
                    &format!("deliveries under 36 hours{eol}after christmas"),
                    ("under 36 hours", Lt),
                    from_december_26("after christmas"),
                    "deliveries",
                ),
                (
                    &format!("under 36 hours after{eol}christmas"),
                    ("under 36 hours", Lt),
                    from_december_26(&format!("after{eol}christmas")),
                    "",
                ),
            ],
        );
        check_split(
            "nl",
            &[
                (
                    &format!("betaling maximaal 24 uur{eol}na 1 augustus"),
                    ("maximaal 24 uur", Lte),
                    row("na 1 augustus", Gte, at("2026-08-02T00:00"), None),
                    "betaling",
                ),
                (
                    &format!("hoogstens 36 uur{eol}na kerstmis"),
                    ("hoogstens 36 uur", Lte),
                    from_december_26("na kerstmis"),
                    "",
                ),
            ],
        );
        check_split(
            "es",
            &[(
                &format!("entrega como máximo 48 horas{eol}después de navidad"),
                ("como máximo 48 horas", Lte),
                from_december_26("después de navidad"),
                "entrega",
            )],
        );
    }
}

#[test]
fn a_joined_head_is_never_cut_or_dropped() {
    let friday = row("before friday", Lt, None, at("2026-07-17T00:00"));
    check_split(
        "en",
        &[("cancel not-exceeding 24 hours before friday", ("not-exceeding 24 hours", Lte), friday, "cancel")],
    );
    for (head, op) in [
        ("not-exceeding", Lte),
        ("no-above", Lte),
        ("no-over", Lte),
        ("no-more-than", Lte),
        ("not-more-than", Lte),
        ("no more-than", Lte),
        ("no-greater-than", Lte),
        ("no-fewer-than", Gte),
        ("at\u{2060}most", Lte),
        ("up\u{2060}to", Lte),
        ("no\u{2060}above", Lte),
    ] {
        let headed = format!("{head} 36 hours");
        let query = format!("{headed} after christmas");
        check_split("en", &[(&query, (&headed, op), from_december_26("after christmas"), "")]);
    }
    check_split(
        "es",
        &[(
            "como\u{2060}máximo 36 horas después de navidad",
            ("como\u{2060}máximo 36 horas", Lte),
            from_december_26("después de navidad"),
            "",
        )],
    );
    check_split(
        "nl",
        &[(
            "ten\u{2060}hoogste 36 uur na kerstmis",
            ("ten\u{2060}hoogste 36 uur", Lte),
            from_december_26("na kerstmis"),
            "",
        )],
    );
}

#[test]
fn and_greater_and_en_hoger_take_the_day_first() {
    let from_christmas = |surface: &str| row(surface, Gte, at("2026-12-25T00:00"), None);
    let greater = from_christmas("christmas and greater");
    check_split(
        "en",
        &[
            ("under 36 hours after christmas and greater", ("under 36 hours", Lt), greater.clone(), ""),
            ("at most 36 hours after christmas and greater", ("at most 36 hours", Lte), greater, ""),
        ],
    );
    let hoger = from_christmas("kerstmis en hoger");
    check_split(
        "nl",
        &[
            ("maximaal 36 uur na kerstmis en hoger", ("maximaal 36 uur", Lte), hoger.clone(), ""),
            ("hoogstens 36 uur na kerstmis en hoger", ("hoogstens 36 uur", Lte), hoger, ""),
        ],
    );
}

/// A date that goes on below the line is not cut: the bound on the whole
/// date stays, and its year or its day is no filter of its own.
#[test]
fn a_date_broken_over_two_lines_is_not_cut() {
    for eol in ["\n", "\r\n"] {
        let christmas_2027 = format!("after december 25,{eol}2027");
        let from_december_26_2027 = |surface: &str| row(surface, Gte, at("2027-12-26T00:00"), None);
        let july_24 = format!("before friday,{eol}july 24");
        check_split(
            "en",
            &[
                (
                    &format!("under 36 hours {christmas_2027}"),
                    ("under 36 hours", Lt),
                    from_december_26_2027(&christmas_2027),
                    "",
                ),
                (
                    &format!("refund at most 1 hour {christmas_2027}"),
                    ("at most 1 hour", Lte),
                    from_december_26_2027(&christmas_2027),
                    "refund",
                ),
                (
                    &format!("at most 36 hours {july_24}"),
                    ("at most 36 hours", Lte),
                    row(&july_24, Lt, None, at("2026-07-24T00:00")),
                    "",
                ),
            ],
        );
        let august = format!("después del 1 de agosto{eol}de 2027");
        check_split(
            "es",
            &[(
                &format!("como máximo 36 horas {august}"),
                ("como máximo 36 horas", Lte),
                row(&august, Gte, at("2027-08-02T00:00"), None),
                "",
            )],
        );
    }
}

/// The cue table knows the heads of every language, but a head binds a
/// move only in the words of its own.
#[test]
fn a_head_of_another_language_keeps_its_length() {
    let july_20 = || row("voor 20 juli", Lt, None, at("2026-07-20T00:00"));
    check_split(
        "nl",
        &[
            ("under 48 uur voor 20 juli", ("under 48 uur", Lt), july_20(), ""),
            ("up to 48 uur voor 20 juli", ("up to 48 uur", Lte), july_20(), ""),
            ("at most 36 uur na kerstmis", ("at most 36 uur", Lte), from_december_26("na kerstmis"), ""),
        ],
    );
    check_split(
        "es",
        &[("under 36 horas después de navidad", ("under 36 horas", Lt), from_december_26("después de navidad"), "")],
    );
    check_split(
        "en",
        &[(
            "como máximo 36 hours after christmas",
            ("como máximo 36 hours", Lte),
            from_december_26("after christmas"),
            "",
        )],
    );
}

/// The same heads in plain words on one line bound the moved instant.
#[test]
fn plain_heads_on_one_line_bound_the_moved_instant() {
    let noon = at("2026-12-26T12:00");
    check_whole(
        "en",
        &[
            ("under 36 hours after christmas", row("under 36 hours after christmas", Lt, None, noon)),
            ("fewer than 36 hours after christmas", row("fewer than 36 hours after christmas", Lt, None, noon)),
            ("at most 36 hours  after\tchristmas", row("at most 36 hours  after\tchristmas", Lte, None, noon)),
            ("no more than 36 hours after christmas", row("no more than 36 hours after christmas", Lte, None, noon)),
            ("no fewer than 36 hours after christmas", row("no fewer than 36 hours after christmas", Gte, noon, None)),
            (
                "not exceeding 24 hours before friday",
                row("not exceeding 24 hours before friday", Gte, at("2026-07-16T00:00"), None),
            ),
        ],
    );
    check_whole(
        "es",
        &[(
            "como máximo 48 horas después de navidad",
            row("como máximo 48 horas después de navidad", Lte, None, at("2026-12-27T00:00")),
        )],
    );
    check_whole("nl", &[("hoogstens 36 uur na kerstmis", row("hoogstens 36 uur na kerstmis", Lte, None, noon))]);
}
