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

/// The heads the time grammar of a language reads as one mention with
/// their length. The profile keeps these on the length, and reads the
/// length alone after any other head.
fn read_with_the_length(language: &str, head: &str) -> bool {
    let heads: &[&str] = match language {
        "en" => &[
            "at most",
            "up to",
            "fewer than",
            "not-exceeding",
            "no-more-than",
            "not-more-than",
            "no more-than",
            "no-greater-than",
            "no-fewer-than",
        ],
        "es" => &["como máximo"],
        "nl" => &["maximaal", "hoogstens"],
        _ => &[],
    };
    heads.contains(&head)
}

/// Each query reads two filters, the length under its head and the bound
/// on the day, and leaves nothing of the head in the free text. The
/// profile reads the same two mentions, the length with its head where
/// the grammar reads the two as one ([`read_with_the_length`]).
fn check_split(language: &str, cases: &[Case<'_>]) {
    let mut failures = Vec::new();
    for (query, (headed, op), bound, free) in cases {
        let want = (vec![row(headed, *op, None, None), bound.clone()], (*free).to_owned());
        let got = one_pass(language, query);
        if got != want {
            failures.push(format!("{language} {query:?} one pass:\n   got {got:?}\n  want {want:?}"));
        }
        let (head, length) = headed.split_at(headed.find(|ch: char| ch.is_ascii_digit()).unwrap());
        let length = if read_with_the_length(language, head.trim_end()) { *headed } else { length };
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

/// A day that goes on with its part of the day or its clock, or as a
/// longer name on the line or below it, is not cut: the length keeps its
/// head, the bound keeps the whole day, and no part of it is left over as
/// a filter or free text of its own.
#[test]
fn a_day_that_goes_on_with_its_time_or_name_is_not_cut() {
    check_split(
        "es",
        &[
            (
                "como máximo 48 horas después del viernes por la mañana",
                ("como máximo 48 horas", Lte),
                row("después del viernes por la mañana", Gte, at("2026-07-17T12:00"), None),
                "",
            ),
            (
                "como máximo 90 minutos antes del 20 de julio por la tarde",
                ("como máximo 90 minutos", Lte),
                row("antes del 20 de julio por la tarde", Lt, None, at("2026-07-20T16:00")),
                "",
            ),
        ],
    );
    check_split(
        "nl",
        &[
            (
                "maximaal 36 uur na vrijdag om 10 uur",
                ("maximaal 36 uur", Lte),
                row("na vrijdag om 10 uur", QueryComparisonOp::Gt, at("2026-07-17T10:00"), None),
                "",
            ),
            (
                "hoogstens 24 uur voor vrijdag om 17:00",
                ("hoogstens 24 uur", Lte),
                row("voor vrijdag om 17:00", Lt, None, at("2026-07-17T17:00")),
                "",
            ),
        ],
    );
    check_split(
        "en",
        &[
            (
                "at most 36 hours after labor day weekend",
                ("at most 36 hours", Lte),
                row("after labor day weekend", Gte, at("2026-09-08T00:00"), None),
                "",
            ),
            (
                "under 24 hours before thanksgiving weekend",
                ("under 24 hours", Lt),
                row("before thanksgiving weekend", Lt, None, at("2026-11-26T00:00")),
                "",
            ),
        ],
    );
    for eol in ["\n", "\r\n"] {
        let christmas_day = format!("after christmas{eol}day");
        check_split(
            "en",
            &[(
                &format!("at most 36 hours {christmas_day}"),
                ("at most 36 hours", Lte),
                from_december_26(&christmas_day),
                "",
            )],
        );
    }
}

/// The same holds where the day goes on with a range of the clock, which
/// is no point but starts on that day. The profile reads the range
/// without the `after` before it, as it does with no length there.
#[test]
fn a_day_that_goes_on_with_a_clock_range_is_not_cut() {
    let from_five = |surface: &str| row(surface, Gte, at("2026-07-17T17:00"), None);
    let nine_to_five =
        |surface: &str| row(surface, QueryComparisonOp::Range, at("2026-07-17T09:00"), at("2026-07-17T17:00"));
    for (language, query, headed, op, bound, range) in [
        (
            "en",
            "at most 36 hours after friday from 9 to 5",
            "at most 36 hours",
            Lte,
            from_five("after friday from 9 to 5"),
            "friday from 9 to 5",
        ),
        (
            "en",
            "under 36 hours after friday between 9am and 5pm",
            "under 36 hours",
            Lt,
            from_five("after friday between 9am and 5pm"),
            "friday between 9am and 5pm",
        ),
        (
            "nl",
            "maximaal 36 uur na vrijdag van 9 tot 5",
            "maximaal 36 uur",
            Lte,
            nine_to_five("vrijdag van 9 tot 5"),
            "vrijdag van 9 tot 5",
        ),
    ] {
        let want = (vec![row(headed, op, None, None), bound], String::new());
        assert_eq!(one_pass(language, query), want, "{language} {query:?}");
        let (head, length) = headed.split_at(headed.find("36").unwrap());
        let length = if read_with_the_length(language, head.trim_end()) { headed } else { length };
        assert_eq!(profiled(language, query), [length, range], "{language} {query:?}");
    }
}

/// Words after the day that are no part of a longer date, and a part of
/// the day or a name in the next paragraph, leave the bound on the moved
/// instant as it is.
#[test]
fn a_day_before_other_words_is_bound_whole() {
    let noon = |surface: &str, day: &str| row(surface, Lte, None, at(&format!("{day}T12:00")));
    let cases = [
        (
            "en",
            "at most 36 hours after christmas on sale",
            noon("at most 36 hours after christmas", "2026-12-26"),
            "sale",
        ),
        (
            "en",
            "at most 36 hours after friday for 2 people",
            noon("at most 36 hours after friday", "2026-07-18"),
            "2 people",
        ),
        (
            "en",
            "at most 36 hours after christmas\n\nday shift",
            noon("at most 36 hours after christmas", "2026-12-26"),
            "day shift",
        ),
        (
            "es",
            "como máximo 36 horas después del viernes para 2 personas",
            noon("como máximo 36 horas después del viernes", "2026-07-18"),
            "2 personas",
        ),
        (
            "es",
            "como máximo 36 horas después del viernes por la calle",
            noon("como máximo 36 horas después del viernes", "2026-07-18"),
            "calle",
        ),
        (
            "nl",
            "maximaal 36 uur na vrijdag voor 2 personen",
            noon("maximaal 36 uur na vrijdag", "2026-07-18"),
            "2 personen",
        ),
    ];
    for (language, query, bound, free) in cases {
        assert_eq!(one_pass(language, query), (vec![bound], free.to_owned()), "{language} {query:?}");
    }
    let (rows, free) = one_pass("en", "at most 36 hours after friday in Madrid");
    assert_eq!(rows[0], noon("at most 36 hours after friday", "2026-07-18"));
    assert_eq!((rows[1].0.as_str(), rows.len(), free.as_str()), ("in Madrid (not temporal)", 2, ""));
}
