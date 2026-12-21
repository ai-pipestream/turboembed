//! A day range inside one month whose first day is after its last (`del
//! 31 al 2 de julio`, `july 31-2`, `van 31 tot 2 juli`) reads nothing in
//! English, Spanish and Dutch: no range over eleven months, and no
//! shorter reading of a part of it (`2 de julio`, `july 31`, `from july
//! 31st`, `july`). Its words stay free text. Equal days and a range that
//! names both months keep their readings. Reference: 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// Each temporal filter as surface, comparison and bounds, then the free
/// text.
type Reading = (Vec<(String, QueryComparisonOp, Option<i64>, Option<i64>)>, String);

fn reading(analyzer: &OnePassQueryAnalyzer, query: &str) -> Reading {
    let plan = analyzer.analyze(query).unwrap();
    let filters = plan
        .filters
        .iter()
        .map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
            }
            other => panic!("{query}: {other:?}"),
        })
        .collect();
    (filters, plan.free_text)
}

/// Every query that reads a filter, or whose free text differs.
fn misses(lang: &str, rows: &[(&str, &str)]) -> Vec<String> {
    let analyzer = analyzer(lang);
    rows.iter()
        .filter_map(|&(query, free)| {
            let got = reading(&analyzer, query);
            let want: Reading = (Vec::new(), free.to_owned());
            (got != want).then(|| format!("{lang} {query:?}: got {got:?}, want {want:?}"))
        })
        .collect()
}

#[test]
fn an_inverted_spanish_day_range_reads_nothing() {
    let misses = misses(
        "es",
        &[
            ("del 31 al 2 de julio", "31 2 julio"),
            ("Del 31 Al 2 De Julio", "31 2 Julio"),
            ("del 31 al 2 de julio.", "31 2 julio"),
            ("del 31\nal 2 de julio", "31 2 julio"),
            ("informes del 31 al 2 de julio", "informes 31 2 julio"),
            ("de 31 a 2 de julio", "31 2 julio"),
            ("desde 31 a 2 de julio", "31 2 julio"),
            ("desde el 31 al 2 de julio", "31 2 julio"),
            ("entre 31 y 2 de julio", "31 2 julio"),
            // A day in words is no exception, short of `uno` after `y`.
            ("entre 31 y dos de julio", "31 dos julio"),
            ("entre treinta y uno y dos de julio", "treinta dos julio"),
            ("del 30 al 2 de julio", "30 2 julio"),
            ("julio 31 al 2", "julio 31 2"),
            ("del 31 al 2 del próximo mes", "31 2 próximo mes"),
            // The month on both sides, days in words, ordinal marks.
            ("del 31 de julio al 2 de julio", "31 julio 2 julio"),
            ("del veinte al cinco de mayo", "veinte cinco mayo"),
            ("del 30mo al 2do de julio", "30mo 2do julio"),
            ("julio 31 al 2 uur", "julio 31 2 uur"),
        ],
    );
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

#[test]
fn an_inverted_english_day_range_reads_nothing() {
    let misses = misses(
        "en",
        &[
            ("between 31 and 2 of july", "31 2 july"),
            ("31 to 2 of july", "31 2 july"),
            ("from 31st to 2nd of july", "31st 2nd july"),
            ("from the 31st to the 2nd of july", "31st 2nd july"),
            ("from 31 to 2 july", "31 2 july"),
            ("between 31 and 2 july", "31 2 july"),
            ("july 31 to 2", "july 31 2"),
            ("July 31 To 2", "July 31 2"),
            ("july 31 through 2", "july 31 2"),
            ("from july 31st to the 2nd", "july 31st 2nd"),
            ("july 31-2", "july 31 2"),
            ("july 31 - 2", "july 31 2"),
            ("July 31-2, 2026", "July 31 2 2026"),
            ("from the 31st to the 2nd", "31st 2nd"),
            ("july 31 to 2 of july", "july 31 2 july"),
            ("from july 31st to the 2nd of july", "july 31st 2nd july"),
            ("july 31 to july 2", "july 31 july 2"),
            ("july 10 to july 1", "july 10 july 1"),
            ("july 31 to 2.", "july 31 2"),
            ("july 31 to 2 a.", "july 31 2"),
            ("july 31 to 2 o big clock", "july 31 2 o big clock"),
            ("july 31 to 25 pm", "july 31 25 pm"),
            ("july 31 to 13 pm", "july 31 13 pm"),
            ("july 31 to 2:75", "july 31 2 75"),
            ("july 31 to 2:5", "july 31 2 5"),
            ("july 31 to 25:00", "july 31 25 00"),
            ("july 31 to 25 o'clock", "july 31 25 o'clock"),
            ("july 31 to 2 uur", "july 31 2 uur"),
        ],
    );
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

#[test]
fn an_inverted_dutch_day_range_reads_nothing() {
    let misses = misses(
        "nl",
        &[
            ("van 31 tot 2 juli", "31 2 juli"),
            ("31 tot 2 juli", "31 2 juli"),
            ("van de 31e tot de 2e juli", "31e 2e juli"),
            ("van 31 tot en met 2 juli", "31 2 juli"),
            ("tussen 31 en 2 juli", "tussen 31 2 juli"),
            ("juli 31 tot 2", "juli 31 2"),
            ("juli 31 tot\n2", "juli 31 2"),
            ("van 31 juli tot 2 juli", "31 juli 2 juli"),
            ("juli 31 tot en met 2", "juli 31 2"),
            ("van twintig tot vijf mei", "twintig vijf mei"),
            ("juli 31 tot 2 u", "juli 31 2"),
        ],
    );
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

/// A month name shared with another language in the same profile reads
/// nothing through that grammar either: the Spanish grammar shares
/// `may` and `feb` with English, and the English grammar shares the
/// Dutch `december`, `april`, `september` and `november`. With and
/// without a tail after the last day.
#[test]
fn a_shared_month_name_reads_nothing_through_another_grammar() {
    let mut wrong = misses(
        "en",
        &[
            ("May 31 to 2", "May 31 2"),
            ("May 31 to 2 people", "May 31 2 people"),
            ("May 31 to 2 a meeting", "May 31 2 meeting"),
            ("feb 3 to 1", "feb 3 1"),
            ("from 20 to 5 May", "20 5 May"),
            ("between 20 and 5 feb", "20 5 feb"),
            ("may twentieth to fifth", "may twentieth fifth"),
            ("may twenty-third to twenty-first", "may twenty third twenty first"),
            ("may 20 to may 5", "may 20 may 5"),
            ("may 31 til 2", "may 31 til 2"),
            ("31 to 2 in may", "31 2 may"),
            ("from 31 to 2 in may", "31 2 may"),
            ("jul. 31 to 2", "jul 31 2"),
            ("May 31 to 25 pm", "May 31 25 pm"),
            ("May 31 to 2 uur", "May 31 2 uur"),
            ("May 31 to 2:75", "May 31 2 75"),
            ("May 31 to 25:00", "May 31 25 00"),
            ("May 31 to 2:60", "May 31 2 60"),
        ],
    );
    wrong.extend(misses(
        "nl",
        &[
            ("december 31 tot 2", "december 31 2"),
            ("april 30 tot 2", "april 30 2"),
            ("september 30 tot 2", "september 30 2"),
            ("november 30 tot 2", "november 30 2"),
            ("van 31 tot 2 december", "31 2 december"),
            ("tussen 31 en 2 december", "tussen 31 2 december"),
            ("december 31 tot 2 u", "december 31 2"),
            ("december 31 tot 2 pm", "december 31 2 pm"),
            ("december 31 tot en met 2", "december 31 2"),
            ("van 31 tot en met 2 december", "31 2 december"),
            ("feb 3 tot 1", "feb 3 1"),
            ("tussen 20 en 5 feb", "tussen 20 5 feb"),
            ("december 31 tot 2:75", "december 31 2 75"),
            ("december 31 tot 25:00", "december 31 25 00"),
            ("december 31 tot 2:60", "december 31 2 60"),
        ],
    ));
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// Equal days, forward days and a range naming both months keep their
/// readings. A clock after the last day (`july 31 to 2 pm`) is no day pair:
/// the date and the clock read as two filters.
#[test]
fn equal_forward_and_two_month_ranges_are_unchanged() {
    let day = |d: &str| Some(local(&format!("2026-{d}T00:00")));
    let range = |s: &str, a: &str, b: &str| (s.to_owned(), QueryComparisonOp::Range, day(a), day(b));
    let clock = |s: &str, from: i64| (s.to_owned(), QueryComparisonOp::Range, Some(from), Some(from + 3_600));
    let cases: &[(&str, &str, Reading)] = &[
        ("es", "del 3 al 3 de julio", (vec![range("del 3 al 3 de julio", "07-03", "07-04")], String::new())),
        ("es", "del 1 al 3 de julio", (vec![range("del 1 al 3 de julio", "07-01", "07-04")], String::new())),
        (
            "es",
            "del 31 de julio al 2 de agosto",
            (vec![range("del 31 de julio al 2 de agosto", "07-31", "08-03")], String::new()),
        ),
        ("en", "july 3 to 3", (vec![range("july 3 to 3", "07-03", "07-04")], String::new())),
        ("en", "july 31 to august 2", (vec![range("july 31 to august 2", "07-31", "08-03")], String::new())),
        ("en", "july 31 to 2 august", (vec![range("july 31 to 2 august", "07-31", "08-03")], String::new())),
        ("en", "august 20 - 25", (vec![range("august 20 - 25", "08-20", "08-26")], String::new())),
        ("en", "july 31 to 2 pm", (vec![range("july 31", "07-31", "08-01"), clock("2 pm", 14 * 3_600)], String::new())),
        // A valid glued clock on the last day splits the pair, on a
        // shared month name too; a Dutch dotted clock is its bound.
        (
            "en",
            "May 31 to 2:30",
            (
                vec![
                    (
                        "May 31".to_owned(),
                        QueryComparisonOp::Range,
                        Some(local("2027-05-31T00:00")),
                        Some(local("2027-06-01T00:00")),
                    ),
                    ("2:30".to_owned(), QueryComparisonOp::Range, Some(9_000), Some(9_060)),
                ],
                String::new(),
            ),
        ),
        (
            "en",
            "May 31 to 24:00",
            (
                vec![
                    (
                        "May 31".to_owned(),
                        QueryComparisonOp::Range,
                        Some(local("2027-05-31T00:00")),
                        Some(local("2027-06-01T00:00")),
                    ),
                    ("24:00".to_owned(), QueryComparisonOp::Range, Some(0), Some(60)),
                ],
                String::new(),
            ),
        ),
        (
            "nl",
            "december 31 tot 2.30",
            (
                vec![("december 31 tot 2.30".to_owned(), QueryComparisonOp::Lt, None, Some(local("2026-12-31T02:30")))],
                String::new(),
            ),
        ),
        (
            "nl",
            "december 31 tot 24:00",
            (
                vec![(
                    "december 31 tot 24:00".to_owned(),
                    QueryComparisonOp::Lt,
                    None,
                    Some(local("2026-12-31T00:00")),
                )],
                String::new(),
            ),
        ),
        // The same split, forward pair and two months on a shared month name.
        (
            "en",
            "May 31 to 2 pm",
            (
                vec![
                    (
                        "May 31".to_owned(),
                        QueryComparisonOp::Range,
                        Some(local("2027-05-31T00:00")),
                        Some(local("2027-06-01T00:00")),
                    ),
                    clock("2 pm", 14 * 3_600),
                ],
                String::new(),
            ),
        ),
        ("en", "May 2 to 31", (vec![range("May 2 to 31", "05-02", "06-01")], String::new())),
        ("en", "May 31 to 2 June", (vec![range("May 31 to 2 June", "05-31", "06-03")], String::new())),
        ("en", "from 5 to 20 May", (vec![range("from 5 to 20 May", "05-05", "05-21")], String::new())),
        (
            "en",
            "May 31 and 2 tickets",
            (
                vec![(
                    "May 31".to_owned(),
                    QueryComparisonOp::Range,
                    Some(local("2027-05-31T00:00")),
                    Some(local("2027-06-01T00:00")),
                )],
                "2 tickets".to_owned(),
            ),
        ),
        ("en", "july 31 and 2 tickets", (vec![range("july 31", "07-31", "08-01")], "2 tickets".to_owned())),
        // A lone letter that is no clock leaves the pair inverted, and
        // Dutch `en` after a month and day is a list, not a range.
        ("en", "july 31 to 2 a meeting", (vec![], "july 31 2 meeting".to_owned())),
        (
            "en",
            "july 31 to 2 a.m.",
            (vec![range("july 31", "07-31", "08-01"), clock("2 a.m.", 2 * 3_600)], String::new()),
        ),
        (
            "en",
            "july 31 to 2 a m",
            (vec![range("july 31", "07-31", "08-01"), clock("2 a m", 2 * 3_600)], String::new()),
        ),
        (
            "en",
            "july 31 to 2 o'clock",
            (vec![range("july 31", "07-31", "08-01"), clock("2 o'clock", 2 * 3_600)], String::new()),
        ),
        // A first day the month does not have is no day of a pair.
        ("en", "feb 30 to 28", (vec![], "feb 30 28".to_owned())),
        // A leap-day pair keeps its reading before a tail that is no clock.
        (
            "en",
            "feb 29 to 28 pm",
            (
                vec![(
                    "feb 29 to 28".to_owned(),
                    QueryComparisonOp::Range,
                    Some(local("2028-02-29T00:00")),
                    Some(local("2029-03-01T00:00")),
                )],
                "pm".to_owned(),
            ),
        ),
        (
            "en",
            "feb 29 to 28:30",
            (
                vec![(
                    "feb 29 to 28".to_owned(),
                    QueryComparisonOp::Range,
                    Some(local("2028-02-29T00:00")),
                    Some(local("2029-03-01T00:00")),
                )],
                "30".to_owned(),
            ),
        ),
        (
            "es",
            "febrero 29 al 28 pm",
            (
                vec![(
                    "febrero 29 al 28".to_owned(),
                    QueryComparisonOp::Range,
                    Some(local("2028-02-29T00:00")),
                    Some(local("2029-03-01T00:00")),
                )],
                "pm".to_owned(),
            ),
        ),
        (
            "en",
            "july 31 to 2 oclock",
            (vec![range("july 31", "07-31", "08-01"), clock("2 oclock", 2 * 3_600)], String::new()),
        ),
        (
            "en",
            "july 31 to 24 pm",
            (vec![range("july 31", "07-31", "08-01"), clock("24 pm", 12 * 3_600)], String::new()),
        ),
        ("en", "from 1 to 3 july", (vec![range("from 1 to 3 july", "07-01", "07-04")], String::new())),
        ("en", "between 1 and 3 july", (vec![range("between 1 and 3 july", "07-01", "07-04")], String::new())),
        ("nl", "juli 31 en 2 kaarten", (vec![range("juli 31", "07-31", "08-01")], "2 kaarten".to_owned())),
        // Dutch `met` and a slash join no two days.
        ("nl", "juli 31 met 2 vrienden", (vec![range("juli 31", "07-31", "08-01")], "2 vrienden".to_owned())),
        ("nl", "juli 31 / 2", (vec![range("juli 31", "07-31", "08-01")], "2".to_owned())),
        ("nl", "van de 1e tot de 3e juli", (vec![range("van de 1e tot de 3e juli", "07-01", "07-04")], String::new())),
        ("nl", "van 3 tot 3 juli", (vec![range("van 3 tot 3 juli", "07-03", "07-04")], String::new())),
        (
            "nl",
            "van 31 juli tot 2 augustus",
            (vec![range("van 31 juli tot 2 augustus", "07-31", "08-03")], String::new()),
        ),
    ];
    let misses: Vec<String> = cases
        .iter()
        .filter_map(|(lang, query, want)| {
            let got = reading(&analyzer(lang), query);
            (&got != want).then(|| format!("{lang} {query:?}: got {got:?}, want {want:?}"))
        })
        .collect();
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

#[test]
fn grammar_accepted_readings_keep_their_spans() {
    let cases: &[(&str, &str, &[&str])] = &[
        ("en", "july 31 to 2 hours from now", &["july", "31 to 2 hours from now"]),
        ("en", "july 31 to 2 days from now", &["july 31 to 2 days from now"]),
        ("en", "july 31 to 2 weeks from now", &["july 31 to 2 weeks from now"]),
        ("en", "july 31 to 2 o clock", &["july 31", "2 o clock"]),
        ("en", "july 31 to 2 o ' clock", &["july 31", "2 o ' clock"]),
        ("en", "july 31 to 2 o\u{2019} clock", &["july 31", "2 o\u{2019} clock"]),
        ("nl", "van 20 tot 5 May", &["van 20 tot 5"]),
        ("nl", "31 en 2 december", &["2 december"]),
        ("en", "31 and 2 of july", &["2 of july"]),
        ("es", "31 y 2 de julio", &["2 de julio"]),
        ("nl", "juli 31 t m 2", &["juli 31"]),
        ("en", "May 31 T. M. 2", &["May 31"]),
        ("en", "july 31\u{2014}2", &["july 31"]),
        ("es", "julio 31 al el 2", &["julio 31"]),
        ("nl", "juli 31e tot de 2e", &["juli 31e"]),
        ("nl", "juli 31 tot het 2", &["juli 31"]),
        ("en", "july 31. to 2", &["july 31"]),
        ("en", "meet July 31. To 2 people", &["July 31"]),
        ("nl", "juli 31. tot 2", &["juli 31"]),
        ("es", "31. al 2 de julio", &["2 de julio"]),
    ];
    for &(lang, query, want) in cases {
        let got = reading(&analyzer(lang), query);
        let surfaces: Vec<_> = got.0.iter().map(|row| row.0.as_str()).collect();
        assert_eq!(surfaces, want, "{lang} {query:?}: {got:?}");
    }
}

#[test]
fn invalid_spanish_clock_tails_keep_the_pair_refused() {
    let wrong = misses("es", &[("julio 31 al 24:01", "julio 31 24 01"), ("julio 31 al 24:30", "julio 31 24 30")]);
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}
