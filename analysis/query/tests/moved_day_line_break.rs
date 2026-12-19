//! A length that moves a day may cross one line break, as every grammar
//! mention may, but not a paragraph break. The query's own readers of
//! such a phrase (a refused length moving a day, a half after a unit)
//! follow the same rule, so a whole and a fractional length agree: `2
//! weeks` + line break + `after today` is one filter, and so is `1.5
//! weeks` + line break + `after today` (12:00 on 2026-07-24), each as on
//! one line.
//! Reference: 2026-07-14.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Each filter as its comparison and bounds, or its surface when it is not
/// temporal, with the free text left over.
type Reading = (Vec<(QueryComparisonOp, Option<i64>, Option<i64>, String)>, String);

fn reading(analyzer: &OnePassQueryAnalyzer, query: &str) -> Reading {
    let plan = analyzer.analyze(query).unwrap();
    let filters = plan
        .filters
        .iter()
        .map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                (f.comparison, t.start_epoch_seconds, t.end_epoch_seconds, String::new())
            }
            _ => (f.comparison, None, None, f.surface.clone()),
        })
        .collect();
    (filters, plan.free_text)
}

const QUERIES: &[&str] = &[
    "2 weeks\nafter today",
    "2 weeks\r\nafter today",
    "less than 2 weeks\nafter today",
    "2 weeks\nbefore christmas",
    "3 days\nago",
    "1.5 weeks\nafter today",
    "1.5 weeks\r\nafter today",
    "1.5 months\nafter today",
    "less than 1.5 months\nafter today",
    "more than 1.5 months\nbefore today",
    "1 1/2 months\nafter today",
    "1.5\nmonths after today",
    "a month and a half\nafter today",
    "a month and\na half after today",
    "1,5 semanas\ndespués de hoy",
    "2 semanas\ndespués de hoy",
    "un mes y medio\ndespués de hoy",
    "un mes y\nmedio después de hoy",
    "2 weken\nna vandaag",
    "1,5 week\nna vandaag",
    "1,5 weken\nna vandaag",
    "1,5 weken na\nvandaag",
    "een maand en een half\nna vandaag",
    "foo\nna vandaag",
    "1\n3/2 days",
    "1\r\n3/2 days",
    "less than 1\n3/2 days",
    "1\n3/2 weeks after today",
    "1\n3/2 días",
    "1\n3/2 maanden",
    "1\n3/2 hours",
    "2 days\nand 1.5 months after today",
    "2 days and\n1.5 months after today",
    "1 month and\n½ years after today",
    "We liggen 1,5 week voor\nMorgen beginnen we.",
    "1.5 weeks after the day\nafter tomorrow",
    "1,5 week na\nde maandag",
    "1.5 business\ndays after today",
    "1,5 días\nhábiles después de hoy",
    "½\nmonths after today",
    "1½\nmonths after today",
    "in 1 month\nand a half",
];

/// Each query reads as its twin with the line break as a space, in every
/// default profile.
#[test]
fn a_move_across_one_line_break_reads_as_on_one_line() {
    let mut failures = Vec::new();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for query in QUERIES {
            let twin = query.replace("\r\n", " ").replace('\n', " ");
            let (got, want) = (reading(&analyzer, query), reading(&analyzer, &twin));
            if got != want {
                failures.push(format!("{language} {query:?}: got {got:?}, want as {twin:?}: {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// The whole lengths stay one filter, a day or week fraction moves the
/// day by its exact hours, and a day after a word that is no length
/// still reads.
#[test]
fn whole_and_fractional_lengths_move_a_day_across_a_line_break() {
    use QueryComparisonOp::{Gte, Range};
    let day = |d: u32| Some(turbo_query::DateTime::parse(&format!("2026-07-{d}T00:00")).unwrap().local_seconds());
    let noon = day(24).map(|s| s + 12 * 3600);
    let moved = || (vec![(Range, noon, noon.map(|s| s + 3600), String::new())], String::new());
    let cases: [(&str, &str, Reading); 7] = [
        ("en", "2 weeks\nafter today", (vec![(Range, day(28), day(29), String::new())], String::new())),
        ("nl", "2 weken\nna vandaag", (vec![(Range, day(28), day(29), String::new())], String::new())),
        ("en", "1.5 weeks\nafter today", moved()),
        ("es", "1.5 weeks\nafter today", moved()),
        ("nl", "1,5 week\nna vandaag", moved()),
        ("nl", "1,5 weken\nna vandaag", moved()),
        ("nl", "foo\nna vandaag", (vec![(Gte, day(15), None, String::new())], "foo".to_owned())),
    ];
    let failures: Vec<String> = cases
        .iter()
        .filter_map(|(language, query, want)| {
            let got = reading(&analyzer(language), query);
            (&got != want).then(|| format!("{language} {query:?}: got {got:?}, want {want:?}"))
        })
        .collect();
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// A paragraph break ends the phrase: the length and the day read apart.
#[test]
fn a_paragraph_break_ends_the_move() {
    use QueryComparisonOp::{Eq, Gte};
    let day = |d: u32| Some(turbo_query::DateTime::parse(&format!("2026-07-{d}T00:00")).unwrap().local_seconds());
    let apart = (vec![(Eq, None, None, String::new()), (Gte, day(15), None, String::new())], String::new());
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        for query in ["2 weeks\n\nafter today", "1.5 weeks\n\nafter today", "2 weeks\n\u{2029}after today"] {
            let got = reading(&analyzer(language), query);
            if got != apart {
                failures.push(format!("{language} {query:?}: got {got:?}, want {apart:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// A refused phrase that starts a new paragraph reads nothing, as it does
/// alone: the words before the paragraph break are no part of it, neither
/// a comparison (`less than`) nor a word before a vulgar fraction.
#[test]
fn a_refused_phrase_after_a_paragraph_break_reads_nothing() {
    let cases = [
        ("en", "hello\n\n½ months after today"),
        ("en", "1\n\n½ months after today"),
        ("en", "hello\n\n½\nmonths\nafter\ntoday"),
        ("en", "less than\n\n1.5 months after today"),
        ("en", "less than\n\n1.5 weeks after today"),
        ("en", "less\n\nthan 1.5 months after today"),
        ("nl", "minder dan\n\n1,5 week na vandaag"),
        ("nl", "hallo\n\n½ maand na vandaag"),
    ];
    let failures: Vec<String> = cases
        .iter()
        .filter_map(|(language, query)| {
            let (filters, free) = reading(&analyzer(language), query);
            (!filters.is_empty())
                .then(|| format!("{language} {query:?}: got {filters:?}, free {free:?}; want no filter"))
        })
        .collect();
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}
