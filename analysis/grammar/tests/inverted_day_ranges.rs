//! Two days of one month whose first is after its last (`july 31 to 2`,
//! `del 31 al 2 de julio`, `van 31 tot 2 juli`) name no days of that
//! month (#4160). The range rules read the whole pair and the resolver
//! gives it no span, so the mention drops out with its words: no range
//! over eleven months, and no shorter reading of a part of it. The same
//! holds however the days and the month are written, because the rule
//! that reads the pair in order is the rule that refuses it backwards.
//! Document and query grammars agree. Reference: 2026-07-14.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

type Row = (String, Option<i64>, Option<i64>);

fn rows(annotator: &TimeAnnotator, text: &str) -> Vec<Row> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let rows = annotator.find(text, ViewId::SOURCE, Some(reference));
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans
        .iter()
        .map(|(ix, span)| {
            let r = rows.get(ix);
            (text[span.range()].to_string(), r.start, r.end)
        })
        .collect()
}

fn day(s: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{s}T00:00:00")).unwrap().local_seconds())
}

/// The document and the query grammar of each language.
fn grammars(lang: &str) -> [TimeAnnotator; 2] {
    match lang {
        "en" => [TimeAnnotator::english(), TimeAnnotator::english_for_queries()],
        "es" => [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()],
        _ => [TimeAnnotator::dutch(), TimeAnnotator::dutch_for_queries()],
    }
}

const ENGLISH: &[&str] = &[
    "july 31 to 2",
    "july 31-2",
    "july 31 - 2",
    "july 31 through 2",
    "July 31-2, 2026",
    "31 to 2 of july",
    "between 31 and 2 of july",
    "from the 31st to the 2nd of july",
    "from 31 to 2 july",
    "between 31 and 2 july",
    // The month on both sides, under another spelling, and days in words.
    "july 31 to july 2",
    "july 10 to july 1",
    "may 20 to may 5",
    "july 31 to 2 jul",
    "may twentieth to fifth",
    // A full stop, a colon or a word after the last day is no clock.
    "july 31 to 2.",
    "july 31 to 2:",
    "july 31 to 2 a meeting",
    "july 31 to 2 a.",
    "july 31 to 2 o big clock",
    // Invalid hours and foreign marks are no clock or duration in English.
    "july 31 to 25 pm",
    "july 31 to 13 pm",
    "july 31 to 2:75",
    "july 31 to 2:5",
    "july 31 to 25:00",
    "july 31 to 25 o'clock",
    "july 31 to 2 uur",
    "july 31 to 2 hs",
    "july 31 to 2 horas",
];

const SPANISH: &[&str] = &[
    "del 31 al 2 de julio",
    "de 31 a 2 de julio",
    "desde el 31 al 2 de julio",
    "entre 31 y 2 de julio",
    "julio 31 al 2",
    "jul. 31 al 2",
    "del 31 al 2 de julio de 2026",
    "del 31 al 2 del próximo mes",
    "del 31 de julio al 2 de julio",
    "del veinte al cinco de mayo",
    "del tres al uno de julio",
    "del 30mo al 2do de julio",
    "del 31.º al 2.º de julio",
    "julio 31 al 2 uur",
    "julio 31 al 2 o'clock",
    "julio 31 al 24:01",
];

const DUTCH: &[&str] = &[
    "van 31 tot 2 juli",
    "31 tot 2 juli",
    "van 31 tot en met 2 juli",
    "31 t/m 2 juli",
    "van de 31e tot de 2e juli",
    "van 31 juli tot 2 juli",
    "juli 31 tot 2",
    "juli 31 tot en met 2",
    "juli 31 tot 2.",
    "juli 31 tot 2 u",
    "van twintig tot vijf mei",
    "volgende maand van 31 tot 2",
    "juli 31 tot 2 pm",
    "juli 31 tot 2 a m",
    "juli 31 tot 2 hs",
    "juli 31 tot 2 horas",
    "juli 31 tot 2 hrs",
    "juli 31 tot 2 o'clock",
];

#[test]
fn a_backwards_day_pair_in_one_month_reads_nothing() {
    let mut wrong = Vec::new();
    for (lang, texts) in [("en", ENGLISH), ("es", SPANISH), ("nl", DUTCH)] {
        for (grammar, annotator) in ["document", "query"].iter().zip(grammars(lang)) {
            for text in texts {
                let got = rows(&annotator, text);
                if !got.is_empty() {
                    wrong.push(format!("{lang} {grammar} {text:?}: {got:?}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// The same shapes in order, equal days and two months read one range
/// over the whole text.
#[test]
fn the_same_pairs_in_order_read_their_range() {
    let cases = [
        ("en", "july 2 to 31", "2026-07-02", "2026-07-31"),
        ("en", "july 2 to july 31", "2026-07-02", "2026-07-31"),
        ("en", "july 3 to 3", "2026-07-03", "2026-07-03"),
        ("en", "from 1 to 3 july", "2026-07-01", "2026-07-03"),
        ("en", "from the 1st to the 3rd july", "2026-07-01", "2026-07-03"),
        ("en", "july 31 to august 2", "2026-07-31", "2026-08-02"),
        ("en", "december 31 to january 2", "2026-12-31", "2027-01-02"),
        ("es", "del 2 al 31 de julio", "2026-07-02", "2026-07-31"),
        ("es", "del 3 al 3 de julio", "2026-07-03", "2026-07-03"),
        ("es", "del 31 de julio al 2 de agosto", "2026-07-31", "2026-08-02"),
        ("nl", "van 2 tot 31 juli", "2026-07-02", "2026-07-31"),
        ("nl", "van de 1e tot de 3e juli", "2026-07-01", "2026-07-03"),
        ("nl", "van 1 tot de 3e juli", "2026-07-01", "2026-07-03"),
        ("nl", "van 31 juli tot 2 augustus", "2026-07-31", "2026-08-02"),
    ];
    for (lang, text, first, last) in cases {
        let [document, _] = grammars(lang);
        assert_eq!(rows(&document, text), [(text.to_owned(), day(first), day(last))], "{lang} {text}");
    }
}

/// A clock after the last number makes it an hour: the rule stands down,
/// and the day and the clock read apart.
#[test]
fn a_clock_after_the_last_number_is_no_day_pair() {
    for (text, date, clock) in [
        ("july 31 to 2 pm", "july 31", "2 pm"),
        ("july 31 to 2pm", "july 31", "2pm"),
        ("july 31 to 24 pm", "july 31", "24 pm"),
        ("july 31 to 2 a.m.", "july 31", "2 a.m."),
        ("july 31 to 2 a m", "july 31", "2 a m"),
        ("july 31 to 2 p m", "july 31", "2 p m"),
        ("july 31 to 2 o'clock", "july 31", "2 o'clock"),
        ("july 31 to 2 o clock", "july 31", "2 o clock"),
        ("july 31 to 2 oclock", "july 31", "2 oclock"),
        ("july 31 to 2 o ' clock", "july 31", "2 o ' clock"),
        ("july 31 to 2 hrs", "july 31", "2 hrs"),
    ] {
        for annotator in grammars("en") {
            let surfaces: Vec<String> = rows(&annotator, text).into_iter().map(|(surface, ..)| surface).collect();
            assert_eq!(surfaces, [date, clock], "{text}");
        }
    }
    for annotator in grammars("es") {
        let surfaces: Vec<String> =
            rows(&annotator, "julio 31 al 2 hs").into_iter().map(|(surface, ..)| surface).collect();
        assert_eq!(surfaces, ["julio 31", "2 hs"]);
    }
    for annotator in grammars("nl") {
        let got = rows(&annotator, "juli 31 tot 2 uur");
        assert_eq!(got.len(), 1, "{got:?}");
        assert_eq!(got[0].0, "juli 31 tot 2 uur");
    }
}

/// Words that only look like a day pair keep their reading: Dutch `met`
/// and a slash join no two days, a first day the month does not have
/// (`feb 30 to 28`) stays the unresolved range it is on main, and a pair
/// from February 29 keeps its leap pairing (including before a tail that
/// is no clock).
#[test]
fn what_is_no_day_pair_keeps_its_reading() {
    for text in ["juli 31 met 2 vrienden", "juli 31 / 2"] {
        for annotator in grammars("nl") {
            assert_eq!(rows(&annotator, text), [("juli 31".to_owned(), day("2026-07-31"), None)], "{text}");
        }
    }
    for annotator in grammars("en") {
        assert_eq!(rows(&annotator, "feb 30 to 28"), [("feb 30 to 28".to_owned(), None, None)]);
        // A pair that starts on the leap day runs to the next year's February.
        let text = "february 29 to february 28";
        assert_eq!(rows(&annotator, text), [(text.to_owned(), day("2028-02-29"), day("2029-02-28"))]);
        for tail in ["pm", "am", ":30", " o'clock"] {
            let text =
                if tail.starts_with(':') { format!("feb 29 to 28{tail}") } else { format!("feb 29 to 28 {tail}") };
            let text = text.replace("  ", " ");
            let pair = "feb 29 to 28";
            assert_eq!(rows(&annotator, &text), [(pair.to_owned(), day("2028-02-29"), day("2029-02-28"))], "{text}");
        }
    }
    for annotator in grammars("es") {
        assert_eq!(
            rows(&annotator, "febrero 29 al 28 pm"),
            [("febrero 29 al 28".to_owned(), day("2028-02-29"), day("2029-02-28"))]
        );
    }
}
