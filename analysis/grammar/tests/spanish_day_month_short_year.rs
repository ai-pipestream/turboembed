//! The Spanish day-month-year grammar: a bare two-digit number after
//! `<day> de <month>` is no short year, as after the month alone, and
//! `en <year>` and a glued `-<year>` keep the day.

use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

/// Each mention of `text` as its surface, timex and ambiguity.
fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<(String, String, bool)> {
    let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T12:00"));
    times
        .spans
        .iter()
        .map(|(i, span)| {
            let m = times.get(i);
            (text[span.range()].to_owned(), m.timex.to_owned(), m.ambiguous)
        })
        .collect()
}

#[test]
fn a_bare_short_year_after_a_day_and_month_is_no_year() {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        for text in ["2 de julio 10 kg", "el 2 de julio 10 kg", "2 de julio 10", "2 de julio 99"] {
            assert_eq!(
                mentions(&annotator, text),
                [("2 de julio".to_owned(), "XXXX-07-02".to_owned(), true)],
                "{text}"
            );
        }
        // A said short year and a bare full year still read.
        for text in ["2 de julio de 10", "2 de julio del 10", "2 de julio 2010", "2 de julio de 2010"] {
            assert_eq!(mentions(&annotator, text), [(text.to_owned(), "2010-07-02".to_owned(), false)], "{text}");
        }
    }
}

#[test]
fn en_and_a_glued_year_keep_the_day() {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        for (text, timex) in [
            ("28 de febrero en 2032", "2032-02-28"),
            ("28 de febrero-2032", "2032-02-28"),
            ("29 de febrero en 2032", "2032-02-29"),
            ("29 de febrero-2032", "2032-02-29"),
            ("28 de febrero en 10", "2010-02-28"),
        ] {
            assert_eq!(mentions(&annotator, text), [(text.to_owned(), timex.to_owned(), false)], "{text}");
        }
        // The month alone keeps its own readings, and a glued short
        // year reads nothing.
        for (text, timex) in [("febrero en 2032", "2032-02"), ("febrero-2032", "2032-02")] {
            assert_eq!(mentions(&annotator, text), [(text.to_owned(), timex.to_owned(), false)], "{text}");
        }
        assert!(mentions(&annotator, "28 de febrero-32").is_empty(), "glued short year");
    }
}
