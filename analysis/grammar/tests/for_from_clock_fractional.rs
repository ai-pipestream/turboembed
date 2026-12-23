//! At grammar level a length from a clock start is refused when it
//! does not move an instant exactly, as a moved point is: no mention
//! reads `for 1 month and 1.5 days from today at 9`. A window of a
//! fraction of a second has no end inside a second, so none is built and
//! its length and start read on their own.

use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<(String, String)> {
    let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T12:00"));
    times.spans.iter().map(|(i, span)| (text[span.range()].to_owned(), times.get(i).timex.to_owned())).collect()
}

#[test]
fn fractional_lengths_from_a_clock_read_nothing() {
    for annotator in [TimeAnnotator::english(), TimeAnnotator::english_for_queries()] {
        for text in [
            "for 1 month and 1.5 days from today at 9",
            "for 2 months and half a day from today at 9",
            "for 1 month and 1.5 days from now",
            "1 month and 1.5 days from today",
        ] {
            assert_eq!(mentions(&annotator, text), Vec::new(), "{text}");
        }
    }
}

#[test]
fn a_fraction_of_a_second_from_a_clock_start_reads_apart() {
    for annotator in [TimeAnnotator::english(), TimeAnnotator::english_for_queries()] {
        for (text, length, timex) in [
            ("for 0.5 seconds from today at 9", "0.5 seconds", "PT0.5S"),
            ("for 1.5 seconds from today at 9", "1.5 seconds", "PT1.5S"),
        ] {
            let want = [(length.to_owned(), timex.to_owned()), ("today at 9".to_owned(), "2026-07-14T09".to_owned())];
            assert_eq!(mentions(&annotator, text), want, "{text}");
        }
    }
}

#[test]
fn exact_lengths_from_a_clock_still_read() {
    for annotator in [TimeAnnotator::english(), TimeAnnotator::english_for_queries()] {
        for (text, timex) in [
            ("for 2 seconds from today at 9", "(2026-07-14T09,2026-07-14T09:00:02,PT2S)"),
            ("for 1.5 days from today at 9", "(2026-07-14T09:00:00,2026-07-15T21:00:00,P1.5D)"),
            ("for 1 week and 1.5 days from today at 9", "(2026-07-14T09:00:00,2026-07-22T21:00:00,P1W1.5D)"),
            ("for 1 month and 2 days from today at 9", "(2026-07-14T09:00:00,2026-08-16T09:00:00,P1M2D)"),
            ("for 1 month and 36 hours from today at 9", "(2026-07-14T09:00:00,2026-08-15T21:00:00,P1MT36H)"),
        ] {
            assert_eq!(mentions(&annotator, text), [(text.to_owned(), timex.to_owned())], "{text}");
        }
    }
}
