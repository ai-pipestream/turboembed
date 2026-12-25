//! An English second that opens a day range keeps its day on the
//! document annotator and its query twin: `a 2nd-5th of august` is the
//! range August 2 to 5 with its three-day length, as the definite
//! neighbour already reads. Without a range after it the article
//! still refuses the day, as `ordinal_after_article.rs` pins for
//! queries.

use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

/// Each mention of `text` as its surface and timex.
fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<(String, String)> {
    let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T12:00"));
    times
        .spans
        .iter()
        .map(|(i, span)| {
            let m = times.get(i);
            (text[span.range()].to_owned(), m.timex.to_owned())
        })
        .collect()
}

#[test]
fn an_english_second_that_opens_a_range_keeps_its_day() {
    for annotator in [TimeAnnotator::english(), TimeAnnotator::english_for_queries()] {
        for (text, surface, timex) in [
            ("a 2nd-5th of august trip", "2nd-5th of august", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("a 2nd to 5th august 2026 rental", "2nd to 5th august 2026", "(2026-08-02,2026-08-05,P3D)"),
            ("a 2nd - 4th september booking", "2nd - 4th september", "(XXXX-09-02,XXXX-09-04,P2D)"),
            ("a 2nd through 5th of august stay", "2nd through 5th of august", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("a full 2nd-5th of august", "2nd-5th of august", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("a 2nd to august 5th trip", "2nd to august 5th", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("a 2nd to fifth of august trip", "2nd to fifth of august", "(XXXX-08-02,XXXX-08-05,P3D)"),
        ] {
            assert_eq!(mentions(&annotator, text), [(surface.to_owned(), timex.to_owned())], "{text}");
        }
        assert_eq!(
            mentions(&annotator, "a 2nd of august"),
            [("august".to_owned(), "XXXX-08".to_owned())],
            "a 2nd of august"
        );
    }
}

/// The second day of the range may carry its own article, stand as a
/// plain number beside its month, or follow a weekday, and the first
/// day may carry its own month or year: each shape keeps the range
/// whole, as its definite neighbour already reads. A joiner with no
/// second day after it still names no day.
#[test]
fn every_second_endpoint_shape_keeps_the_range_whole() {
    for annotator in [TimeAnnotator::english(), TimeAnnotator::english_for_queries()] {
        for (text, surface, timex) in [
            ("a 2nd to the 5th of august trip", "2nd to the 5th of august", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("a 2nd through the 5th of august trip", "2nd through the 5th of august", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("a 2nd to august 5 trip", "2nd to august 5", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("a 2nd-5 august trip", "2nd-5 august", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("a 2nd to 5 of august", "2nd to 5 of august", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("a 2nd to five august", "2nd to five august", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("a 2nd to august five", "2nd to august five", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("a 2nd to 10 june 2026 visit", "2nd to 10 june 2026", "(2026-06-02,2026-06-10,P8D)"),
            ("a 2nd to friday the 7th of august", "2nd to friday the 7th of august", "(XXXX-08-02,XXXX-08-07,P5D)"),
            (
                "a 2nd august to 5th september 2026 trip",
                "2nd august to 5th september 2026",
                "(2026-08-02,2026-09-05,P34D)",
            ),
            ("a 2nd may to second june stay", "2nd may to second june", "(XXXX-05-02,XXXX-06-02,P31D)"),
            (
                "a 2nd of august to 5th of september",
                "2nd of august to 5th of september",
                "(XXXX-08-02,XXXX-09-05,P34D)",
            ),
            (
                "a 2nd august 2026 to 5th september trip",
                "2nd august 2026 to 5th september",
                "(2026-08-02,2026-09-05,P34D)",
            ),
        ] {
            assert_eq!(mentions(&annotator, text), [(surface.to_owned(), timex.to_owned())], "{text}");
        }
        assert_eq!(mentions(&annotator, "a 2nd march to the capitol"), [], "a 2nd march to the capitol");
        assert_eq!(
            mentions(&annotator, "a 2nd august to remember"),
            [("august".to_owned(), "XXXX-08".to_owned())],
            "a 2nd august to remember"
        );
    }
}
