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
