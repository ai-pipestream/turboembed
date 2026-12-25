//! A dash-glued Spanish indefinite article before the second. `un-2º`,
//! `un-segundo`, and the adjective form `un-solo-segundo` are the unit
//! word after the article, never the 2nd of a month: the day is refused
//! as it is for the spaced forms, on the document annotator and its
//! query twin. The definite article and a longer ordinal keep their
//! day, dash or no dash, as `ordinal_after_article.rs` pins for queries.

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
fn a_glued_un_before_a_second_is_no_day() {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        for (text, surface) in [
            ("un-2º de agosto", "agosto"),
            ("un-segundo de agosto", "agosto"),
            ("un-solo-segundo de agosto", "agosto"),
            ("un 2º de agosto", "agosto"),
            ("un segundo de agosto", "un segundo"),
            ("un solo segundo de agosto", "agosto"),
        ] {
            let want: Vec<(String, String)> = if surface == "un segundo" {
                vec![("un segundo".to_owned(), "PT1S".to_owned()), ("agosto".to_owned(), "XXXX-08".to_owned())]
            } else {
                vec![(surface.to_owned(), "XXXX-08".to_owned())]
            };
            assert_eq!(mentions(&annotator, text), want, "{text}");
        }
    }
}

/// A second that opens a day range keeps its day on the document
/// annotator and its query twin: the range stands whole with its
/// three-day length, as the longer-ordinal neighbour already reads.
#[test]
fn a_spanish_second_that_opens_a_range_keeps_its_day() {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        for (text, surface, timex) in [
            ("un 2º-5º de agosto", "2º-5º de agosto", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("un segundo a quinto de agosto", "segundo a quinto de agosto", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("un 2º a 5º de agosto", "2º a 5º de agosto", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("un 3º-5º de agosto", "3º-5º de agosto", "(XXXX-08-03,XXXX-08-05,P2D)"),
            ("un 2º hasta el 5º de agosto", "2º hasta el 5º de agosto", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("un 2º de agosto al 5º de septiembre", "2º de agosto al 5º de septiembre", "(XXXX-08-02,XXXX-09-05,P34D)"),
            ("un 2º al 5 de agosto", "2º al 5 de agosto", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("un segundo a 5 de agosto", "segundo a 5 de agosto", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("un segundo al 5 de agosto", "segundo al 5 de agosto", "(XXXX-08-02,XXXX-08-05,P3D)"),
            ("un segundo a cinco de agosto", "segundo a cinco de agosto", "(XXXX-08-02,XXXX-08-05,P3D)"),
        ] {
            assert_eq!(mentions(&annotator, text), [(surface.to_owned(), timex.to_owned())], "{text}");
        }
    }
}

#[test]
fn glued_neighbours_keep_their_readings() {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        for (text, surface, timex) in [
            ("el 2º de agosto", "2º de agosto", "XXXX-08-02"),
            ("el-2º de agosto", "2º de agosto", "XXXX-08-02"),
            ("el segundo de agosto", "segundo de agosto", "XXXX-08-02"),
            ("el-segundo de agosto", "segundo de agosto", "XXXX-08-02"),
            ("el-22º de agosto", "22º de agosto", "XXXX-08-22"),
            ("un 22º de agosto", "22º de agosto", "XXXX-08-22"),
        ] {
            assert_eq!(mentions(&annotator, text), [(surface.to_owned(), timex.to_owned())], "{text}");
        }
    }
}
