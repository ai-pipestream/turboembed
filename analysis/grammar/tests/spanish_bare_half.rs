//! A bare Spanish half in document text. While this year's half has not
//! ended it is that half, as one concrete range. Once it has ended the
//! year stays open, as it does for a bare quarter: a report written in
//! July about `el primer semestre` may mean the half that just closed,
//! so the mention is marked ambiguous and is never stamped with next
//! year alone.

use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

/// Each mention of `text` as its surface, timex and ambiguity.
fn mentions(annotator: &TimeAnnotator, text: &str, reference: &str) -> Vec<(String, String, bool)> {
    let times = annotator.find(text, ViewId::SOURCE, DateTime::parse(reference));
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
fn a_bare_half_that_has_ended_keeps_its_year_open() {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        for (text, surface) in [
            ("resultados del primer semestre", "primer semestre"),
            ("el primer semestre", "primer semestre"),
            ("informe del 1.º semestre", "1.º semestre"),
        ] {
            assert_eq!(
                mentions(&annotator, text, "2026-07-14T12:00"),
                [(surface.to_owned(), "(XXXX-01-01,XXXX-07-01,P6M)".to_owned(), true)],
                "{text}"
            );
        }
        // The bare quarter it reads like.
        assert_eq!(
            mentions(&annotator, "el primer trimestre", "2026-07-14T12:00"),
            [("primer trimestre".to_owned(), "(XXXX-01-01,XXXX-04-01,P3M)".to_owned(), true)]
        );
    }
}

#[test]
fn a_bare_half_that_has_not_ended_is_this_years() {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        for (text, reference, surface, timex) in [
            ("el segundo semestre", "2026-07-14T12:00", "segundo semestre", "(2026-07-01,2027-01-01,P6M)"),
            ("resultados del segundo semestre", "2026-07-14T12:00", "segundo semestre", "(2026-07-01,2027-01-01,P6M)"),
            ("resultados del primer semestre", "2026-03-02T12:00", "primer semestre", "(2026-01-01,2026-07-01,P6M)"),
            ("el segundo semestre", "2026-03-02T12:00", "segundo semestre", "(2026-07-01,2027-01-01,P6M)"),
        ] {
            assert_eq!(
                mentions(&annotator, text, reference),
                [(surface.to_owned(), timex.to_owned(), false)],
                "{text} at {reference}"
            );
        }
    }
}

#[test]
fn a_half_with_its_year_is_unchanged() {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        for (text, surface, timex) in [
            ("el primer semestre del año", "el primer semestre del año", "(2026-01-01,2026-07-01,P6M)"),
            ("el primer semestre de 2025", "primer semestre de 2025", "(2025-01-01,2025-07-01,P6M)"),
        ] {
            assert_eq!(
                mentions(&annotator, text, "2026-07-14T12:00"),
                [(surface.to_owned(), timex.to_owned(), false)],
                "{text}"
            );
        }
    }
}
