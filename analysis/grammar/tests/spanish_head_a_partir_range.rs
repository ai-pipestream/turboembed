//! Spanish `más de` / `menos de` / `no menos de` moves with `a partir
//! de` keep binding when a non-range preposition or separator follows
//! the date, while real `a partir de` ranges still win in both document
//! and query grammars.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn check_both(text: &str, expected: &[(&str, &str)]) {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        assert_eq!(times.check(), Ok(()), "{text}");
        let rows = times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).timex)).collect::<Vec<_>>();
        assert_eq!(rows, expected, "{text}");
    }
}

#[test]
fn non_range_tails_after_a_partir_keep_the_moved_point() {
    for (text, mention, timex) in [
        ("más de 3 días a partir de hoy a la venta", "más de 3 días a partir de hoy", "2026-07-17"),
        ("más de 3 días a partir de hoy al cliente", "más de 3 días a partir de hoy", "2026-07-17"),
        (
            "menos de 3 días a partir de hoy a los usuarios",
            "menos de 3 días a partir de hoy",
            "(2026-07-15,2026-07-17,P2D)",
        ),
        ("más de 3 días a partir de hoy hasta aquí", "más de 3 días a partir de hoy", "2026-07-17"),
        ("más de 3 días a partir de ayer - urgente", "más de 3 días a partir de ayer", "2026-07-16"),
        ("más de 3 días a partir de hoy ~ urgente", "más de 3 días a partir de hoy", "2026-07-17"),
    ] {
        check_both(text, &[(mention, timex)]);
    }
}

#[test]
fn real_a_partir_ranges_stay_separate_from_the_duration() {
    let range_timex = "(2026-07-13,2026-07-17,P4D)";
    for (text, duration, duration_timex, range) in [
        (
            "menos de 3 días a partir del lunes hasta el viernes",
            "menos de 3 días",
            "P3D",
            "a partir del lunes hasta el viernes",
        ),
        (
            "más de 3 días a partir del lunes hasta el viernes",
            "más de 3 días",
            "P3D",
            "a partir del lunes hasta el viernes",
        ),
        (
            "no menos de 3 días a partir del lunes hasta el viernes",
            "no menos de 3 días",
            "P3D",
            "a partir del lunes hasta el viernes",
        ),
        ("menos de 3 días a partir del lunes al viernes", "menos de 3 días", "P3D", "a partir del lunes al viernes"),
        (
            "menos de 3 días a partir del lunes a el viernes",
            "menos de 3 días",
            "P3D",
            "a partir del lunes a el viernes",
        ),
        (
            "menos de 3 días a partir del lunes - el viernes",
            "menos de 3 días",
            "P3D",
            "a partir del lunes - el viernes",
        ),
        (
            "menos de 3 días a partir del lunes ~ el viernes",
            "menos de 3 días",
            "P3D",
            "a partir del lunes ~ el viernes",
        ),
        (
            "menos de 2 semanas a partir del lunes hasta el viernes",
            "menos de 2 semanas",
            "P2W",
            "a partir del lunes hasta el viernes",
        ),
    ] {
        check_both(text, &[(duration, duration_timex), (range, range_timex)]);
    }
}

#[test]
fn paragraph_break_keeps_the_from_move_and_next_paragraph_separate() {
    check_both(
        "menos de 3 días a partir de hoy\n\nHasta el viernes",
        &[("menos de 3 días a partir de hoy", "(2026-07-15,2026-07-17,P2D)"), ("Hasta el viernes", "XXXX-WXX-5")],
    );
}
