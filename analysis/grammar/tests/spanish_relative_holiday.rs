//! A Spanish holiday with a relative word before it, and a move from a
//! holiday that has its article. `la próxima navidad` is the holiday's
//! next date and `la pasada navidad` its last. A year said after the
//! holiday names it: `la próxima navidad de 2027` is Christmas 2027, with
//! the relative word inside the mention. A single move reads past the
//! article as the counted one does: `3 días después de la navidad`.
//! Reference: Tuesday 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<(String, String)> {
    let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T12:00"));
    times.spans.iter().map(|(i, span)| (text[span.range()].to_owned(), times.get(i).timex.to_string())).collect()
}

fn check(rows: &[(&str, &str, &str)]) {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        for (text, surface, timex) in rows {
            assert_eq!(mentions(&annotator, text), [((*surface).to_owned(), (*timex).to_owned())], "{text}");
        }
    }
}

#[test]
fn a_relative_word_before_a_holiday_names_its_next_or_last_date() {
    check(&[
        ("la próxima navidad", "próxima navidad", "2026-12-25"),
        ("la pasada navidad", "pasada navidad", "2025-12-25"),
        ("la última navidad", "última navidad", "2025-12-25"),
        ("la siguiente navidad", "siguiente navidad", "2026-12-25"),
        ("el próximo halloween", "próximo halloween", "2026-10-31"),
        ("el pasado halloween", "pasado halloween", "2025-10-31"),
        ("el próximo viernes santo", "próximo viernes santo", "2027-03-26"),
        ("el pasado viernes santo", "pasado viernes santo", "2026-04-03"),
        ("la próxima nochevieja", "próxima nochevieja", "2026-12-31"),
    ]);
}

#[test]
fn a_year_after_the_holiday_names_it() {
    check(&[
        ("la próxima navidad de 2027", "próxima navidad de 2027", "2027-12-25"),
        ("la próxima navidad 2027", "próxima navidad 2027", "2027-12-25"),
        ("próxima navidad, 2027", "próxima navidad, 2027", "2027-12-25"),
        ("la pasada navidad de 2024", "pasada navidad de 2024", "2024-12-25"),
        ("el próximo halloween de 2028", "próximo halloween de 2028", "2028-10-31"),
        ("el próximo viernes santo de 2028", "próximo viernes santo de 2028", "2028-04-14"),
        ("próximo año nuevo 2028", "próximo año nuevo 2028", "2028-01-01"),
        (
            "de 3 a 5 días después de la próxima navidad de 2027",
            "de 3 a 5 días después de la próxima navidad de 2027",
            "(2027-12-28,2027-12-30,P2D)",
        ),
        // With no relative word the year reads as before.
        ("la navidad de 2027", "navidad de 2027", "2027-12-25"),
    ]);
}

#[test]
fn a_single_move_reads_past_the_article_of_a_holiday() {
    check(&[
        ("3 días después de la navidad", "3 días después de la navidad", "2026-12-28"),
        ("3 días antes de la navidad", "3 días antes de la navidad", "2026-12-22"),
        ("3 días a partir de la navidad", "3 días a partir de la navidad", "2026-12-28"),
        ("3 días después de la próxima navidad", "3 días después de la próxima navidad", "2026-12-28"),
        ("3 días antes de la próxima navidad", "3 días antes de la próxima navidad", "2026-12-22"),
        ("3 días a partir de la próxima navidad", "3 días a partir de la próxima navidad", "2026-12-28"),
        ("2 semanas antes de la nochebuena", "2 semanas antes de la nochebuena", "2026-12-10"),
        ("3 días después de la navidad de 2027", "3 días después de la navidad de 2027", "2027-12-28"),
    ]);
}
