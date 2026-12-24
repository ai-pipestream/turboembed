//! In a document, a half before one line break starts a count as it
//! does on one line, in English, Spanish and Dutch: the length before
//! it keeps its plain reading. A paragraph break still starts nothing,
//! so the half there stays with the length before it.
//! Reference date Tuesday 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

/// The surfaces of the mentions found in `text`.
fn surfaces(annotator: &TimeAnnotator, text: &str) -> Vec<String> {
    let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
    times.spans.iter().map(|(_, span)| text[span.range()].to_owned()).collect()
}

fn check(name: &str, annotator: &TimeAnnotator, rows: &[(&str, &[&str])]) {
    let mut misses = Vec::new();
    for &(text, want) in rows {
        let got = surfaces(annotator, text);
        if got != want {
            misses.push(format!("{name} {text:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn an_english_half_before_one_line_break_starts_a_count_in_a_document() {
    check(
        "en",
        &TimeAnnotator::english(),
        &[
            ("1 week and a half a dozen", &["1 week"]),
            ("1 week and a half\na dozen", &["1 week"]),
            ("1 week and a half \n a dozen", &["1 week"]),
            ("1 week and a half\n\na dozen", &["1 week and a half"]),
            ("2 hours and half a liter", &["2 hours"]),
            ("2 hours and half\na liter", &["2 hours"]),
            ("1 week and a half", &["1 week and a half"]),
        ],
    );
}

#[test]
fn a_spanish_half_before_one_line_break_starts_a_count_in_a_document() {
    check(
        "es",
        &TimeAnnotator::spanish(),
        &[
            ("1 año y medio millón", &["1 año"]),
            ("1 año y medio\nmillón", &["1 año"]),
            ("1 año y medio\n\nmillón", &["1 año y medio"]),
            ("1 semana y media docena", &["1 semana"]),
            ("1 semana y media\ndocena", &["1 semana"]),
            // An accent on the half, composed or decomposed, folds as
            // the plain spelling does, as it does in the query.
            ("1 semana y média docena", &["1 semana"]),
            ("1 semana y média\ndocena", &["1 semana"]),
            ("1 semana y me\u{301}dia docena", &["1 semana"]),
            ("1 semana y me\u{301}dia\ndocena", &["1 semana"]),
            ("1 año y médio millón", &["1 año"]),
            ("1 año y médio\nmillón", &["1 año"]),
            ("1 año y me\u{301}dio millón", &["1 año"]),
            ("1 año y me\u{301}dio\nmillón", &["1 año"]),
        ],
    );
}

#[test]
fn a_dutch_half_before_one_line_break_starts_a_count_in_a_document() {
    check(
        "nl",
        &TimeAnnotator::dutch(),
        &[
            ("1 week en een half dozijn", &["1 week"]),
            ("1 week en een half\ndozijn", &["1 week"]),
            ("1 week en een half\n\ndozijn", &["1 week en een half"]),
            ("1 jaar en half miljoen", &["1 jaar"]),
            ("1 jaar en half\nmiljoen", &["1 jaar"]),
        ],
    );
}
