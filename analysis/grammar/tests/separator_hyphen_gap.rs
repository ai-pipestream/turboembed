//! A separator and a hyphen in one comparator gap read as a space and
//! a hyphen in the document grammar: the hyphen is loose, so the head
//! across it does not form. `no<U+2060>-less than 3 hours after today`
//! is the plain day range, and `less<U+2060>-than` degrades like `less
//! -than`, in English and Spanish alike.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// Each row's surface, modifier and bounds, read on 2026-07-14.
fn rows(annotator: &TimeAnnotator, text: &str) -> Vec<(String, String, Option<i64>, Option<i64>)> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let rows = annotator.find(text, ViewId::SOURCE, Some(reference));
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans
        .iter()
        .map(|(ix, span)| {
            let r = rows.get(ix);
            (text[span.range()].to_string(), r.modifier.to_string(), r.start, r.end)
        })
        .collect()
}

#[test]
fn a_separator_then_hyphen_gap_leaves_the_english_head_plain() {
    let english = TimeAnnotator::english();
    let j = "\u{2060}";
    let b = "\u{200b}";
    let f = "\u{feff}";
    let start = Some(local("2026-07-14T00:00"));
    let end = Some(local("2026-07-14T03:00"));
    let plain = ("less than 3 hours after today".to_owned(), "before".to_owned(), start, end);
    for query in [
        format!("no{j}-less than 3 hours after today"),
        format!("not{j}-less than 3 hours after today"),
        format!("no{f}-less than 3 hours after today"),
        format!("no{b}-less than 3 hours after today"),
        format!("no-{j}less than 3 hours after today"),
        "no -less than 3 hours after today".to_owned(),
    ] {
        assert_eq!(rows(&english, &query), vec![plain.clone()], "{query:?}");
    }
    // A tight hyphen keeps the negation and includes the shifted instant.
    let tight = "no-less than 3 hours after today";
    assert_eq!(rows(&english, tight), vec![(tight.to_owned(), "since".to_owned(), end, None)]);
}

#[test]
fn a_separator_then_hyphen_gap_leaves_the_spanish_head_plain() {
    let spanish = TimeAnnotator::spanish();
    let j = "\u{2060}";
    let start = Some(local("2026-07-14T00:00"));
    let end = Some(local("2026-07-14T03:00"));
    let plain = ("menos de 3 horas después de hoy".to_owned(), "before".to_owned(), start, end);
    for query in [format!("no{j}-menos de 3 horas después de hoy"), "no -menos de 3 horas después de hoy".to_owned()]
    {
        assert_eq!(rows(&spanish, &query), vec![plain.clone()], "{query:?}");
    }
}

#[test]
fn a_plain_separator_then_hyphen_gap_degrades_like_its_space_control() {
    let english = TimeAnnotator::english();
    let j = "\u{2060}";
    let degraded = vec![
        ("3 hours".to_owned(), String::new(), None, None),
        ("after today".to_owned(), "after".to_owned(), Some(local("2026-07-14T00:00")), None),
    ];
    for query in [format!("less{j}-than 3 hours after today"), "less -than 3 hours after today".to_owned()] {
        assert_eq!(rows(&english, &query), degraded, "{query:?}");
    }
}
