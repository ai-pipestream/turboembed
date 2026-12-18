//! A point that starts a range is not moved, and it is not moved without
//! the words that end its hour either: `tomorrow at 9 o'clock to friday`
//! is not cut to `tomorrow at 9`, nor Dutch `morgen om 9 uur tot vrijdag`
//! to `morgen om 9`. With nothing after the hour the point is moved.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

/// Each row's surface, modifier and start, read on 2026-07-14.
fn rows(annotator: &TimeAnnotator, text: &str) -> Vec<(String, String, Option<i64>)> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let rows = annotator.find(text, ViewId::SOURCE, Some(reference));
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans
        .iter()
        .map(|(ix, span)| {
            let r = rows.get(ix);
            (text[span.range()].to_string(), r.modifier.to_string(), r.start)
        })
        .collect()
}

fn row(surface: &str, modifier: &str, start: Option<i64>) -> (String, String, Option<i64>) {
    (surface.to_string(), modifier.to_string(), start)
}

#[test]
fn an_english_hour_keeps_the_words_that_end_it() {
    let english = TimeAnnotator::english();
    let friday = row("friday", "", local("2026-07-17T00:00"));
    for (tail, hour) in [
        ("o'clock", "2026-07-15T09:00"),
        ("o\u{2019}clock", "2026-07-15T09:00"),
        ("o clock", "2026-07-15T09:00"),
        ("oclock", "2026-07-15T09:00"),
        ("am", "2026-07-15T09:00"),
        ("pm", "2026-07-15T21:00"),
        ("p.m.", "2026-07-15T21:00"),
        ("a m", "2026-07-15T09:00"),
    ] {
        let text = format!("3 days after tomorrow at 9 {tail} to friday");
        let point = format!("after tomorrow at 9 {tail}");
        let want = [row("3 days", "", None), row(&point, "after", local(hour)), friday.clone()];
        assert_eq!(rows(&english, &text), want, "{text}");
    }
    let text = "3 days after tomorrow at 9 o'clock";
    assert_eq!(rows(&english, text), [row(text, "", local("2026-07-18T09:00"))]);
    // A full stop that ends the sentence does not hold the move back.
    let moved = "3 days after tomorrow at 9";
    assert_eq!(
        rows(&english, "3 days after tomorrow at 9. Then we left."),
        [row(moved, "", local("2026-07-18T09:00"))]
    );
}

#[test]
fn a_dutch_hour_keeps_its_uur() {
    let dutch = TimeAnnotator::dutch();
    let text = "3 dagen na morgen om 9 uur tot vrijdag";
    let want = [row("3 dagen", "", None), row("na morgen om 9 uur", "after", local("2026-07-15T09:00"))];
    assert_eq!(rows(&dutch, text)[..2], want, "{text}");
    let text = "3 dagen na morgen om 9 uur";
    assert_eq!(rows(&dutch, text), [row(text, "", local("2026-07-18T09:00"))]);
}
