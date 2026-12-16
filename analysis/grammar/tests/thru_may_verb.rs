//! A bare lowercase `may` after `through` or `thru` is the verb before
//! a verb (`the drive thru may be closed`), not the month. It stays the
//! month where the clause ends or a date word follows (`thru may`,
//! `thru may 5`, `thru may 2027`). Reference: Tuesday 2026-07-14.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn surfaces(annotator: &TimeAnnotator, text: &str) -> Vec<String> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let rows = annotator.find(text, ViewId::SOURCE, Some(reference));
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans.iter().map(|(_, span)| text[span.range()].to_string()).collect()
}

#[test]
fn verb_may_after_through_or_thru_reads_no_date() {
    let english = TimeAnnotator::english();
    for text in [
        "a walk through may help",
        "the pass through may be blocked",
        "orders through may be delayed",
        "the drive thru may be closed",
        "drive thru may open late",
        "the drive thru may close early on holidays",
        "drive-thru may be busy",
        "orders thru may be delayed",
    ] {
        assert!(surfaces(&english, text).is_empty(), "{text}");
    }
}

#[test]
fn month_may_after_through_or_thru_still_reads() {
    let english = TimeAnnotator::english();
    for (thru, through, want) in [
        ("open thru may", "open through may", vec!["may".to_string()]),
        ("thru may 5", "through may 5", vec!["may 5".to_string()]),
        ("thru may 2027", "through may 2027", vec!["may 2027".to_string()]),
    ] {
        assert_eq!(surfaces(&english, thru), want, "{thru}");
        assert_eq!(surfaces(&english, through), want, "{through}");
    }
    // A capitalized `May` stays the month even before a verb phrase.
    assert_eq!(surfaces(&english, "open through May for pickup"), vec!["May".to_string()]);
}
