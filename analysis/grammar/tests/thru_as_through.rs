//! `thru` next to an ambiguous month reads as `through` does: `open
//! thru May` names `May`, and `this may thru` keeps `this may`.
//! Reference: Tuesday 2026-07-14.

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
fn thru_reads_an_ambiguous_month_as_through_does() {
    let english = TimeAnnotator::english();
    for (thru, through, want) in [
        ("open thru May", "open through May", vec!["May".to_string()]),
        ("this may thru", "this may through", vec!["this may".to_string()]),
        ("this march thru", "this march through", vec!["this march".to_string()]),
    ] {
        assert_eq!(surfaces(&english, thru), want, "{thru}");
        assert_eq!(surfaces(&english, through), want, "{through}");
    }
    // A clause that continues past the month still reads no date.
    assert!(surfaces(&english, "this may take longer").is_empty());
}
