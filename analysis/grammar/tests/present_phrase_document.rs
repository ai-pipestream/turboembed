//! The document annotator keeps a present phrase beside the time before
//! it and before a noun, as the Recognizers-Text readings do: only the
//! query grammar lets a neighbour qualify or refuse the phrase.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn surfaces(annotator: &TimeAnnotator, text: &str) -> Vec<String> {
    let rows = annotator.find(text, ViewId::SOURCE, Some(DateTime::parse("2026-07-14T15:00:00").unwrap()));
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans.iter().map(|(_, span)| text[span.range()].to_string()).collect()
}

#[test]
fn a_document_keeps_the_present_phrase_beside_its_neighbours() {
    let annotator = TimeAnnotator::english();
    let cases: &[(&str, &[&str])] = &[
        ("tomorrow at this time", &["tomorrow", "at this time"]),
        ("last year at the moment", &["last year", "at the moment"]),
        ("every day at this time", &["every day", "at this time"]),
        ("at this time every day", &["at this time", "every day"]),
        ("at present value", &["at present"]),
        ("at this time zone", &["at this time"]),
    ];
    for (text, want) in cases {
        assert_eq!(surfaces(&annotator, text), *want, "{text}");
    }
}
