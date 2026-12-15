//! Only the query grammars end a range with an upper period that already
//! holds its start (`from today to this week`, #4210): the query reads
//! that period at its end. The document grammars and the resolver keep
//! their readings, and no reading ends before it starts.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::time::{Resolution, resolve};
use turbo_grammar::{ENGLISH_TIMES, Output, Parser, TimeAnnotator};

type Row = (String, Option<i64>, Option<i64>);

fn day(s: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds())
}

fn reference() -> DateTime {
    DateTime::parse("2026-07-14T00:00:00").unwrap()
}

/// Each row's surface and bounds, read on `reference`.
fn rows(annotator: &TimeAnnotator, text: &str, reference: Option<DateTime>) -> Vec<Row> {
    let rows = annotator.find(text, ViewId::SOURCE, reference);
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans
        .iter()
        .map(|(ix, span)| {
            let r = rows.get(ix);
            (text[span.range()].to_string(), r.start, r.end)
        })
        .collect()
}

#[test]
fn the_document_grammars_keep_their_reading() {
    let (en, es, nl) = (TimeAnnotator::english(), TimeAnnotator::spanish(), TimeAnnotator::dutch());
    for (annotator, text, start, end) in [
        (&en, "from wednesday to this week", "2026-07-08", "2026-07-13"),
        (&en, "from friday to this week", "2026-07-10", "2026-07-13"),
        (&en, "from july 20 to this month", "2025-07-20", "2026-07-01"),
        (&en, "from august to this year", "2025-08-01", "2026-01-01"),
        (&en, "from Q3 to this year", "2025-07-01", "2026-01-01"),
        (&en, "from july 20 to Q3", "2025-07-20", "2026-07-01"),
        (&es, "desde el miércoles hasta esta semana", "2026-07-08", "2026-07-13"),
        (&nl, "van woensdag tot deze week", "2026-07-08", "2026-07-13"),
    ] {
        assert_eq!(rows(annotator, text, Some(reference())), vec![(text.to_string(), day(start), day(end))], "{text}");
    }
    assert_eq!(rows(&en, "from today to this week", Some(reference())), vec![]);
}

#[test]
fn the_resolver_gives_no_range_that_ends_before_it_starts() {
    for text in ["from today to this week", "from wednesday to this week", "from july 20 to this month"] {
        let mut parser = Parser::new(&ENGLISH_TIMES);
        parser.parse(text);
        let mut mentions = Vec::new();
        parser.select(text, Output::Time, &mut mentions);
        for m in &mentions {
            let value = parser.times().get(&m.value).unwrap();
            for a in resolve(&value, reference()).iter().flat_map(|r| &r.alternatives) {
                if let Resolution::Range { start: Some(s), end: Some(e) } = a.value {
                    assert!(s.seconds() <= e.seconds(), "{text}: {a:?}");
                }
            }
        }
    }
}

/// With no reference date nothing holds the start, so neither grammar
/// gives a range, as before.
#[test]
fn with_no_reference_there_is_no_range() {
    for annotator in [TimeAnnotator::english(), TimeAnnotator::english_for_queries()] {
        assert_eq!(rows(&annotator, "from today to this week", None), vec![]);
    }
}
