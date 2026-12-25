//! A range from a year to a decade that holds it (`from 1995 to the 90s`)
//! ends with that decade in the resolver, in document annotation and with
//! the inclusive end, and no reading ends before it starts. Only a decade
//! end holds the start: other whole end periods keep their next reading.
//! Reference: 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{Date, DateTime};
use turbo_grammar::time::{Instant, Resolution, resolve};
use turbo_grammar::{ENGLISH_TIMES, Output, Parser, TimeAnnotator};

/// An annotator, a text and the start and end years of its one range.
type Case = (fn() -> TimeAnnotator, &'static str, i32, i32);

fn reference() -> DateTime {
    DateTime::midnight(Date::new(2026, 7, 14).unwrap())
}

fn year(y: i32) -> Option<i64> {
    Some(DateTime::midnight(Date::new(y, 1, 1).unwrap()).local_seconds())
}

/// The start and end seconds of each mention `annotator` finds in `text`.
fn bounds(annotator: &TimeAnnotator, text: &str) -> Vec<(Option<i64>, Option<i64>)> {
    let times = annotator.find(text, ViewId::SOURCE, Some(reference()));
    times.spans.iter().map(|(i, _)| times.get(i)).map(|m| (m.start, m.end)).collect()
}

#[test]
fn the_resolver_ends_a_range_with_the_decade_that_holds_its_start() {
    let text = "from 1995 to 90s";
    let mut parser = Parser::new(&ENGLISH_TIMES);
    parser.parse(text);
    let mut found = Vec::new();
    parser.select(text, Output::Time, &mut found);
    assert_eq!(found.len(), 1, "{text}: {found:?}");
    let value = parser.times().get(&found[0].value).unwrap();
    let r = resolve(&value, reference()).unwrap();
    for a in &r.alternatives {
        let Resolution::Range { start: Some(Instant::Date(s)), end: Some(Instant::Date(e)) } = a.value else {
            panic!("{text}: {a:?}");
        };
        assert!(s <= e, "{text}: a reading ends before it starts: {a:?}");
    }
    let preferred = r.alternatives[r.preferred];
    assert_eq!(preferred.timex.to_string(), "(1995-01-01,2000-01-01,P1826D)");
    assert_eq!(
        preferred.value,
        Resolution::Range {
            start: Some(Instant::Date(Date::new(1995, 1, 1).unwrap())),
            end: Some(Instant::Date(Date::new(2000, 1, 1).unwrap())),
        }
    );
}

#[test]
fn a_holding_decade_ends_the_range_in_documents_and_with_the_inclusive_end() {
    let cases: [Case; 5] = [
        (TimeAnnotator::english, "from 1995 to 90s", 1995, 2000),
        (TimeAnnotator::english, "from 1985 to the 80s", 1985, 1990),
        (TimeAnnotator::english, "from 1995 to the 1990s", 1995, 2000),
        (TimeAnnotator::spanish, "desde 1995 hasta los años 90", 1995, 2000),
        (TimeAnnotator::dutch, "van 1995 tot de jaren 90", 1995, 2000),
    ];
    let mut misses = Vec::new();
    for (annotator, text, start, end) in cases {
        let want = vec![(year(start), year(end))];
        for (mode, annotator) in [("document", annotator()), ("inclusive", annotator().with_inclusive_end_day())] {
            let got = bounds(&annotator, text);
            if got != want {
                misses.push(format!("{mode} {text:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A decade that does not hold the start still names its start in a
/// document and is taken whole with the inclusive end.
#[test]
fn a_later_decade_still_ends_at_its_start_in_documents() {
    let text = "from 1985 to the 90s";
    assert_eq!(bounds(&TimeAnnotator::english(), text), [(year(1985), year(1990))]);
    assert_eq!(bounds(&TimeAnnotator::english().with_inclusive_end_day(), text), [(year(1985), year(2000))]);
}

/// A week or a quarter that holds the start is no decade: in a document
/// the range keeps its next reading instead of vanishing. With the
/// inclusive end such a period ends the range as any period that holds
/// the start does there (#4210), and that rule is not this one.
#[test]
fn a_holding_week_or_quarter_keeps_the_range() {
    let day = |y, m, d| Some(DateTime::midnight(Date::new(y, m, d).unwrap()).local_seconds());
    let (document, inclusive) = (TimeAnnotator::english(), TimeAnnotator::english().with_inclusive_end_day());
    let got = bounds(&document, "from July 8 to the week of July 6");
    assert_eq!(got.len(), 1, "{got:?}");
    assert_eq!(got[0].0, day(2026, 7, 8), "{got:?}");
    assert!(got[0].1 > day(2027, 1, 1), "{got:?}");
    assert_eq!(bounds(&inclusive, "from July 8 to the week of July 6"), [(day(2027, 7, 8), day(2027, 7, 12))]);
    assert_eq!(bounds(&document, "from February 1 to Q1"), [(day(2026, 2, 1), day(2027, 1, 1))]);
    assert_eq!(bounds(&inclusive, "from February 1 to Q1"), [(day(2027, 2, 1), day(2027, 4, 1))]);
}

/// The decade named from now and a decade still to come end the range
/// too, in documents, in queries and with the inclusive end.
#[test]
fn this_decade_and_a_future_decade_end_the_range_that_starts_in_them() {
    let (en, es, nl) = (TimeAnnotator::english, TimeAnnotator::spanish, TimeAnnotator::dutch);
    let (en_query, es_query, nl_query) =
        (TimeAnnotator::english_for_queries, TimeAnnotator::spanish_for_queries, TimeAnnotator::dutch_for_queries);
    let cases: [Case; 12] = [
        (en, "from 2024 to this decade", 2024, 2030),
        (en_query, "from 2024 to this decade", 2024, 2030),
        (en, "from 2085 to the 80s", 2085, 2090),
        (en_query, "from 2085 to the 80s", 2085, 2090),
        (es, "desde 2024 hasta esta década", 2024, 2030),
        (es_query, "desde 2024 hasta esta década", 2024, 2030),
        (es, "desde 2085 hasta los años 80", 2085, 2090),
        (es_query, "desde 2085 hasta los años 80", 2085, 2090),
        (nl, "van 2024 tot dit decennium", 2024, 2030),
        (nl_query, "van 2024 tot dit decennium", 2024, 2030),
        (nl, "van 2085 tot de jaren 80", 2085, 2090),
        (nl_query, "van 2085 tot de jaren 80", 2085, 2090),
    ];
    for (annotator, text, start, end) in cases {
        let want = [(year(start), year(end))];
        assert_eq!(bounds(&annotator(), text), want, "{text:?}");
        assert_eq!(bounds(&annotator().with_inclusive_end_day(), text), want, "inclusive {text:?}");
    }
}

/// With no reference date the century of `90s` is open, so the range is
/// one mention over the whole phrase with no bounds. It is never a range
/// that ends before it starts.
#[test]
fn a_holding_decade_with_no_reference_date_is_one_unresolved_mention() {
    for (mode, annotator) in [("document", TimeAnnotator::english()), ("query", TimeAnnotator::english_for_queries())] {
        let text = "from 1995 to 90s";
        let times = annotator.find(text, ViewId::SOURCE, None);
        let got: Vec<_> = times
            .spans
            .iter()
            .map(|(i, span)| (&text[span.range()], times.get(i)))
            .map(|(surface, m)| (surface, m.start, m.end, m.relative, m.timex))
            .collect();
        assert_eq!(got, [(text, None, None, true, "")], "{mode}");
    }
}
