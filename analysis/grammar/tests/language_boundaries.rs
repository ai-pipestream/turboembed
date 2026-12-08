//! Public language rules keep calendar and numeric limits after the module split.
use turbo_analysis::{Annotator, ViewId};
use turbo_analysis_layers::{Date, DateTime};
use turbo_grammar::time::{Resolution, resolve};
use turbo_grammar::{
    ENGLISH, ENGLISH_TIMES, ENGLISH_UNITS, Grammar, GrammarAnnotator, Output, Parser, SPANISH, SPANISH_TIMES,
    TimeAnnotator, Value,
};

fn full(text: &str, grammar: &'static dyn Grammar, output: Output) -> Option<Value> {
    let mut parser = Parser::new(grammar);
    parser.parse(text);
    let mut mentions = Vec::new();
    parser.select(text, output, &mut mentions);
    mentions.into_iter().find(|m| m.start == 0 && m.end as usize == text.len()).map(|m| m.value)
}

#[test]
fn fractions_and_ordinals_do_not_overflow_or_divide_by_zero() {
    for grammar in [&ENGLISH as &dyn Grammar, &SPANISH] {
        assert!(full("1/0", grammar, Output::Number).is_none());
        assert!(full("999999999999999999999999999999999999th", grammar, Output::Ordinal).is_none());
        assert!(full("1e2147483648", grammar, Output::Number).is_none());
        assert!(full("1e-2147483648", grammar, Output::Number).is_none());
    }
}

#[test]
fn rates_do_not_accept_a_zero_time_denominator() {
    assert!(full("5 meters per 0 seconds", &ENGLISH_UNITS, Output::Quantity).is_none());
    assert!(full("5 meters per second", &ENGLISH_UNITS, Output::Quantity).is_some());
    assert!(full("minus five years old", &ENGLISH_UNITS, Output::Quantity).is_none());
    assert!(full("five years old", &ENGLISH_UNITS, Output::Quantity).is_some());
}

#[test]
fn explicit_calendar_dates_never_resolve_to_another_day() {
    let reference = DateTime::midnight(Date::from_epoch_day(0).unwrap());
    for grammar in [&ENGLISH_TIMES as &dyn Grammar, &SPANISH_TIMES] {
        for text in ["2023-02-29", "2024-02-29", "2024-13-01", "2024-01-32", "2024-00-01", "2024-01-00"] {
            let mut parser = Parser::new(grammar);
            parser.parse(text);
            let mut mentions = Vec::new();
            parser.select(text, Output::Time, &mut mentions);
            let resolved: Vec<_> = mentions
                .iter()
                .filter(|m| m.start == 0 && m.end as usize == text.len())
                .filter_map(|m| parser.times().get(&m.value))
                .filter_map(|v| resolve(&v, reference))
                .flat_map(|r| r.alternatives)
                .filter_map(|a| match a.value {
                    Resolution::Point(p) => Some(p.to_string()),
                    _ => None,
                })
                .collect();
            if text == "2024-02-29" {
                assert_eq!(resolved, ["2024-02-29"], "{}: {text}", grammar.name());
            } else {
                assert!(resolved.is_empty(), "{}: {text}: {resolved:?}", grammar.name());
            }
        }
    }
}

#[test]
fn date_ranges_and_annotator_versions() {
    let reference = DateTime::midnight(Date::from_epoch_day(0).unwrap());
    let annotator = TimeAnnotator::english();
    for text in ["from 2024 to 2020", "from December 2024 to January 2020"] {
        let times = annotator.find(text, ViewId::SOURCE, Some(reference));
        for (&start, &end) in times.start.iter().zip(&times.end) {
            if let (Some(start), Some(end)) = (start, end) {
                assert!(start <= end, "{text}");
            }
        }
    }
    assert_eq!(GrammarAnnotator::VERSION, "3");
    // `TimeAnnotator::VERSION` is a source fingerprint, checked in time_version.rs.
}

#[test]
fn hyphenated_time_bounds_cover_the_entire_relation() {
    use turbo_analysis_layers::Relation;

    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let annotator = TimeAnnotator::english();
    for (text, relation, start, end) in [
        ("no later than 3pm", Relation::Before, None, Some(54_000)),
        ("no-later-than 3pm", Relation::Before, None, Some(54_000)),
        ("no later-than 3pm", Relation::Before, None, Some(54_000)),
        ("no-later than 3pm", Relation::Before, None, Some(54_000)),
        ("NO-LATER-THAN 3PM", Relation::Before, None, Some(54_000)),
        ("later-than 3pm", Relation::After, Some(54_000), None),
        ("later than mid-July", Relation::After, Some(1_784_592_000), None),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, Some(reference));
        let mut spans = times.spans.iter();
        let (ix, span) = spans.next().expect(text);
        assert!(spans.next().is_none(), "{text}");
        let mention = times.get(ix);
        assert_eq!(
            (&text[span.range()], mention.modifier.relation, mention.start, mention.end),
            (text, relation, start, end),
            "{text}"
        );
    }
}

/// A hyphen joins the cue only when it is glued on both sides. With a
/// space beside it the cue is not read: the clock is plain, or keeps the
/// reading of the spaced words that are left.
#[test]
fn a_spaced_hyphen_does_not_join_a_time_cue() {
    use turbo_analysis_layers::Relation::{After, None as Plain};

    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let annotator = TimeAnnotator::english();
    let mut misses = Vec::new();
    for (text, surface, relation) in [
        ("no later- than 3pm", "3pm", Plain),
        ("no later -than 3pm", "3pm", Plain),
        ("later- than 3pm", "3pm", Plain),
        ("later -than 3pm", "3pm", Plain),
        ("no-later- than 3pm", "3pm", Plain),
        ("no-later -than 3pm", "3pm", Plain),
        ("no-later-than-3pm", "3pm", Plain),
        ("no\u{2013}later\u{2013}than 3pm", "3pm", Plain),
        ("no- later than 3pm", "later than 3pm", After),
        ("no -later than 3pm", "later than 3pm", After),
        ("no - later than 3pm", "later than 3pm", After),
        ("no- later-than 3pm", "later-than 3pm", After),
        ("no, later-than 3pm", "later-than 3pm", After),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, Some(reference));
        let got: Vec<_> =
            times.spans.iter().map(|(ix, span)| (&text[span.range()], times.get(ix).modifier.relation)).collect();
        if got != [(surface, relation)] {
            misses.push(format!("{text:?}: {got:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
    for text in ["no-later-than you think", "later-than expected"] {
        assert!(annotator.find(text, ViewId::SOURCE, Some(reference)).spans.is_empty(), "{text}");
    }
}
