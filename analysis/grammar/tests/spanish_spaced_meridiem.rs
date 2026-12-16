//! An articled clock takes a space-separated undotted meridiem (`las 3 p
//! m`, `las tres a m`) with the same span and reading as the glued (`pm`,
//! `am`) and dotted (`p. m.`, `a. m.`) forms. Without the composition the
//! clock stops at its hour and reads twelve hours early.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::TimeKind;
use turbo_grammar::TimeAnnotator;

fn assert_mention(text: &str, span: &str, kind: TimeKind, timex: &str) {
    let annotator = TimeAnnotator::spanish();
    let times = annotator.find(text, ViewId::SOURCE, None);
    assert_eq!(times.check(), Ok(()), "{text}");
    let rows: Vec<_> =
        times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
    assert_eq!(rows, [(span, kind, timex)], "{text}");
    let start = text.find(span).unwrap_or_else(|| panic!("span missing from {text}"));
    let mut ranges = times.spans.iter().map(|(_, s)| s.range());
    assert_eq!(ranges.next(), Some(start..start + span.len()), "{text}");
    assert_eq!(ranges.next(), None, "{text}");
}

/// Numeric and spelled articled clocks join the undotted spaced meridiem;
/// the mention is one clock whose span carries the meridiem words.
#[test]
fn spaced_meridiem_joins_articled_clocks() {
    for (text, span, timex) in [
        ("las 3 p m", "3 p m", "T15"),
        ("las 10 p m", "10 p m", "T22"),
        ("las 11 p m", "11 p m", "T23"),
        ("las 1 p m", "1 p m", "T13"),
        ("las 3 a m", "3 a m", "T03"),
        ("las 10 a m", "10 a m", "T10"),
        ("las tres p m", "tres p m", "T15"),
        ("las diez a m", "diez a m", "T10"),
        ("las 3 y media p m", "3 y media p m", "T15:30"),
        // Glued and dotted forms keep the reading they had.
        ("las 3 pm", "3 pm", "T15"),
        ("las 3 am", "3 am", "T03"),
        ("las 3 p. m.", "3 p. m.", "T15"),
        ("las 3 a. m.", "3 a. m.", "T03"),
    ] {
        assert_mention(text, span, TimeKind::Time, timex);
    }
}

/// Hour 12 keeps its boundary: noon stays noon, midnight stays midnight.
#[test]
fn spaced_meridiem_reads_hour_12() {
    for (text, span, timex) in [
        ("las 12 p m", "12 p m", "T12"),
        ("las 12 a m", "12 a m", "T00"),
        ("las 12 pm", "12 pm", "T12"),
        ("las 12 am", "12 am", "T00"),
        ("las 12 p. m.", "12 p. m.", "T12"),
        ("las 12 a. m.", "12 a. m.", "T00"),
    ] {
        assert_mention(text, span, TimeKind::Time, timex);
    }
}

/// Free text around the clock changes nothing: one mention, exact span,
/// and the approximate cue composes over the whole clock.
#[test]
fn spaced_meridiem_in_free_text_and_after_approximate_cues() {
    let annotator = TimeAnnotator::spanish();
    for text in ["La reunión es a las 3 p m en la sala 2.", "Nos vemos a las 3 P M mañana."] {
        let times = annotator.find(text, ViewId::SOURCE, None);
        let rows: Vec<_> =
            times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
        assert_eq!(rows.len(), 1, "{text}: {rows:?}");
    }
    assert_mention("cerca de las 3 p m", "cerca de las 3 p m", TimeKind::Time, "T15");
    assert_mention("cerca de las 10 p m", "cerca de las 10 p m", TimeKind::Time, "T22");
}
