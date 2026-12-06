use turbo_analysis::ViewId;
use turbo_analysis_layers::TimeKind;
use turbo_grammar::TimeAnnotator;

fn assert_mention(annotator: &TimeAnnotator, text: &str, span: &str, kind: TimeKind, timex: &str) {
    let times = annotator.find(text, ViewId::SOURCE, None);
    let rows: Vec<_> =
        times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
    assert_eq!(rows, [(span, kind, timex)], "{text}");
}

#[test]
fn spanish_hour_words_distinguish_clock_context_from_duration() {
    let annotator = TimeAnnotator::spanish();
    for (text, span, kind, timex) in [
        ("a las 14 horas", "14 horas", TimeKind::Time, "T14"),
        ("a la 1 hora", "1 hora", TimeKind::Time, "T01"),
        ("a la 1 hora de la tarde", "1 hora de la tarde", TimeKind::Time, "T13"),
        ("dura 14 horas", "14 horas", TimeKind::Duration, "PT14H"),
        ("a las 25 horas", "25 horas", TimeKind::Duration, "PT25H"),
    ] {
        assert_mention(&annotator, text, span, kind, timex);
    }
}

#[test]
fn spanish_hour_words_keep_elapsed_time_as_duration() {
    assert_mention(
        &TimeAnnotator::spanish(),
        "El paciente empeoró a las 14 horas de haber ingresado.",
        "14 horas",
        TimeKind::Duration,
        "PT14H",
    );
}

#[test]
fn spanish_hour_words_accept_zero_padded_midnight() {
    assert_mention(&TimeAnnotator::spanish(), "La alarma sonó a las 00 horas.", "00 horas", TimeKind::Time, "T00");
}
