use turbo_analysis::ViewId;
use turbo_analysis_layers::TimeKind;
use turbo_grammar::TimeAnnotator;

#[test]
fn spanish_hour_words_distinguish_clock_context_from_duration() {
    let annotator = TimeAnnotator::spanish();
    for (text, span, kind, timex) in [
        ("a las 14 horas", "14 horas", TimeKind::Time, "T14"),
        ("a la 1 hora", "1 hora", TimeKind::Time, "T01"),
        ("dura 14 horas", "14 horas", TimeKind::Duration, "PT14H"),
        ("a las 25 horas", "25 horas", TimeKind::Duration, "PT25H"),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, None);
        let rows: Vec<_> = times
            .spans
            .iter()
            .map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex.to_string()))
            .collect();
        assert_eq!(rows, [(span, kind, timex.to_owned())], "{text}");
    }
}
