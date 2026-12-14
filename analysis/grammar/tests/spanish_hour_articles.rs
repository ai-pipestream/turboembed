//! Spanish bare hours in ranges, dates and recurrences.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn check(text: &str, expected: &[(&str, &str)]) {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        assert_eq!(times.check(), Ok(()), "{text}");
        let rows = times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).timex)).collect::<Vec<_>>();
        assert_eq!(rows, expected, "{text}");
    }
}

#[test]
fn masculine_articles_do_not_turn_numbers_into_hours() {
    check("del 15 al 20", &[]);
    check("desde las 9 al 15", &[("desde las 9", "T09")]);
    for text in ["hoy del 15 al 20", "hoy alrededor de el 15", "hoy a el 15", "hoy a los dos personas"] {
        check(text, &[("hoy", "2026-07-14")]);
    }
    check("hoy a los 15 días", &[("hoy", "2026-07-14"), ("15 días", "P15D")]);
    check("esta tarde a el 5", &[("esta tarde", "2026-07-14TEV")]);
    check("cada día a el 15", &[("cada día", "P1D")]);
}

#[test]
fn hour_articles_explicit_clocks_and_dated_ranges_keep_their_readings() {
    for (text, timex) in [
        ("hoy alrededor de las 15", "2026-07-14T15"),
        ("hoy a las 15", "2026-07-14T15"),
        ("hoy a la 1", "2026-07-14T01"),
        ("esta tarde a las 5", "2026-07-14T17"),
        ("cada día a las 15", "T15"),
        ("desde las 9 al mediodía", "(T09,T12,PT3H)"),
    ] {
        check(text, &[(text, timex)]);
    }
    check("del 15 al 20 de julio", &[("del 15 al 20 de julio", "(XXXX-07-15,XXXX-07-20,P5D)")]);
}
