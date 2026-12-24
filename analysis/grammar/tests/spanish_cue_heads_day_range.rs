//! Spanish cue-table heads before `a partir de <dia> hasta <dia>` stay on
//! their duration beside the whole range, as `mas de` and `menos de` do,
//! and before `despues de` / `antes de` the duration stays beside the day
//! range the tail reads on its own. Bare lengths still bind as one range.
//! Holds in both document and query grammars.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn check_both(text: &str, expected: &[(&str, &str)]) {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        assert_eq!(times.check(), Ok(()), "{text}");
        let rows = times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).timex)).collect::<Vec<_>>();
        assert_eq!(rows, expected, "{text}");
    }
}

const RANGE: &str = "(2026-07-13,2026-07-17,P4D)";

#[test]
fn cue_heads_before_an_a_partir_day_range_keep_the_duration_beside_it() {
    let range = "a partir del lunes hasta el viernes";
    for (text, duration) in [
        ("al menos 3 días a partir del lunes hasta el viernes", "al menos 3 días"),
        ("por lo menos 3 días a partir del lunes hasta el viernes", "por lo menos 3 días"),
        ("como mínimo 3 días a partir del lunes hasta el viernes", "como mínimo 3 días"),
        ("como máximo 3 días a partir del lunes hasta el viernes", "como máximo 3 días"),
        ("mínimo de 3 días a partir del lunes hasta el viernes", "mínimo de 3 días"),
        ("máximo de 3 días a partir del lunes hasta el viernes", "máximo de 3 días"),
        ("un mínimo de 3 días a partir del lunes hasta el viernes", "un mínimo de 3 días"),
        ("un máximo de 3 días a partir del lunes hasta el viernes", "un máximo de 3 días"),
        ("no menos 3 días a partir del lunes hasta el viernes", "3 días"),
        ("AL MENOS 3 DÍAS A PARTIR DEL LUNES HASTA EL VIERNES", "AL MENOS 3 DÍAS"),
    ] {
        let range = if text.starts_with("AL MENOS") { "A PARTIR DEL LUNES HASTA EL VIERNES" } else { range };
        check_both(text, &[(duration, "P3D"), (range, RANGE)]);
    }
}

#[test]
fn heads_before_a_despues_or_antes_tail_keep_the_duration_beside_the_day_range() {
    for (text, duration, range) in [
        ("más de 3 días después del lunes hasta el viernes", "más de 3 días", "después del lunes hasta el viernes"),
        ("menos de 3 días después del lunes hasta el viernes", "menos de 3 días", "después del lunes hasta el viernes"),
        ("al menos 3 días después del lunes hasta el viernes", "al menos 3 días", "después del lunes hasta el viernes"),
        (
            "por lo menos 3 días después del lunes hasta el viernes",
            "por lo menos 3 días",
            "después del lunes hasta el viernes",
        ),
        (
            "como máximo 3 días después del lunes hasta el viernes",
            "como máximo 3 días",
            "después del lunes hasta el viernes",
        ),
        ("menos de 3 días antes del lunes hasta el viernes", "menos de 3 días", "antes del lunes hasta el viernes"),
        ("más de 3 días antes del lunes hasta el viernes", "más de 3 días", "antes del lunes hasta el viernes"),
        ("al menos 3 días antes del lunes hasta el viernes", "al menos 3 días", "antes del lunes hasta el viernes"),
    ] {
        check_both(text, &[(duration, "P3D"), (range, RANGE)]);
    }
}

#[test]
fn bare_lengths_and_non_range_tails_still_bind_as_one_move() {
    for (text, mention, timex) in [
        (
            "3 días a partir del lunes hasta el viernes",
            "3 días a partir del lunes hasta el viernes",
            "(2026-07-16,2026-07-17,P1D)",
        ),
        (
            "3 días después del lunes hasta el viernes",
            "3 días después del lunes hasta el viernes",
            "(2026-07-16,2026-07-17,P1D)",
        ),
        (
            "3 días antes del lunes hasta el viernes",
            "3 días antes del lunes hasta el viernes",
            "(2026-07-17,2026-07-17,P0D)",
        ),
        ("al menos 3 días a partir de hoy a la venta", "al menos 3 días a partir de hoy", "2026-07-17"),
        ("por lo menos 3 días después de hoy", "por lo menos 3 días después de hoy", "2026-07-17"),
        ("después del lunes hasta el viernes", "después del lunes hasta el viernes", RANGE),
        ("antes del lunes hasta el viernes", "antes del lunes hasta el viernes", RANGE),
    ] {
        check_both(text, &[(mention, timex)]);
    }
}

#[test]
fn paragraph_break_keeps_the_despues_move_and_the_day_range_separate() {
    check_both(
        "más de 3 días después\n\ndel lunes hasta el viernes",
        &[("más de 3 días después", "2026-07-17"), ("del lunes hasta el viernes", RANGE)],
    );
}

/// The duration cannot take just the first word of a following `después de`
/// phrase as "later". The object owns the cue, even across one soft line break.
#[test]
fn clock_owns_despues_with_a_complement() {
    for gap in [" ", "\n"] {
        let cue = format!("después{gap}de 3 en punto");
        check_both(&format!("de hoy a 9 días {cue}"), &[("hoy", "2026-07-14"), ("9 días", "P9D"), (&cue, "T03")]);
    }
}

/// A standalone "later" can end a phrase; a date or a shifted clock can still
/// supply a real anchor. A different paragraph does not introduce an object.
#[test]
fn standalone_later_and_anchored_moves_still_bind() {
    check_both("9 días después", &[("9 días después", "2026-07-23")]);
    for gap in ["\n\n", "\u{2029}"] {
        check_both(
            &format!("9 días después{gap}de 3 en punto"),
            &[("9 días después", "2026-07-23"), ("3 en punto", "T03")],
        );
    }
    check_both("9 días después del 10 de julio", &[("9 días después del 10 de julio", "2027-07-19")]);
    check_both("3 horas después de las 3", &[("3 horas después de las 3", "T06:00:00")]);
}

#[test]
fn a_full_clock_range_after_later_keeps_both_endpoints() {
    let date = "de hoy a 9 días después";
    for (clock, timex) in [
        ("de 3 y media a 5 y media", "(T03:30,T05:30,PT2H)"),
        ("de 9 y media a 14", "(T09:30,T14,PT4H30M)"),
        ("de 3 pm a 5 pm", "(T15,T17,PT2H)"),
    ] {
        check_both(&format!("{date} {clock}"), &[(date, "(2026-07-14,2026-07-23,P9D)"), (clock, timex)]);
    }
}

#[test]
fn starting_from_keeps_the_after_relation_on_one_clock() {
    check_both(
        "a partir de hoy hasta 9 días después de 3 en punto",
        &[("a partir de hoy", "2026-07-14"), ("9 días", "P9D"), ("después de 3 en punto", "T03")],
    );
}

#[test]
fn clock_range_can_begin_after_del() {
    check_both(
        "de hoy a 9 días después del mediodía hasta las 17:30",
        &[
            ("de hoy a 9 días después", "(2026-07-14,2026-07-23,P9D)"),
            ("mediodía hasta las 17:30", "(T12,T17:30,PT5H30M)"),
        ],
    );
}

#[test]
fn a_zoned_range_keeps_both_bare_hours() {
    use turbo_grammar::time::zone::Region;

    let text = "de hoy a 9 días después de las 3 a las 5 UTC";
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        let times = annotator.with_time_zones(Region::Unspecified).find(
            text,
            ViewId::SOURCE,
            DateTime::parse("2026-07-14T00:00"),
        );
        let found = times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).timex)).collect::<Vec<_>>();
        assert_eq!(
            found,
            [("de hoy a 9 días después", "(2026-07-14,2026-07-23,P9D)"), ("de las 3 a las 5 UTC", "(T03Z,T05Z,PT2H)")]
        );
    }
}

#[test]
fn a_dated_pair_of_bare_hours_keeps_its_day_and_both_clocks() {
    check_both(
        "de hoy a 9 días después de las 3 a las 5 del lunes",
        &[
            ("hoy", "2026-07-14"),
            ("9 días", "P9D"),
            ("después de las 3 a las 5 del lunes", "(XXXX-WXX-1T03,XXXX-WXX-1T05,PT2H)"),
        ],
    );
}
