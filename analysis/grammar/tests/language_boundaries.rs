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
    assert_eq!(TimeAnnotator::VERSION, "28");
}

#[test]
fn symbolic_time_comparisons_preserve_strictness() {
    use turbo_analysis_layers::Relation::{After, Before, Since, Until};

    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let start = DateTime::parse("2016-01-01T00:00").unwrap().local_seconds();
    let end = DateTime::parse("2017-01-01T00:00").unwrap().local_seconds();
    for annotator in [TimeAnnotator::english(), TimeAnnotator::spanish()] {
        for (text, relation, lower, upper) in [
            ("< 2016", Before, None, Some(start)),
            ("> 2016", After, Some(end), None),
            ("<=2016", Until, None, Some(end)),
            (">=2016", Since, Some(start), None),
        ] {
            let times = annotator.find(text, ViewId::SOURCE, Some(reference));
            let (ix, span) = times.spans.iter().next().unwrap();
            let mention = times.get(ix);
            assert_eq!(
                (span.start, span.end as usize, mention.modifier.relation, mention.start, mention.end),
                (0, text.len(), relation, lower, upper),
                "{text}"
            );
        }
    }
}

#[test]
fn spanish_symbolic_comparisons_accept_articles() {
    use turbo_analysis_layers::Relation::{Before, Until};

    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let monday = DateTime::parse("2026-07-20T00:00").unwrap().local_seconds();
    let annotator = TimeAnnotator::spanish();
    for (text, relation, end) in
        [("< el lunes", Before, monday), ("< las 3 de la tarde", Before, 54_000), ("<= el lunes", Until, monday)]
    {
        let times = annotator.find(text, ViewId::SOURCE, Some(reference));
        let mut spans = times.spans.iter();
        let (ix, span) = spans.next().unwrap();
        assert!(spans.next().is_none(), "{text}");
        let mention = times.get(ix);
        assert_eq!(
            (span.start, span.end as usize, mention.modifier.relation, mention.start, mention.end),
            (0, text.len(), relation, None, Some(end)),
            "{text}"
        );
    }
}

/// A `<` or `>` glued after another operator sign (`->`, `=>`, `<>`,
/// `!>`, `>>`, `=<`, `!>=`, `<<=`) compares nothing: the year stays a
/// plain year.
#[test]
fn a_sign_inside_another_operator_is_no_comparison() {
    use turbo_analysis_layers::Relation::None as Plain;

    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    for annotator in [TimeAnnotator::english(), TimeAnnotator::spanish()] {
        for text in ["2015 -> 2016", "=> 2016", "<> 2016", "!> 2016", ">> 2016", "=< 2016", "!>= 2016", "<<= 2016"] {
            let times = annotator.find(text, ViewId::SOURCE, Some(reference));
            let relations: Vec<_> = times.spans.iter().map(|(ix, _)| times.get(ix).modifier.relation).collect();
            assert!(!relations.is_empty() && relations.iter().all(|&r| r == Plain), "{text}: {relations:?}");
        }
        // A sign after a word, or after a space, is still a comparison.
        for text in ["x> 2016", "up! > 2016"] {
            let times = annotator.find(text, ViewId::SOURCE, Some(reference));
            let relations: Vec<_> = times.spans.iter().map(|(ix, _)| times.get(ix).modifier.relation).collect();
            assert_eq!(relations, [turbo_analysis_layers::Relation::After], "{text}");
        }
    }

    let spanish = TimeAnnotator::spanish();
    for text in [
        "-> el lunes",
        "=> el lunes",
        "<> el lunes",
        "!> el lunes",
        ">> el lunes",
        "=< el lunes",
        "!>= el lunes",
        "<<= el lunes",
    ] {
        let times = spanish.find(text, ViewId::SOURCE, Some(reference));
        let relations: Vec<_> = times.spans.iter().map(|(ix, _)| times.get(ix).modifier.relation).collect();
        assert!(!relations.is_empty() && relations.iter().all(|&r| r == Plain), "{text}: {relations:?}");
    }
    for text in ["x> el lunes", "up! > el lunes"] {
        let times = spanish.find(text, ViewId::SOURCE, Some(reference));
        let relations: Vec<_> = times.spans.iter().map(|(ix, _)| times.get(ix).modifier.relation).collect();
        assert_eq!(relations, [turbo_analysis_layers::Relation::After], "{text}");
    }
}

/// `> =` and `< =` are `>=` and `<=` with a space inside, in the grammar's
/// sign rules and in `comparison_prefix`, which bounds timestamps and
/// starts a query's time window. A spaced `>` that starts a later line is a
/// quote marker, and a glued `>=` there still compares. A sign binds its
/// operand only across spaces and tabs: an address between them, which the
/// lexer skips, leaves the time unsigned. Where a `<` or `>` before an `=`
/// compares nothing, the `=` stays out of the year, as a query reads it.
#[test]
fn spaced_signs_addresses_and_the_equals_of_a_refused_sign() {
    use turbo_analysis_layers::Relation::{self, After, None as Plain, Since, Until};
    use turbo_grammar::time::comparison_prefix;

    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let mentions = |annotator: &TimeAnnotator, text: &str| -> Vec<(String, Relation)> {
        let times = annotator.find(text, ViewId::SOURCE, Some(reference));
        times.spans.iter().map(|(ix, span)| (text[span.range()].to_owned(), times.get(ix).modifier.relation)).collect()
    };
    for annotator in [TimeAnnotator::english(), TimeAnnotator::spanish()] {
        for (text, want) in [
            ("> = 2019", &[("> = 2019", Since)][..]),
            ("< =2019", &[("< =2019", Until)]),
            ("x >\t= 2019", &[(">\t= 2019", Since)]),
            ("> = 2026-07-14T15:00", &[("> = 2026-07-14T15:00", Since)]),
            ("mail\n> = 2019", &[("2019", Plain)]),
            ("mail\n>=2016", &[(">=2016", Since)]),
            ("mail\n>=2026-07-14T15:00", &[(">=2026-07-14T15:00", Since)]),
            ("!>= 2016", &[("2016", Plain)]),
            ("<<= 2016", &[("2016", Plain)]),
            ("status > http://x.example/y 2016", &[("2016", Plain)]),
            ("status >= http://x.example/y 2016", &[("2016", Plain)]),
            ("status < http://x.example/y 2016", &[("2016", Plain)]),
            ("status > 2016", &[("> 2016", After)]),
        ] {
            let want: Vec<_> = want.iter().map(|&(s, r)| (s.to_owned(), r)).collect();
            assert_eq!(mentions(&annotator, text), want, "{text:?}");
        }
    }
    assert_eq!(
        mentions(&TimeAnnotator::spanish(), "fecha > http://x.example/y el lunes"),
        [("lunes".to_owned(), Plain)]
    );
    for (prefix, want) in [
        ("> = ", Some((0, Since))),
        ("x < \t= ", Some((2, Until))),
        ("mail\n>= ", Some((5, Since))),
        ("mail\n> = ", None),
        (">\n= ", None),
        ("> =\n", None),
        ("!> = ", None),
        ("x = ", None),
    ] {
        assert_eq!(comparison_prefix(prefix), want, "{prefix:?}");
    }
}
