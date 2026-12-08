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
        "-> las 3",
        "=> la una",
        "!> las 3",
        "!>= las 3",
        "<<= las 3",
        "=< las 3",
        // The arrow is no sign, so the hour need not end the clause.
        "-> las 3 en stock",
    ] {
        let times = spanish.find(text, ViewId::SOURCE, Some(reference));
        let relations: Vec<_> = times.spans.iter().map(|(ix, _)| times.get(ix).modifier.relation).collect();
        assert!(!relations.is_empty() && relations.iter().all(|&r| r == Plain), "{text}: {relations:?}");
    }
    for text in ["x> el lunes", "up! > el lunes", "x> las 3", "up! > las 3"] {
        let times = spanish.find(text, ViewId::SOURCE, Some(reference));
        let relations: Vec<_> = times.spans.iter().map(|(ix, _)| times.get(ix).modifier.relation).collect();
        assert_eq!(relations, [turbo_analysis_layers::Relation::After], "{text}");
    }
}

/// After a sign, `la` or `las` and a bare hour are a clock only where the
/// clause ends; before a noun the number is a count and nothing is a time.
#[test]
fn spanish_signs_read_a_bare_hour_only_at_the_end_of_a_clause() {
    use turbo_analysis_layers::Relation::{After, Before, Since, Until};

    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let annotator = TimeAnnotator::spanish();
    for (text, len, relation, lower, upper) in [
        ("> las 3", 7, After, Some(10_800), None),
        (">= las 3.", 8, Since, Some(10_800), None),
        ("< la 1; ok", 6, Before, None, Some(3_600)),
        ("<= la una", 9, Until, None, Some(3_600)),
        ("> las 3 y < las 5", 7, After, Some(10_800), None),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, Some(reference));
        let (ix, span) = times.spans.iter().next().unwrap();
        let mention = times.get(ix);
        assert_eq!(
            (span.start, span.end, mention.modifier.relation, mention.start, mention.end),
            (0, len, relation, lower, upper),
            "{text}"
        );
    }
    for text in ["> las 3 en stock", "> las 3 personas", "< las tres millas", "> las 3,5 millas", "> los 3", "> el 3%"]
    {
        let times = annotator.find(text, ViewId::SOURCE, Some(reference));
        let spans: Vec<_> = times.spans.iter().map(|(_, span)| (span.start, span.end)).collect();
        assert!(spans.is_empty(), "{text}: {spans:?}");
    }
}

/// The `>` that closes a markup tag is no sign: a bare hour between tags
/// or after a line-break tag stays the plain clock it is with no tag, and
/// a spaced sign after a tag still bounds it.
#[test]
fn a_bare_spanish_hour_inside_markup_stays_a_plain_clock() {
    use turbo_analysis_layers::Relation::{After, None as Plain, Since};

    let reference = Some(DateTime::parse("2026-07-14T00:00").unwrap());
    let annotator = TimeAnnotator::spanish();
    let mut misses = Vec::new();
    for (text, surface, relation) in [
        ("<td>las 3</td>", "3", Plain),
        ("<b>las 3</b>", "3", Plain),
        ("<hora>las 3</hora>", "3", Plain),
        ("<span>las tres</span>", "tres", Plain),
        ("<td>la 1</td><td>ok</td>", "1", Plain),
        ("<td>las 3.</td>", "3", Plain),
        ("<br>las 3", "3", Plain),
        ("<br/>las 3", "3", Plain),
        ("<td class=\"hora\">las 3</td>", "3", Plain),
        ("</p>las 3", "3", Plain),
        ("<td>=las 3</td>", "3", Plain),
        ("<td>>= las 3.</td>", "3", Plain),
        ("<b>x</b> > las 3", "> las 3", After),
        ("<td> >= las 3.</td>", ">= las 3", Since),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, reference);
        let got: Vec<_> =
            times.spans.iter().map(|(ix, span)| (&text[span.range()], times.get(ix).modifier.relation)).collect();
        if got != [(surface, relation)] {
            misses.push(format!("{text:?}: {got:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// The same holds for every signed reading, in English and Spanish: a
/// date, a clock or a year right after a tag is plain, and a sign set off
/// from the tag still compares.
#[test]
fn a_tag_closing_bracket_is_no_comparison_sign() {
    use turbo_analysis_layers::Relation::{After, Before, None as Plain, Since};

    let reference = Some(DateTime::parse("2026-07-14T00:00").unwrap());
    let (english, spanish) = (TimeAnnotator::english(), TimeAnnotator::spanish());
    let mut misses = Vec::new();
    for (annotator, text, surface, relation) in [
        (&english, "<b>2016</b>", "2016", Plain),
        (&english, "<td>2016</td>", "2016", Plain),
        (&english, "<td>tomorrow</td>", "tomorrow", Plain),
        (&english, "<td>3pm</td>", "3pm", Plain),
        (&english, "<td> > 2016", "> 2016", After),
        (&english, "<td>monday</td>", "monday", Plain),
        (&english, "<b>3pm</b>", "3pm", Plain),
        (&english, "<td class=\"when\">2016</td>", "2016", Plain),
        (&english, "<br/>2016", "2016", Plain),
        (&english, "<b>x</b> > 2016", "> 2016", After),
        (&english, "<b> >= 2016", ">= 2016", Since),
        (&english, "a < b > 2016", "> 2016", After),
        (&english, "<2016", "<2016", Before),
        (&spanish, "<b>2016</b>", "2016", Plain),
        (&spanish, "<td>2016</td>", "2016", Plain),
        (&spanish, "<b>mañana</b>", "mañana", Plain),
        (&spanish, "<td> > 2016", "> 2016", After),
        (&spanish, "<i>el lunes</i>", "lunes", Plain),
        (&spanish, "<p>las 3 de la tarde</p>", "3 de la tarde", Plain),
        (&spanish, "<td>=el lunes</td>", "lunes", Plain),
        (&spanish, "<i>x</i> > el lunes", "> el lunes", After),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, reference);
        let got: Vec<_> =
            times.spans.iter().map(|(ix, span)| (&text[span.range()], times.get(ix).modifier.relation)).collect();
        if got != [(surface, relation)] {
            misses.push(format!("{text:?}: {got:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
