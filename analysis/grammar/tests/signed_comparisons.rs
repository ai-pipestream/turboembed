//! Comparison signs in the document grammar that compare nothing: a sign
//! that is part of another operator before a Spanish clock (`-> las 3`),
//! and the `>` that closes a markup tag. The year and day rows are in
//! `language_boundaries.rs`, the bare Spanish hour after a sign in
//! `spanish_symbolic_hours.rs`.

use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

/// A `<` or `>` glued after another operator sign (`->`, `=>`, `!>`,
/// `=<`, `!>=`, `<<=`) compares nothing before a Spanish clock either:
/// the hour stays a plain clock. The same rows with a year or a day are
/// in `language_boundaries.rs`.
#[test]
fn a_sign_inside_another_operator_bounds_no_spanish_clock() {
    use turbo_analysis_layers::Relation::None as Plain;

    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let spanish = TimeAnnotator::spanish();
    for text in [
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
    // A sign after a word, or after a space, is still a comparison.
    for text in ["x> las 3", "up! > las 3"] {
        let times = spanish.find(text, ViewId::SOURCE, Some(reference));
        let relations: Vec<_> = times.spans.iter().map(|(ix, _)| times.get(ix).modifier.relation).collect();
        assert_eq!(relations, [turbo_analysis_layers::Relation::After], "{text}");
    }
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

#[test]
fn unicode_le_and_ge_signs_bound_english_and_spanish_times() {
    use turbo_analysis_layers::Relation::{None as Plain, Since, Until};

    let reference = Some(DateTime::parse("2026-07-14T00:00").unwrap());
    let (english, spanish) = (TimeAnnotator::english(), TimeAnnotator::spanish());
    let mut misses = Vec::new();
    for (annotator, text, want) in [
        (&english, "≤ 2016", &[("≤ 2016", Until)][..]),
        (&english, "≤2016", &[("≤2016", Until)]),
        (&english, "≥ 2016", &[("≥ 2016", Since)]),
        (&english, "≥2016", &[("≥2016", Since)]),
        (&english, "⩽ tomorrow", &[("⩽ tomorrow", Until)]),
        (&english, "⩾ 3pm", &[("⩾ 3pm", Since)]),
        (&english, "≤ 2026-07-14T15:00", &[("≤ 2026-07-14T15:00", Until)]),
        (&english, "≥2026-07-14T15:00", &[("≥2026-07-14T15:00", Since)]),
        (&english, "<b> ≥ 2016", &[("≥ 2016", Since)]),
        (&english, "<td> ≤ 2016", &[("≤ 2016", Until)]),
        (&english, "≤2016>", &[("≤2016", Until)]),
        (&english, "≥2016>", &[("≥2016", Since)]),
        (&spanish, "≤ 2016", &[("≤ 2016", Until)]),
        (&spanish, "≥ mañana", &[("≥ mañana", Since)]),
        (&spanish, "≤ el lunes", &[("≤ el lunes", Until)]),
        (&spanish, "≥ el lunes", &[("≥ el lunes", Since)]),
        (&spanish, "≤ las 3", &[("≤ las 3", Until)]),
        (&spanish, "⩾ las 9:30", &[("⩾ las 9:30", Since)]),
        (&spanish, "lunes ≥ las 3 y ≤ las 5", &[("lunes ≥ las 3", Since), ("≤ las 5", Until)]),
        // Glued operators, line breaks, and markup adjacency stay plain.
        (&english, "!≤ 2016", &[("2016", Plain)]),
        (&english, "≤≤ 2016", &[("2016", Plain)]),
        (&english, "-≥ 2016", &[("2016", Plain)]),
        (&english, "<td>≤ 2016", &[("2016", Plain)]),
        (&english, "≤\n2016", &[("2016", Plain)]),
        (&spanish, "!≥ las 3", &[("3", Plain)]),
        (&spanish, "≤≤ el lunes", &[("lunes", Plain)]),
        (&spanish, "≤\nlas 3", &[("3", Plain)]),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, reference);
        let got: Vec<_> =
            times.spans.iter().map(|(ix, span)| (&text[span.range()], times.get(ix).modifier.relation)).collect();
        if got != want {
            misses.push(format!("{text:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));

    assert_eq!(turbo_grammar::time::comparison_prefix("x ≤ "), Some((2, Until)));
    assert_eq!(turbo_grammar::time::comparison_prefix("x ≥ "), Some((2, Since)));
    assert_eq!(turbo_grammar::time::comparison_prefix("x ⩽ "), Some((2, Until)));
    assert_eq!(turbo_grammar::time::comparison_prefix("x ⩾ "), Some((2, Since)));
    assert_eq!(turbo_grammar::time::comparison_prefix("!≤ "), None);
    assert_eq!(turbo_grammar::time::comparison_prefix("≤≤ "), None);
    assert_eq!(turbo_grammar::time::comparison_prefix("≥< "), None);
}

#[test]
fn orphan_leading_combining_mark_breaks_spanish_sign_binding() {
    use turbo_analysis_layers::Relation::{After, Before, None as Plain, Since};

    let reference = Some(DateTime::parse("2026-07-14T00:00").unwrap());
    let spanish = TimeAnnotator::spanish();
    let monday = DateTime::parse("2026-07-20T00:00").unwrap().local_seconds();
    let tomorrow = DateTime::parse("2026-07-15T00:00").unwrap().local_seconds();

    type Expected<'a> = (&'a str, &'a str, Option<i64>, Option<i64>, turbo_analysis_layers::Relation);
    type Reading = (String, String, Option<i64>, Option<i64>, turbo_analysis_layers::Relation);

    let read = |text: &str| -> Vec<Reading> {
        let times = spanish.find(text, ViewId::SOURCE, reference);
        times
            .spans
            .iter()
            .map(|(ix, span)| {
                let m = times.get(ix);
                (text[span.range()].to_owned(), m.timex.to_owned(), m.start, m.end, m.modifier.relation)
            })
            .collect()
    };

    let cases: &[(&str, &[Expected<'_>])] = &[
        ("> \u{0301}las 15:00", &[("15:00", "T15:00", Some(54_000), None, Plain)]),
        (">= \u{0301}las 15:00", &[("15:00", "T15:00", Some(54_000), None, Plain)]),
        ("< \u{0301}la 1:00", &[("1:00", "T01:00", Some(3_600), None, Plain)]),
        ("<= \u{0301}las 9:30", &[("9:30", "T09:30", Some(34_200), None, Plain)]),
        ("> \u{0301}el 15:00", &[("15:00", "T15:00", Some(54_000), None, Plain)]),
        ("> \u{0301}los 15:00", &[("15:00", "T15:00", Some(54_000), None, Plain)]),
        ("\u{2265} \u{0301}las 15:00", &[("15:00", "T15:00", Some(54_000), None, Plain)]),
        ("> \u{0301}las 15.00", &[("15.00", "T15:00", Some(54_000), None, Plain)]),
        // Marks the Unicode tables also call alphabetic, and a stack of marks.
        ("> \u{036f}las 15:00", &[("15:00", "T15:00", Some(54_000), None, Plain)]),
        (">= \u{0363}las 15:00", &[("15:00", "T15:00", Some(54_000), None, Plain)]),
        ("< \u{0345}la 1:00", &[("1:00", "T01:00", Some(3_600), None, Plain)]),
        ("> \u{036f}\u{0301}las 15:00", &[("15:00", "T15:00", Some(54_000), None, Plain)]),
        ("> \u{0301}las15:00", &[]),
        ("> \u{0301}el lunes", &[("lunes", "XXXX-WXX-1", Some(monday), None, Plain)]),
        ("> \u{0301}ma\u{00f1}ana", &[("ma\u{00f1}ana", "2026-07-15", Some(tomorrow), None, Plain)]),
        (
            "lunes > \u{0301}las 3",
            &[("lunes", "XXXX-WXX-1", Some(monday), None, Plain), ("3", "T03", Some(10_800), None, Plain)],
        ),
        ("lunes > \u{0301}las 3 personas", &[("lunes", "XXXX-WXX-1", Some(monday), None, Plain)]),
        ("despu\u{00e9}s de \u{0301}las 15:00", &[("15:00", "T15:00", Some(54_000), None, Plain)]),
        ("> \u{0301}l\u{00e1}s 15:00", &[("15:00", "T15:00", Some(54_000), None, Plain)]),
        ("> \u{0301}la\u{0301}s 15:00", &[("15:00", "T15:00", Some(54_000), None, Plain)]),
        ("no \u{0301}antes de las 3 de la tarde", &[("antes de las 3 de la tarde", "T15", None, Some(54_000), Before)]),
        // Genuine accented articles keep the comparison bound.
        ("> la\u{0301}s 15:00", &[("> la\u{0301}s 15:00", "T15:00", Some(54_000), None, After)]),
        ("> l\u{00e1}s 15:00", &[("> l\u{00e1}s 15:00", "T15:00", Some(54_000), None, After)]),
        (">= la\u{0301}s 15:00", &[(">= la\u{0301}s 15:00", "T15:00", Some(54_000), None, Since)]),
        ("< la\u{0301} 1:00", &[("< la\u{0301} 1:00", "T01:00", None, Some(3_600), Before)]),
        ("> e\u{0301}l 15:00", &[("> e\u{0301}l 15:00", "T15:00", Some(54_000), None, After)]),
        ("> la\u{0301}s15:00", &[("> la\u{0301}s15:00", "T15:00", Some(54_000), None, After)]),
    ];

    let mut misses = Vec::new();
    for &(text, want) in cases {
        let got = read(text);
        let want: Vec<_> = want.iter().map(|&(s, t, st, en, r)| (s.to_owned(), t.to_owned(), st, en, r)).collect();
        if got != want {
            misses.push(format!("{text:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
