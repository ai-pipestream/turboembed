//! A fraction of a length that moves a day, a dated day, a holiday or a
//! weekend beside another filter (`1,5 week na vandaag 3pm`). The length
//! is read once: it moves its day, or before a weekend it is refused with
//! it, and it never comes back as a quantity because a clock keeps the
//! query's other filters alive. A length that is an age or a distance is
//! a quantity still. Both query analyzers agree. Reference: 2026-07-14.

use turbo_query::{
    Date, DateTime, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

use QueryComparisonOp::{Eq, Gt, Gte, Lt, Range};

/// A filter as its surface, comparison, bounds and, for a quantity, its
/// amount and unit.
type Filter = (&'static str, QueryComparisonOp, Option<i64>, Option<i64>, Option<(&'static str, &'static str)>);

/// A query, its filters and the free text left over.
type Want = (&'static str, Vec<Filter>, &'static str);

fn at(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

/// The clock `3pm` with no date.
fn three_pm() -> Filter {
    ("3pm", Range, at("1970-01-01T15:00"), at("1970-01-01T16:00"), None)
}

/// The hour from `start`, which a fraction of a week or a day lands in.
fn hour(surface: &'static str, start: &str) -> Filter {
    let start = at(start);
    (surface, Range, start, start.map(|s| s + 3600), None)
}

fn quantity(surface: &'static str, op: QueryComparisonOp, amount: &'static str, unit: &'static str) -> Filter {
    (surface, op, None, None, Some((amount, unit)))
}

/// Each query gives the filters and free text wanted from the one-pass
/// analyzer, and the same filters from the profile, which states no
/// comparison. Every filter spans its own surface. Every miss is listed.
fn check(language: &str, wants: &[Want]) {
    let date = Date::new(2026, 7, 14).unwrap();
    let one_pass =
        OnePassQueryAnalyzer::builder().with_default_language(language).with_reference_date(date).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language(language).with_reference_date(date).build().unwrap();
    let mut misses = Vec::new();
    for (query, filters, free) in wants {
        let plan = one_pass.analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                assert_eq!(&query[f.span.range()], f.surface, "{language} {query:?}");
                let (start, end, amount) = match &f.payload {
                    StructuredFilterPayload::Temporal(t) => (t.start_epoch_seconds, t.end_epoch_seconds, None),
                    StructuredFilterPayload::Quantity { raw, .. } => {
                        (None, None, Some((raw.decimal_text.as_str(), raw.unit.as_str())))
                    }
                    other => panic!("{language} {query:?}: {other:?}"),
                };
                (f.surface.as_str(), f.comparison, start, end, amount)
            })
            .collect();
        if got != *filters || plan.free_text != *free {
            misses.push(format!(
                "{language} {query:?}:\n   got {got:?} free {:?}\n  want {filters:?} free {free:?}",
                plan.free_text
            ));
        }
        let analysis = profile.analyze(query).unwrap();
        let got: Vec<_> = analysis
            .filters
            .iter()
            .map(|f| {
                assert_eq!(&query[f.span.range()], f.surface, "{language} profile {query:?}");
                let (start, end, amount) = match &f.kind {
                    FilterKind::Temporal(t) => (t.start_epoch_seconds, t.end_epoch_seconds, None),
                    FilterKind::Quantity(q) => (None, None, Some((q.decimal_text.as_str(), q.unit.as_str()))),
                    other => panic!("{language} profile {query:?}: {other:?}"),
                };
                (f.surface.as_str(), start, end, amount)
            })
            .collect();
        // The profile's quantity starts at its amount, after `over`.
        let bare = |s: &'static str, quantity: bool| if quantity { s.trim_start_matches("over ") } else { s };
        let want: Vec<_> = filters.iter().map(|&(s, _, a, b, q)| (bare(s, q.is_some()), a, b, q)).collect();
        if got != want {
            misses.push(format!("{language} profile {query:?}:\n   got {got:?}\n  want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A week and a half is 252 hours, so it lands on noon.
#[test]
fn a_dutch_fraction_moves_its_day_and_the_clock_stands_alone() {
    let moved = |query, surface, start: &str| (query, vec![hour(surface, start), three_pm()], "");
    check(
        "nl",
        &[
            moved("1,5 week na vandaag 3pm", "1,5 week na vandaag", "2026-07-24T12:00"),
            moved("anderhalve week na vandaag 3pm", "anderhalve week na vandaag", "2026-07-24T12:00"),
            moved("een halve week na vandaag 3pm", "een halve week na vandaag", "2026-07-17T12:00"),
            moved("1,5 weken na 3 juli 3pm", "1,5 weken na 3 juli", "2027-07-13T12:00"),
            moved("1,5 weken voor pasen 3pm", "1,5 weken voor pasen", "2027-03-17T12:00"),
            moved("1,5 weken en 2 dagen na vandaag 3pm", "1,5 weken en 2 dagen na vandaag", "2026-07-26T12:00"),
            moved("2 weken en 1,5 dagen na vandaag 3pm", "2 weken en 1,5 dagen na vandaag", "2026-07-29T12:00"),
            ("een week en een half na vandaag", vec![hour("een week en een half na vandaag", "2026-07-24T12:00")], ""),
        ],
    );
}

/// One line break inside the phrase keeps it whole: the length still
/// moves its day and is no quantity.
#[test]
fn a_line_break_inside_the_moved_day_keeps_the_length_in_it() {
    let moved = |query, surface, start: &str| (query, vec![hour(surface, start), three_pm()], "");
    check(
        "nl",
        &[
            moved("1,5 weken\nna vandaag 3pm", "1,5 weken\nna vandaag", "2026-07-24T12:00"),
            moved("1,5 weken na\nvandaag 3pm", "1,5 weken na\nvandaag", "2026-07-24T12:00"),
            moved("een week en\neen half na vandaag 3pm", "een week en\neen half na vandaag", "2026-07-24T12:00"),
            moved("1,5 weken\ngeleden 3pm", "1,5 weken\ngeleden", "2026-07-03T12:00"),
            moved("over\n1,5 weken 3pm", "over\n1,5 weken", "2026-07-24T12:00"),
        ],
    );
}

/// A fraction before a weekend is refused with it, and no part of it
/// reads again as a quantity.
#[test]
fn a_dutch_fraction_before_a_weekend_is_no_quantity_beside_a_clock() {
    check(
        "nl",
        &[
            ("1,5 week na het weekend 3pm", vec![three_pm()], "1,5 week weekend"),
            ("een week en een half na het weekend", vec![], "week half weekend"),
        ],
    );
}

/// In Spanish `3pm` after a dated day is that day's clock, so the
/// fraction moves the clock on it: `1,5 semanas después del 3 de julio
/// 3pm` is 252 hours after 3 July at 15:00. After `dentro de` and a
/// holiday the clock stands alone.
#[test]
fn a_spanish_fraction_moves_its_day() {
    check(
        "es",
        &[
            (
                "1,5 semanas después del 3 de julio 3pm",
                vec![hour("1,5 semanas después del 3 de julio 3pm", "2027-07-14T03:00")],
                "",
            ),
            (
                "1,5 semanas antes de anteayer 3pm",
                vec![hour("1,5 semanas antes de anteayer 3pm", "2026-07-02T03:00")],
                "",
            ),
            (
                "dentro de 1,5 semanas 3pm",
                vec![
                    ("dentro de 1,5 semanas", Range, at("2026-07-14T00:00"), at("2026-07-24T12:00"), None),
                    three_pm(),
                ],
                "",
            ),
            (
                "1,5 semanas antes de pascua 3pm",
                vec![hour("1,5 semanas antes de pascua", "2027-03-17T12:00"), three_pm()],
                "",
            ),
        ],
    );
}

/// An age and a distance are quantities beside the same clock.
#[test]
fn an_age_or_a_distance_beside_a_clock_is_still_a_quantity() {
    check(
        "nl",
        &[
            (
                "1,5 weken oud na vandaag 3pm",
                vec![
                    quantity("1,5 weken oud", Eq, "1.5", "weeks old"),
                    ("na vandaag", Gte, at("2026-07-15T00:00"), None, None),
                    three_pm(),
                ],
                "",
            ),
            ("1,5 km geleden 3pm", vec![quantity("1,5 km", Eq, "1.5", "km"), three_pm()], "geleden"),
        ],
    );
    check(
        "en",
        &[
            (
                "3.5 weeks old before monday 3pm",
                vec![
                    quantity("3.5 weeks old", Eq, "3.5", "weeks old"),
                    ("before monday 3pm", Lt, None, at("2026-07-20T15:00"), None),
                ],
                "",
            ),
            ("over 2 years old 3pm", vec![quantity("over 2 years old", Gt, "2", "years old"), three_pm()], ""),
        ],
    );
}
