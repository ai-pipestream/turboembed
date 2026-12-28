//! Hyphens and invisible separators inside Dutch negated comparisons and
//! the comma separating a duration from its comparison cue.

use QueryComparisonOp::{Eq, Gte, Lte};
use turbo_analysis_layers::Relation;
use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

fn reference() -> Date {
    Date::new(2026, 7, 14).unwrap()
}

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_default_language(lang).with_reference_date(reference()).build().unwrap()
}

#[test]
fn dutch_joined_comparisons_keep_the_negation_and_direction() {
    let analyzer = analyzer("nl");
    let profile =
        QueryAnalysisProfile::builder().with_default_language("nl").with_reference_date(reference()).build().unwrap();
    let at = |s| Some(DateTime::parse(s).unwrap().local_seconds());
    let past = at("2026-07-13T21:00");
    let future = at("2026-07-14T03:00");
    let gaps = [" ", "-", "\u{2060}", "\u{200b}", "\u{feff}", "\u{2060}\u{2060}"];
    for (head, direction, op, start, end) in [
        ("minder", "na", Gte, future, None),
        ("minder", "vanaf", Gte, future, None),
        ("minder", "voor", Lte, None, past),
        ("meer", "na", Lte, None, future),
        ("meer", "vanaf", Lte, None, future),
        ("meer", "voor", Gte, past, None),
        ("meer", "geleden", Gte, past, None),
        ("minder", "geleden", Lte, None, past),
    ] {
        for a in gaps {
            for b in gaps {
                let anchor = if direction == "geleden" { "" } else { " vandaag" };
                let value = format!("{head}{b}dan 3 uur {direction}{anchor}");
                let query = format!("niet{a}{value}");
                let plan = analyzer.analyze(&query).unwrap();
                let result = profile.analyze(&query).unwrap();
                let [f] = plan.filters.as_slice() else { panic!("{query:?}: {:?}", plan.filters) };
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query:?}: {f:?}") };
                assert_eq!((f.comparison, t.start_epoch_seconds, t.end_epoch_seconds), (op, start, end), "{query:?}");
                assert_eq!(&query[f.span.range()], query);
                assert_eq!(f.surface, query);
                assert_eq!(&query[f.value_span.range()], value);
                assert!(plan.free_text.is_empty(), "{query:?}");
                let rows = result.temporal_filters().collect::<Vec<_>>();
                let [(filter, time)] = rows.as_slice() else { panic!("{query:?}: {rows:?}") };
                assert_eq!(filter.span, f.span);
                assert_eq!(filter.surface, query);
                assert_eq!(*time, t);
                assert!(result.free_text.is_empty());
            }
        }
    }
}

#[test]
fn duration_comma_keeps_the_spaced_bound() {
    for (lang, head, value, op) in [
        ("en", "como minimo", "3 days", Gte),
        ("es", "como mínimo", "3 días", Gte),
        ("es", "como máximo", "3 días", Lte),
        ("es", "no más de", "3 días", Lte),
        ("es", "no menos de", "3 días", Gte),
        ("es", "al menos", "3 días", Gte),
        ("es", "por lo menos", "3 días", Gte),
        ("en", "less than", "3 days", QueryComparisonOp::Lt),
        ("en", "fewer than", "3 days", QueryComparisonOp::Lt),
        ("en", "not at least", "3 days", QueryComparisonOp::Lt),
        ("en", "more than", "3 days", QueryComparisonOp::Gt),
        ("en", "no fewer than", "3 days", Gte),
        ("en", "minimum", "3 days", Gte),
        ("en", "maximum", "3 days", Lte),
        ("en", "not less than", "3 days", Gte),
        ("en", "not more than", "3 days", Lte),
        ("en", "at least", "3 days", Gte),
        ("en", "at most", "3 days", Lte),
        ("en", "at\u{2060}least", "3 days", Gte),
        ("en", "at\u{feff}most", "3 days", Lte),
        ("en", "no-less-than", "3 days", Gte),
        ("en", "not-more-than", "3 days", Lte),
        ("en", "no\u{200b}less than", "3 days", Gte),
        ("es", "no-menos-de", "3 días", Gte),
        ("es", "como\u{2060}mínimo", "3 días", Gte),
        ("en", "no less than", "3 days", Gte),
        ("en", "no more than", "3 days", Lte),
        ("es", "como mínimo", "1,5 horas", Gte),
    ] {
        let a = analyzer(lang);
        for gap in [" ", ", ", ",", " , "] {
            let query = format!("{head}{gap}{value}");
            let plan = a.analyze(&query).unwrap();
            let [f] = plan.filters.as_slice() else { panic!("{query:?}: {:?}", plan.filters) };
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query:?}: {f:?}") };
            assert_eq!(f.comparison, op, "{query:?}");
            assert_eq!(f.surface, query);
            assert_eq!(&query[f.span.range()], query);
            assert_eq!(&query[f.value_span.range()], value);
            assert_eq!(t.duration_ms, Some(if value.starts_with('3') { 259200000 } else { 5400000 }));
            assert!(plan.free_text.is_empty(), "{query:?}");
        }
    }
}

#[test]
fn a_comma_ends_an_ambiguous_clause_before_a_duration() {
    let a = analyzer("en");
    for query in [
        "the show is not over, 3 days",
        "wait no more, 3 days delivery",
        "no less, 3 days",
        "no minimum, 3 days notice",
        "no maximum, 3 days notice",
        "up to, 3 days",
        "not above, 3 days",
        "no over, 3 days",
        "not under, 3 days",
        "no below, 3 days",
        "the show is not-over, 3 days",
        "no\u{2060}more, 3 days",
        "at-least, 3 days",
        "at\u{200b}least, 3 days",
        "no\nless-than, 3 days",
        "no-less\nthan, 3 days",
        "no\u{2060}-less-than, 3 days",
        "no-\u{2060}less-than, 3 days",
    ] {
        let plan = a.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query:?}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query:?}: {f:?}") };
        assert_eq!(f.comparison, Eq, "{query:?}");
        assert_eq!(f.surface, "3 days");
        assert_eq!(&query[f.span.range()], "3 days");
        assert_eq!(f.value_span, f.span);
        assert_eq!(t.duration_ms, Some(259200000));
    }
}

// The profile exposes the grammar duration, whose head stops at the
// comma. For these comparison cues the one-pass plan adds the bound,
// with or without a comma.
#[test]
fn duration_profile_keeps_the_same_value_with_or_without_a_comma() {
    for (lang, head, value) in [("es", "como mínimo", "3 días"), ("en", "at least", "3 days")] {
        let profile = QueryAnalysisProfile::builder()
            .with_default_language(lang)
            .with_reference_date(reference())
            .build()
            .unwrap();
        let spaced = profile.analyze(&format!("{head} {value}")).unwrap();
        let query = format!("{head}, {value}");
        let result = profile.analyze(&query).unwrap();
        let rows = result.temporal_filters().collect::<Vec<_>>();
        let [(filter, time)] = rows.as_slice() else { panic!("{query:?}: {rows:?}") };
        assert_eq!(filter.surface, value);
        assert_eq!(&query[filter.span.range()], value);
        assert_eq!(time.duration_ms, Some(259200000));
        let expected = spaced.temporal_filters().collect::<Vec<_>>();
        let [(headed, duration)] = expected.as_slice() else { panic!("{query:?}: {expected:?}") };
        assert_eq!(headed.surface, format!("{head} {value}"));
        assert_eq!((time.modifier.relation, duration.modifier.relation), (Relation::None, Relation::Since));
        let mut plain = (*duration).clone();
        plain.modifier.relation = Relation::None;
        assert_eq!(*time, &plain);
    }
}

#[test]
fn a_comma_keeps_a_trailing_qualifier_with_its_own_value() {
    for (lang, query, surface) in [
        ("en", "2 hours maximum, 3 days notice", "3 days"),
        ("en", "2 hours at least, 3 days notice", "3 days"),
        ("en", "2 hours at\u{2060}least, 3 days notice", "3 days"),
        ("es", "2 horas como mínimo, 3 días de antelación", "3 días"),
        ("es", "2 horas como máximo, 3 días", "3 días"),
        ("en", "$9 at most, 3 days delivery", "3 days"),
        ("en", "20 kg maximum, 3 days delivery", "3 days"),
        ("en", "2 hours no-less-than, 3 days notice", "3 days"),
        ("en", "5 maximum, 3 days notice", "3 days"),
        ("en", "3 days notice minimum, 2 hours setup", "2 hours"),
        ("en", "3 days notice at least, 2 hours setup", "2 hours"),
        ("es", "48 horas de antelación como mínimo, 2 noches", "2 noches"),
        ("es", "3 días de antelación como mínimo, 2 horas", "2 horas"),
        ("en", "5 guests maximum, 3 days notice", "3 days"),
        ("es", "5 personas como máximo, 3 días", "3 días"),
        ("en", "five guests maximum, 3 days notice", "3 days"),
        ("en", "an adult maximum, 3 days notice", "3 days"),
        ("es", "una persona como máximo, 3 días", "3 días"),
        ("en", "a guest at most, 3 days notice", "3 days"),
        ("es", "un invitado como máximo, 3 días", "3 días"),
        ("en", "a dozen guests maximum, 3 days notice", "3 days"),
        ("en", "a few guests at most, 3 days delivery", "3 days"),
        ("en", "several guests maximum, 3 days notice", "3 days"),
        ("es", "una docena de personas como máximo, 3 días", "3 días"),
        ("es", "varias personas como máximo, 3 días", "3 días"),
        ("es", "varias personas como mínimo, 3 días", "3 días"),
        ("en", "equipment rental maximum, 3 days notice", "3 days"),
        ("es", "cinco personas como máximo, 3 días", "3 días"),
        ("en", "an hour of setup minimum, 3 days notice", "3 days"),
        ("en", "$9.50 service fee at most, 3 days delivery", "3 days"),
        ("es", "1,5 kg de equipaje como mínimo, 3 días", "3 días"),
        ("en", "5.25 credit points minimum, 3 days notice", "3 days"),
        ("en", "5 guests and staff maximum, 3 days notice", "3 days"),
        ("es", "2 horas y media de antelación como mínimo, 3 días", "3 días"),
    ] {
        let plan = analyzer(lang).analyze(query).unwrap();
        let last = plan.filters.last().unwrap();
        assert_eq!(last.surface, surface, "{query:?}");
        assert_eq!(last.comparison, Eq);
        assert_eq!(last.value_span, last.span);
        assert_eq!(&query[last.span.range()], surface);
    }
}

#[test]
fn a_request_preposition_or_clause_boundary_can_start_a_new_bound() {
    for query in [
        "we need at least, 3 days",
        "2 hours, at least, 3 days",
        "2 hours or at least, 3 days",
        "3 days notice and at least, 3 days",
        "5 guests maximum. We need at least, 3 days",
        "5 guests maximum; we need at least, 3 days",
        "5 guests maximum\nat least, 3 days",
        "5 guests maximum, we need at least, 3 days",
        "2.5 hours notice: at least, 3 days",
        "we need a reservation for at least, 3 days",
        "book 2 rooms for at least, 3 days",
        "2 guests need at least, 3 days",
        "a family requires at least, 3 days",
        "3 rooms. at least, 3 days",
    ] {
        let plan = analyzer("en").analyze(query).unwrap();
        let last = plan.filters.last().unwrap();
        assert_eq!(last.surface, "at least, 3 days", "{query:?}");
        assert_eq!(last.comparison, Gte);
    }
    for query in [
        "5 personas y como mínimo, 3 días",
        "reservar por como mínimo, 3 días",
        "reservar 2 habitaciones durante como mínimo, 3 días",
        "4 personas necesitan como mínimo, 3 días",
        "2 horas de antelación o como mínimo, 3 días",
        "1,5 horas de antelación. Como mínimo, 3 días",
    ] {
        let plan = analyzer("es").analyze(query).unwrap();
        let last = plan.filters.last().unwrap();
        assert_eq!(last.comparison, Gte, "{query:?}");
        assert_eq!(&query[last.value_span.range()], "3 días");
    }
}

#[test]
fn a_comma_does_not_join_prose_or_a_list_to_a_duration() {
    let a = analyzer("en");
    for query in [
        "at least,, 3 days",
        "at least; 3 days",
        "at least\n, 3 days",
        "at least,\n3 days",
        "at least, 3\ndays",
        "at least once, 3 days",
        "the show is over, 3 days",
        "3 min, 3 days",
        "at least, $3",
        "at least, 3 kg",
    ] {
        let plan = a.analyze(query).unwrap();
        assert!(!plan.filters.is_empty(), "{query:?}");
        assert!(
            plan.filters.iter().all(|f| f.comparison == Eq && !f.surface.contains(',')),
            "{query:?}: {:?}",
            plan.filters
        );
    }
}

#[test]
fn a_move_after_a_dutch_head_may_cross_one_line_break() {
    let a = analyzer("nl");
    let profile =
        QueryAnalysisProfile::builder().with_default_language("nl").with_reference_date(reference()).build().unwrap();
    let shifted = Some(DateTime::parse("2026-07-14T03:00").unwrap().local_seconds());
    for (head, op, start, end) in [("minder", Gte, shifted, None), ("meer", Lte, None, shifted)] {
        for gap in [" ", "-", "\u{2060}"] {
            for tail in [
                "\n3 uur na vandaag",
                " 3\nuur na vandaag",
                " 3 uur\nna vandaag",
                " 3 uur na\nvandaag",
                " 3 uur\r\nna vandaag",
                " 3 uur\u{2028}na vandaag",
            ] {
                let value = format!("{head}{gap}dan{tail}");
                let query = format!("niet{gap}{value}");
                let plan = a.analyze(&query).unwrap();
                let [f] = plan.filters.as_slice() else { panic!("{query:?}: {:?}", plan.filters) };
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query:?}: {f:?}") };
                assert_eq!((f.comparison, t.start_epoch_seconds, t.end_epoch_seconds), (op, start, end), "{query:?}");
                assert_eq!(f.surface, query);
                assert_eq!(&query[f.span.range()], query);
                assert_eq!(&query[f.value_span.range()], value);
                assert!(plan.free_text.is_empty(), "{query:?}");
                let result = profile.analyze(&query).unwrap();
                let rows = result.temporal_filters().collect::<Vec<_>>();
                let [(filter, time)] = rows.as_slice() else { panic!("{query:?}: {rows:?}") };
                assert_eq!(filter.span, f.span);
                assert_eq!(filter.surface, query);
                assert_eq!(*time, t);
                assert!(result.free_text.is_empty());
            }
            let paragraph = format!("niet{gap}{head}{gap}dan 3 uur\n\nna vandaag");
            let plan = a.analyze(&paragraph).unwrap();
            assert!(plan.filters.iter().all(|f| !f.surface.contains('\n')));
            let result = profile.analyze(&paragraph).unwrap();
            assert!(result.temporal_filters().all(|(f, _)| !f.surface.contains('\n')));
        }
    }
}

#[test]
fn niet_does_not_cross_a_line_or_a_loose_hyphen() {
    let a = analyzer("nl");
    let profile =
        QueryAnalysisProfile::builder().with_default_language("nl").with_reference_date(reference()).build().unwrap();
    for head in ["minder", "meer"] {
        for query in [
            format!("niet\n{head} dan 3 uur na vandaag"),
            format!("niet {head}\ndan 3 uur na vandaag"),
            format!("niet -{head} dan 3 uur na vandaag"),
            format!("niet- {head} dan 3 uur na vandaag"),
            format!("niet {head}- dan 3 uur na vandaag"),
        ] {
            let plan = a.analyze(&query).unwrap();
            let result = profile.analyze(&query).unwrap();
            assert!(result.temporal_filters().all(|(f, _)| !f.surface.starts_with("niet")), "{query:?}");
            assert!(plan.filters.iter().all(|f| !f.surface.starts_with("niet")), "{query:?}: {:?}", plan.filters);
        }
    }
}

#[test]
fn joined_calendar_moves_keep_the_inclusive_day() {
    use QueryComparisonOp::Lt;
    let a = analyzer("nl");
    let profile =
        QueryAnalysisProfile::builder().with_default_language("nl").with_reference_date(reference()).build().unwrap();
    let at = |s| Some(DateTime::parse(s).unwrap().local_seconds());
    for (query, op, start, end) in [
        ("niet-meer-dan 3 dagen vanaf nu", Lt, None, at("2026-07-18T00:00")),
        ("niet-minder-dan 3 dagen vanaf nu", Gte, at("2026-07-17T00:00"), None),
        ("niet-meer-dan 3 dagen na kerstmis", Lt, None, at("2026-12-29T00:00")),
        ("niet-meer-dan 3 dagen voor kerstmis", Gte, at("2026-12-22T00:00"), None),
    ] {
        let plan = a.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query:?}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query:?}: {f:?}") };
        assert_eq!((f.comparison, t.start_epoch_seconds, t.end_epoch_seconds), (op, start, end), "{query:?}");
        assert_eq!(f.surface, query);
        assert!(plan.free_text.is_empty());
        let result = profile.analyze(query).unwrap();
        let rows = result.temporal_filters().collect::<Vec<_>>();
        let [(filter, time)] = rows.as_slice() else { panic!("{query:?}: {rows:?}") };
        assert_eq!(filter.span, f.span);
        assert_eq!(filter.surface, query);
        assert_eq!(*time, t);
        assert!(result.free_text.is_empty());
    }
}
