//! Article-led Spanish clocks use the same source spans and values on both
//! query paths and in the whole document. Query filters additionally expand
//! a point to the half-open interval of its grain.

use turbo_analysis::ViewId;
use turbo_analysis_layers::Relation;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, StructuredFilterPayload};

const TODAY: i64 = 1_783_987_200;

struct Spanish {
    document: TimeAnnotator,
    reference: DateTime,
    plan: OnePassQueryAnalyzer,
    profile: QueryAnalysisProfile,
}

impl Spanish {
    fn new() -> Self {
        let d = Date::new(2026, 7, 14).unwrap();
        Self {
            document: TimeAnnotator::spanish(),
            reference: DateTime::midnight(d),
            plan: OnePassQueryAnalyzer::builder().with_default_language("es").with_reference_date(d).build().unwrap(),
            profile: QueryAnalysisProfile::builder()
                .with_default_language("es")
                .with_reference_date(d)
                .build()
                .unwrap(),
        }
    }

    fn check(&self, text: &str, expected: &[(&str, i64, i64)], free: Option<&str>) {
        let times = self.document.find(text, ViewId::SOURCE, Some(self.reference));
        let plan = self.plan.analyze(text).unwrap();
        let profile = self.profile.analyze(text).unwrap();
        let planned: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => Some((f.span, &f.surface, t)),
                _ => None,
            })
            .collect();
        let analyzed: Vec<_> = profile
            .filters
            .iter()
            .filter_map(|f| match &f.kind {
                FilterKind::Temporal(t) => Some((f.span, &f.surface, t)),
                _ => None,
            })
            .collect();
        assert_eq!(times.spans.len(), expected.len(), "document {text}");
        assert_eq!(planned.len(), expected.len(), "plan {text}: {planned:?}");
        assert_eq!(analyzed, planned, "profile {text}");
        for (((ix, span), (qspan, surface, t)), &(want, start, seconds)) in
            times.spans.iter().zip(planned).zip(expected)
        {
            let doc = times.get(ix);
            assert_eq!(&text[span.range()], want, "{text}");
            assert_eq!(qspan, span, "{text}");
            assert_eq!(surface, want, "{text}");
            assert_eq!(doc.start, Some(start), "{text}");
            assert_eq!((doc.kind, doc.grain, doc.modifier), (t.kind, t.grain, t.modifier), "{text}");
            assert_eq!(doc.timex, t.value_text, "{text}");
            assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(start), Some(start + seconds)), "{text}");
            assert!(t.start_inclusive && !t.end_inclusive, "{text}");
            if want.contains("cerca") || want.contains("alrededor") {
                assert_eq!(t.modifier.relation, Relation::Approx, "{text}");
            }
        }
        if let Some(free) = free {
            assert_eq!(plan.free_text, free, "plan {text}");
            assert_eq!(profile.free_text, free, "profile {text}");
        }
    }
}

#[test]
fn a_bare_hour_needs_no_day() {
    let es = Spanish::new();
    for (text, surface, free) in [
        ("a las 2", "2", ""),
        ("a las dos", "dos", ""),
        ("a las dos con Ana", "dos", "Ana"),
        ("a las dos, personas", "dos", "personas"),
        ("reunión A LAS DOS, puedes llamarme", "DOS", "reunión puedes llamarme"),
        ("a las 2 puedes llamarme", "2", "puedes llamarme"),
    ] {
        es.check(text, &[(surface, 7200, 3600)], Some(free));
    }
    es.check(
        "Martes: a las 9 reunión, a las 11 tarea",
        &[("Martes", TODAY, 86400), ("9", 32400, 3600), ("11", 39600, 3600)],
        Some("reunión tarea"),
    );
    es.check("a las dos y cuarto puedes llamarme", &[("dos y cuarto", 8100, 60)], Some("puedes llamarme"));
    es.check("a las 24", &[("24", 0, 3600)], Some(""));
    es.check("hoy a la uno", &[("hoy a la uno", TODAY + 3600, 3600)], Some(""));
    es.check("a la una", &[("una", 3600, 3600)], Some(""));
    for suffix in [
        "https://x.example/personas",
        "https://x.example/en punto",
        "https://x.example/y media",
        "https://x.example/menos diez",
        "personas://x",
    ] {
        es.check(&format!("a las 2 {suffix}"), &[("2", 7200, 3600)], None);
    }
    es.check(
        "a las 2 https://x.example/personas y mañana",
        &[("2", 7200, 3600), ("mañana", TODAY + 86400, 86400)],
        None,
    );
}

#[test]
fn both_bare_bounds_are_independent_clocks() {
    let es = Spanish::new();
    for (first, second) in [("2", "3"), ("dos", "tres"), ("2", "tres")] {
        for suffix in ["", " puedes llamarme", " https://x.example/personas"] {
            es.check(
                &format!("entre las {first} y las {second}{suffix}"),
                &[(first, 7200, 3600), (second, 10800, 3600)],
                None,
            );
        }
    }
    es.check(
        "entre la una y las dos puedes llamarme",
        &[("una", 3600, 3600), ("dos", 7200, 3600)],
        Some("puedes llamarme"),
    );
    es.check("entre las 2 y las 3, personas", &[("2", 7200, 3600), ("3", 10800, 3600)], Some("personas"));
    es.check(
        "entre las dos y las tres de la tarde",
        &[("entre las dos y las tres de la tarde", 50400, 3600)],
        Some(""),
    );
    es.check(
        "hoy entre las 2 y las 3 https://x.example/personas",
        &[("hoy entre las 2 y las 3", TODAY + 7200, 3600)],
        None,
    );
}

#[test]
fn meridiem_ranges_remain_one_interval() {
    let es = Spanish::new();
    for text in [
        "entre las 2 p. m. y las 4 p. m.",
        "de las 2 p. m. a las 4 p. m.",
        "entre las 2 y las 4 p. m.",
        "entre las 2 pm y las 4 pm",
        "desde las 2 p. m. hasta las 4 p. m.",
    ] {
        es.check(text, &[(text, 50400, 7200)], Some(""));
    }
}

#[test]
fn cached_day_keeps_an_approximate_hour_before_prose() {
    let es = Spanish::new();
    for cue in ["cerca", "alrededor"] {
        for (clock, start, width) in [
            ("dos", 7200, 3600),
            ("2", 7200, 3600),
            ("dos y cuarto", 8100, 60),
            ("dos y media", 9000, 60),
            ("dos menos diez", 6600, 60),
        ] {
            let surface = format!("hoy {cue} de las {clock}");
            for (suffix, free) in [
                (" puedes llamarme", Some("puedes llamarme")),
                (", puedes llamarme", Some("puedes llamarme")),
                (" https://x.example/personas", None),
            ] {
                es.check(&format!("{surface}{suffix}"), &[(&surface, TODAY + start, width)], free);
            }
            es.check(&format!("{surface} personas"), &[("hoy", TODAY, 86400)], None);
        }
    }
    es.check("hoy cerca de las dos https://x.example/info personas", &[("hoy", TODAY, 86400)], None);
    es.check(
        "hoy, cerca de las dos puedes llamarme",
        &[("hoy", TODAY, 86400), ("cerca de las dos", 7200, 3600)],
        Some("puedes llamarme"),
    );
    es.check(
        "mañana alrededor de la una puedes llamarme",
        &[("mañana alrededor de la una", TODAY + 90000, 3600)],
        Some("puedes llamarme"),
    );
}

#[test]
fn minuted_clocks_take_the_day_part_and_optional_day() {
    let es = Spanish::new();
    es.check(
        "a las dos y cuarto de la tarde https://x.example/personas",
        &[("dos y cuarto de la tarde", 51300, 60)],
        None,
    );
    es.check("a las dos y cuarto de la tarde personas", &[("dos y cuarto de la tarde", 51300, 60)], Some("personas"));
    es.check("dos y cuarto de la tarde", &[("dos y cuarto de la tarde", 51300, 60)], Some(""));
    for (clock, start, width) in [
        ("dos", 50400, 3600),
        ("dos y cuarto", 51300, 60),
        ("dos y media", 52200, 60),
        ("dos menos diez", 49800, 60),
        ("dos y treinta y cinco", 52500, 60),
    ] {
        for (day, base) in [("", 0), (" hoy", TODAY)] {
            let surface = format!("{clock} de la tarde{day}");
            for suffix in ["", " puedes llamarme"] {
                es.check(&format!("a las {surface}{suffix}"), &[(&surface, base + start, width)], Some(suffix.trim()));
            }
        }
    }
}

#[test]
fn the_noun_after_the_last_hour_still_refuses_the_clock() {
    let es = Spanish::new();
    for text in [
        "a las 2 personas",
        "a las 2 https://x.example/info personas",
        "a las dos https://x.example/info https://x.example/personas mesas",
        "a las 24 personas",
        "a las dos personas",
        "a las dos y cuarto personas",
        "a las dos menos diez personas",
        "a la una persona",
        "entre las 2 y las 3 personas",
        "entre las dos y las tres personas",
        "a las 2 por ciento",
        "a las 2%",
        "https://x.example/a/las/2",
    ] {
        es.check(text, &[], None);
    }
}

/// The day must open the same clock window with either spelling. The
/// prefix and the day have different byte lengths in NFC and NFD.
#[test]
fn decomposed_days_keep_approximate_clocks_and_source_spans() {
    let es = Spanish::new();
    for (prefix, day) in [("café", "mañana"), ("cafe\u{301}", "man\u{303}ana"), ("cafe\u{301}", "MAN\u{303}ANA")] {
        for cue in ["cerca", "alrededor"] {
            let clock = format!("{day} {cue} de las dos");
            for before in ["", "esta "] {
                for (tail, start, width) in [("", 7200, 3600), (" y media", 9000, 60)] {
                    let surface = format!("{clock}{tail}");
                    es.check(
                        &format!("{prefix}: {before}{surface} puedes llamarme"),
                        &[(&surface, TODAY + 86400 + start, width)],
                        Some(&format!("{prefix} puedes llamarme")),
                    );
                    es.check(
                        &format!("{prefix}: {before}{surface} https://x.example/info llamar"),
                        &[(&surface, TODAY + 86400 + start, width)],
                        None,
                    );
                }
            }
            es.check(&format!("{prefix}: {clock} personas"), &[(day, TODAY + 86400, 86400)], None);
            es.check(
                &format!("{prefix}: esta {clock} personas"),
                &[(&format!("esta {day}"), TODAY + 28800, 14400)],
                None,
            );
        }
    }
}

/// A bare clock before `por la <part>` keeps its own window beside the
/// part when a skipped address chunk or a paragraph break refuses the
/// composite (#4041), as the `de la` sibling and the day-plus-part rows
/// already do. One line break still joins, and no-gap text still
/// composes one clock on the document grammar and both query paths.
#[test]
fn a_refused_por_la_composite_leaves_the_bare_clock() {
    let es = Spanish::new();
    for gap in ["https://x.example/a", "\n\n", "\u{2029}"] {
        es.check(&format!("a las 3 {gap} por la tarde"), &[("3", 10800, 3600), ("por la tarde", 57600, 14400)], None);
        es.check(&format!("a las 3 {gap} por la mañana"), &[("3", 10800, 3600), ("por la mañana", 28800, 14400)], None);
    }
    es.check("a las 3 https://x.example/a de la tarde", &[("3", 10800, 3600)], None);
    es.check("a las 3 https://x.example/a mañana", &[("3", 10800, 3600), ("mañana", TODAY + 86400, 86400)], None);
    es.check("a las 3\npor la tarde", &[("3\npor la tarde", 54000, 3600)], None);
    es.check("a las 3 por la tarde", &[("3 por la tarde", 54000, 3600)], Some(""));
}
