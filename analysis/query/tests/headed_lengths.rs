//! A comparator head before a length nothing moves, in queries (#4488,
//! #4811). `niet meer dan 3 dagen` is at most three days with no `niet`
//! left in free text, in step with `no more than 3 days`, and the query
//! profile reads the head and the length as one mention too. Reference
//! date 2026-07-14.

use turbo_analysis_layers::{Relation, TimeKind};
use turbo_query::{Date, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload};

const DAY: i64 = 86_400_000;

/// The surface, value text, operator and length of each length filter,
/// the surface of any other filter, and the free text.
fn planned(language: &str, query: &str) -> (Vec<String>, String) {
    let plan = OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language(language)
        .build()
        .unwrap()
        .analyze(query)
        .unwrap();
    let filters = plan
        .filters
        .iter()
        .map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) if t.kind == TimeKind::Duration => {
                // The bounds of a length say what its operator says.
                assert_eq!(t.start_inclusive, f.comparison != QueryComparisonOp::Gt, "{query}");
                assert_eq!(t.end_inclusive, f.comparison == QueryComparisonOp::Lte, "{query}");
                let value = &query[f.value_span.range()];
                format!("{}|{value}|{:?}|{}", f.surface, f.comparison, t.duration_ms.unwrap())
            }
            _ => format!("{}|{:?}", f.surface, f.comparison),
        })
        .collect();
    (filters, plan.free_text)
}

fn check(language: &str, rows: &[(&str, &[String], &str)]) {
    let mut failures = Vec::new();
    for (query, filters, free) in rows {
        let got = planned(language, query);
        if got.0 != *filters || got.1 != *free {
            failures.push(format!("{language} {query:?}: got {got:?}, want {filters:?} free {free:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// One length filter over `surface`, whose value is `value`.
fn length(surface: &str, value: &str, op: QueryComparisonOp, ms: i64) -> String {
    format!("{surface}|{value}|{op:?}|{ms}")
}

#[test]
fn a_negated_dutch_head_reverses_a_bare_length() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    for (head, op) in [
        ("niet meer dan", Lte),
        ("niet langer dan", Lte),
        ("Niet Meer Dan", Lte),
        ("niet-meer dan", Lte),
        ("niet\u{2060}meer dan", Lte),
        ("niet minder dan", Gte),
        ("niet korter dan", Gte),
        ("niet hooguit", Gt),
        ("niet minstens", Lt),
        ("meer dan", Gt),
        ("langer dan", Gt),
        ("minder dan", Lt),
        ("korter dan", Lt),
        ("hooguit", Lte),
        ("minstens", Gte),
    ] {
        let query = format!("{head} 3 dagen");
        check("nl", &[(&query, &[length(&query, "3 dagen", op, 3 * DAY)], "")]);
    }
}

#[test]
fn a_negated_dutch_head_leaves_the_rest_of_the_query_alone() {
    use QueryComparisonOp::{Gte, Lte};
    let hour = DAY / 24;
    check(
        "nl",
        &[
            (
                "niet meer dan 3 uur na 17:00",
                &[length("niet meer dan 3 uur", "3 uur", Lte, 3 * hour), "na 17:00|Gt".to_owned()],
                "",
            ),
            (
                "levering niet meer dan 2 weken graag",
                &[length("niet meer dan 2 weken", "2 weken", Lte, 14 * DAY)],
                "levering graag",
            ),
            (
                "niet minder dan 1 uur en 30 minuten",
                &[length("niet minder dan 1 uur en 30 minuten", "1 uur en 30 minuten", Gte, 3 * hour / 2)],
                "",
            ),
            // The moved day keeps its own bound, and a count is no length.
            ("niet meer dan 3 dagen geleden", &["niet meer dan 3 dagen geleden|Gte".to_owned()], ""),
            ("niet meer dan 3 personen", &[], "niet 3 personen"),
            // A fraction of a year moves no day, so no part of it reads.
            ("niet meer dan 1,5 jaar vanaf vandaag", &[], "niet meer dan 1,5 jaar vanaf vandaag"),
            ("niet minder dan 1,5 jaar vanaf vandaag", &[], "niet minder dan 1,5 jaar vanaf vandaag"),
            ("niet meer dan 3 jaar oud", &[length("niet meer dan 3 jaar", "3 jaar", Lte, 3 * 365 * DAY)], "oud"),
            // A range takes the day, so the part of a month moves nothing
            // and keeps its head.
            (
                "niet meer dan 1,5 maand vanaf 1 juli tot 15 augustus",
                &[
                    length("niet meer dan 1,5 maand", "1,5 maand", Lte, 45 * DAY),
                    "vanaf 1 juli tot 15 augustus|Range".to_owned(),
                ],
                "",
            ),
            (
                "niet minder dan 1,5 maand vanaf maandag tot vrijdag",
                &[
                    length("niet minder dan 1,5 maand", "1,5 maand", Gte, 45 * DAY),
                    "vanaf maandag tot vrijdag|Range".to_owned(),
                ],
                "",
            ),
        ],
    );
}

/// English and Spanish queries keep the filters they had when the head
/// was read from the words before a plain length.
#[test]
fn english_and_spanish_heads_keep_their_filters() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    for (language, value, heads) in [
        (
            "en",
            "3 days",
            &[
                ("no more than", Lte),
                ("not more than", Lte),
                ("no longer than", Lte),
                ("not exceeding", Lte),
                ("at most", Lte),
                ("up to", Lte),
                ("a maximum of", Lte),
                ("no less than", Gte),
                ("at least", Gte),
                ("fewer than", Lt),
                ("not at most", Gt),
                ("not at least", Lt),
                ("not a maximum of", Gt),
                ("no more", Lte),
                ("over", Gt),
            ][..],
        ),
        (
            "es",
            "3 días",
            &[
                ("no más de", Lte),
                ("no menos de", Gte),
                ("como máximo", Lte),
                ("al menos", Gte),
                ("no al menos", Lt),
                ("no un máximo de", Gt),
                ("más de", Gt),
                ("menos de", Lt),
            ],
        ),
    ] {
        for (head, op) in heads {
            let query = format!("{head} {value}");
            check(language, &[(&query, &[length(&query, value, *op, 3 * DAY)], "")]);
        }
    }
    let bound = length("a maximum of 3 business days", "3 business days", Lte, 3 * DAY);
    check(
        "en",
        &[
            ("at least 18 years old", &["at least 18 years old|Gte".to_owned()], ""),
            // The time window opens after the article here.
            ("a maximum of 3 business days before 5pm", &[bound, "before 5pm|Lt".to_owned()], ""),
            ("no less than 2 hours starting 5pm", &["2 hours starting 5pm|Range".to_owned()], "no less than"),
            ("at least 1.25 months after now", &[], "at least 1.25 months now"),
        ],
    );
}

/// The query profile states the head on the mention itself.
#[test]
fn the_profile_reads_the_head_with_its_length() {
    use Relation::{Less, None as Plain, Since, Until};
    for (language, query, surface, relation) in [
        ("en", "no more than 3 days", "no more than 3 days", Until),
        ("en", "no less than 3 days", "no less than 3 days", Since),
        ("en", "at most 3 days", "at most 3 days", Until),
        ("en", "up to 3 days", "up to 3 days", Until),
        ("en", "fewer than 3 days", "fewer than 3 days", Less),
        ("en", "not at most 3 days", "3 days", Plain),
        ("es", "no más de 3 días", "no más de 3 días", Until),
        ("nl", "niet meer dan 3 dagen", "niet meer dan 3 dagen", Until),
        ("nl", "niet minder dan 3 dagen", "niet minder dan 3 dagen", Since),
    ] {
        let profile = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let result = profile.analyze(query).unwrap();
        let rows: Vec<_> = result
            .temporal_filters()
            .map(|(f, t)| (f.surface.as_str(), t.modifier.relation, t.duration_ms, t.end_inclusive))
            .collect();
        assert_eq!(rows, [(surface, relation, Some(3 * DAY), relation == Until)], "{language} {query}");
    }
}

/// Neither the window before a headed length, nor the bound after it, nor
/// the part of the length on the next line is lost or left in free text.
#[test]
fn a_headed_length_loses_nothing_around_it() {
    use QueryComparisonOp::{Eq, Gte, Lte};
    let hour = DAY / 24;
    check(
        "en",
        &[
            (
                "last 1.5 days and at least 3 hours",
                &["last 1.5 days|Range".to_owned(), length("at least 3 hours", "3 hours", Gte, 3 * hour)],
                "",
            ),
            (
                "no more than 2 days\nand 3 hours",
                &[length("no more than 2 days\nand 3 hours", "2 days\nand 3 hours", Lte, 51 * hour)],
                "",
            ),
            ("at most 2 days\n1 hour", &[length("at most 2 days\n1 hour", "2 days\n1 hour", Lte, 49 * hour)], ""),
        ],
    );
    check(
        "es",
        &[
            (
                "dentro de 1,5 días y no más de 3 horas",
                &["dentro de 1,5 días|Range".to_owned(), length("no más de 3 horas", "3 horas", Lte, 3 * hour)],
                "",
            ),
            (
                "no más de 2 días\ny 3 horas",
                &[length("no más de 2 días\ny 3 horas", "2 días\ny 3 horas", Lte, 51 * hour)],
                "",
            ),
            ("un mínimo de 2 horas siguientes", &["2 horas siguientes|Range".to_owned()], "un mínimo de"),
        ],
    );
    check(
        "nl",
        &[
            (
                "binnen 1,5 dag en minstens 3 uur",
                &["binnen 1,5 dag|Range".to_owned(), length("minstens 3 uur", "3 uur", Gte, 3 * hour)],
                "",
            ),
            (
                "niet meer dan anderhalve maand na vrijdag om 10 uur",
                &[
                    length("niet meer dan anderhalve maand", "anderhalve maand", Lte, 45 * DAY),
                    "na vrijdag om 10 uur|Gt".to_owned(),
                ],
                "",
            ),
            // A Dutch `niet` head stays on its line and is not left in the free text.
            (
                "niet meer dan 2 dagen\n1 uur",
                &[length("niet meer dan 2 dagen", "2 dagen", Lte, 48 * hour), length("1 uur", "1 uur", Eq, hour)],
                "",
            ),
            (
                "niet korter dan 2 dagen\nen 3 uur",
                &[length("niet korter dan 2 dagen", "2 dagen", Gte, 48 * hour), length("3 uur", "3 uur", Eq, 3 * hour)],
                "",
            ),
            (
                "hooguit 2 dagen\nen 3 uur",
                &[length("hooguit 2 dagen\nen 3 uur", "2 dagen\nen 3 uur", Lte, 51 * hour)],
                "",
            ),
            (
                "niet meer dan 3 uur vanaf morgenochtend",
                &[length("niet meer dan 3 uur", "3 uur", Lte, 3 * hour), "vanaf morgenochtend|Gte".to_owned()],
                "",
            ),
        ],
    );
}

/// The joined head belongs to one bound on the moved day. Check both
/// APIs, including the source spans after the accent and separator (#4923).
#[test]
fn joined_spanish_comparisons_bound_the_day_moved_from_today() {
    use QueryComparisonOp::{Gte, Lt};
    let day = Date::new(2026, 7, 14).unwrap();
    let at = |date| Some(turbo_query::DateTime::parse(date).unwrap().local_seconds());
    for lang in ["en", "es", "nl"] {
        let query =
            OnePassQueryAnalyzer::builder().with_default_language(lang).with_reference_date(day).build().unwrap();
        let profile =
            QueryAnalysisProfile::builder().with_default_language(lang).with_reference_date(day).build().unwrap();
        for first in [" ", "-", "\u{200b}", "\u{2060}", "\u{feff}", "–", "֊", "〰"] {
            for last in [" ", "-", "\u{200b}", "\u{2060}", "\u{feff}", "–", "֊", "〰"] {
                for (cue, length, op, start, end) in [
                    ("más", "3 días", Lt, None, at("2026-07-18T00:00")),
                    ("menos", "3 días", Gte, at("2026-07-17T00:00"), None),
                    ("MA\u{301}S", "tres días", Lt, None, at("2026-07-18T00:00")),
                    ("más", "una semana", Lt, None, at("2026-07-22T00:00")),
                    ("menos", "una semana", Gte, at("2026-07-21T00:00"), None),
                    ("más", "3 horas", QueryComparisonOp::Lte, None, at("2026-07-14T03:00")),
                    ("menos", "3 horas", Gte, at("2026-07-14T03:00"), None),
                ] {
                    let text = format!("no{first}{cue}{last}de {length} desde hoy");
                    let plan = query.analyze(&text).unwrap();
                    let [f] = plan.filters.as_slice() else { panic!("{lang} {text}: {:?}", plan.filters) };
                    let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{text}") };
                    assert_eq!((&f.surface, &text[f.span.range()]), (&text, text.as_str()), "{lang} {text}");
                    // Only a fully spaced "no menos de" keeps the negation in the value.
                    let value = if cue == "menos" && first == " " && last == " " {
                        &text
                    } else {
                        &text["no".len() + first.len()..]
                    };
                    assert_eq!(&text[f.value_span.range()], value, "{lang} {text}");
                    assert_eq!(
                        (f.comparison, t.start_epoch_seconds, t.end_epoch_seconds),
                        (op, start, end),
                        "{lang} {text}"
                    );
                    assert_eq!(plan.free_text, "", "{lang} {text}");
                    assert!(plan.residual_terms.is_empty(), "{lang} {text}: {:?}", plan.residual_terms);
                    let other = profile.analyze(&text).unwrap();
                    let [p] = other.filters.as_slice() else { panic!("{lang} {text}: {:?}", other.filters) };
                    let turbo_query::FilterKind::Temporal(v) = &p.kind else { panic!("{text}") };
                    assert_eq!((&p.surface, &text[p.span.range()]), (&text, text.as_str()), "{lang} {text}");
                    assert_eq!((v.start_epoch_seconds, v.end_epoch_seconds), (start, end), "{lang} {text}");
                    assert_eq!(other.free_text, "", "{lang} {text}");
                    assert!(other.residual_terms.is_empty(), "{lang} {text}: {:?}", other.residual_terms);
                    assert!(other.terms.iter().all(|t| t.covered_by_filter), "{lang} {text}");
                }
            }
        }
    }
}
