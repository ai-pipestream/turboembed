//! A fraction of a length whose unit one language shares with another
//! (`week` is English and Dutch) moving a day no grammar reads (`1,5 week
//! na vandaag` in the English profile) is refused as a whole: the length
//! is not read apart from the day it moves. A grammar that reads the day
//! moves it by the length's exact hours, as `1.5 weeks after today` is
//! 12:00 on 2026-07-24. A length moving a word that is no day, a whole
//! length, and a comparison the grammar reads exactly are unchanged.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each filter of `query` as its surface, comparison and bounds, with
/// the free text left over.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

const LANGUAGES: [&str; 3] = ["en", "es", "nl"];

/// Each query has no filter in a profile with no grammar for its day, and
/// its free text keeps the length and the day it moves. The Dutch profile
/// reads the Dutch days and every profile reads `today`: there a day or
/// week fraction moves the day by its exact hours, to the hour it lands
/// on, and a month fraction still reads nothing.
#[test]
fn a_shared_unit_length_moving_an_unread_day_is_refused() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, length, day, moved) in [
            ("1,5 week na vandaag", "1,5", "vandaag", Some("2026-07-24T12:00")),
            ("1,5 WEEK NA VANDAAG", "1,5", "VANDAAG", Some("2026-07-24T12:00")),
            ("1,5 week  na vandaag", "1,5", "vandaag", Some("2026-07-24T12:00")),
            ("1,5 week\nna vandaag", "1,5", "vandaag", Some("2026-07-24T12:00")),
            ("1.5 week na vandaag", "1.5", "vandaag", Some("2026-07-24T12:00")),
            ("1,5 week voor vandaag", "1,5", "vandaag", Some("2026-07-03T12:00")),
            ("1,5 week na morgen", "1,5", "morgen", Some("2026-07-25T12:00")),
            ("1,5 week vanaf vandaag", "1,5", "vandaag", Some("2026-07-24T12:00")),
            ("1,5 weken na vandaag", "1,5", "vandaag", Some("2026-07-24T12:00")),
            ("1,5 maand na vandaag", "1,5", "vandaag", None),
            ("1,5 dag na vandaag", "1,5", "vandaag", Some("2026-07-15T12:00")),
            ("1.5 weeks after today", "1.5", "today", Some("2026-07-24T12:00")),
        ] {
            let (got, free) = rows(&analyzer, query);
            let moved = moved.filter(|_| language == "nl" || day == "today");
            let ok = match moved {
                Some(at) => {
                    let hour = (query.to_owned(), QueryComparisonOp::Range, Some(local(at)), Some(local(at) + 3600));
                    got == [hour] && free.is_empty()
                }
                None => got.is_empty() && free.contains(length) && free.contains(day),
            };
            if !ok {
                failures.push(format!("{language} {query:?}: got {got:?}, free {free:?}; want {moved:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A comparison before the length is refused with it in a profile with
/// no Dutch grammar, and read exactly by the Dutch one: `minder dan 1,5
/// week na vandaag` is today from 00:00 to 2026-07-24 at 12:00, 252
/// hours, as `less than 1.5 weeks after today` is.
#[test]
fn a_comparison_before_the_length_is_read_whole_or_refused_whole() {
    let mut failures = Vec::new();
    let query = "minder dan 1,5 week na vandaag";
    let exact =
        (query.to_owned(), QueryComparisonOp::Range, Some(local("2026-07-14T00:00")), Some(local("2026-07-24T12:00")));
    for (language, want) in [("en", vec![]), ("es", vec![]), ("nl", vec![exact])] {
        let (got, free) = rows(&analyzer(language), query);
        let whole = if want.is_empty() { free.contains("1,5") && free.contains("vandaag") } else { free.is_empty() };
        if got != want || !whole {
            failures.push(format!("{language} {query:?}: got {got:?}, free {free:?}; want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A length alone, one moving a word that is no day, and a whole length
/// read as before.
#[test]
fn a_length_moving_no_unread_day_is_unchanged() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, want) in [
            ("1,5 week", vec![("1,5 week", None, None)]),
            ("1.5 weeks after the meeting", vec![("1.5 weeks", None, None)]),
            ("1,5 week na de vergadering", vec![("1,5 week", None, None)]),
        ] {
            let (got, _) = rows(&analyzer, query);
            let got = got.iter().map(|(s, _, a, b)| (s.as_str(), *a, *b)).collect::<Vec<_>>();
            if got != want {
                failures.push(format!("{language} {query:?}: got {got:?}; want {want:?}"));
            }
        }
        let (got, _) = rows(&analyzer, "1 week na vandaag");
        let want = if language == "nl" {
            vec![(
                "1 week na vandaag".to_owned(),
                QueryComparisonOp::Range,
                Some(local("2026-07-21T00:00")),
                Some(local("2026-07-22T00:00")),
            )]
        } else {
            vec![("1 week".to_owned(), QueryComparisonOp::Eq, None, None)]
        };
        if got != want {
            failures.push(format!("{language} \"1 week na vandaag\": got {got:?}; want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn check_surfaces(language: &str, cases: &[(&str, &[&str])]) {
    let one = analyzer(language);
    let profile = turbo_query::QueryAnalysisProfile::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let mut failures = Vec::new();
    for &(query, expected) in cases {
        let plan = one.analyze(query).unwrap();
        let got = plan.filters.iter().map(|f| f.surface.as_str()).collect::<Vec<_>>();
        let analysis = profile.analyze(query).unwrap();
        let raw = analysis.filters.iter().map(|f| f.surface.as_str()).collect::<Vec<_>>();
        if got != expected || raw != expected {
            failures.push(format!("{language} {query}: one pass {got:?}, profile {raw:?}, expected {expected:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn an_unread_period_keeps_the_duration_but_a_day_does_not() {
    for language in ["en", "es"] {
        check_surfaces(
            language,
            &[
                ("1,5 week na volgende maand", &["1,5 week"]),
                ("1,5 week na volgend jaar", &["1,5 week"]),
                ("1,5 week na volgende week", &["1,5 week"]),
                ("1,5 week na deze week", &["1,5 week"]),
                ("1,5 week na volgend kwartaal", &["1,5 week"]),
                ("1,5 week na januari", &["1,5 week"]),
                ("1,5 week na lente", &["1,5 week"]),
                ("1,5 week na zomer", &["1,5 week"]),
                ("1,5 week na volgende maandag", &[]),
                ("1,5 week na volgende dag", &[]),
            ],
        );
    }
}

#[test]
fn inline_separators_keep_the_day_with_its_length() {
    for language in LANGUAGES {
        check_surfaces(
            language,
            &[
                ("1,5 week\u{a0}na vandaag", if language == "nl" { &["1,5 week\u{a0}na vandaag"] } else { &[] }),
                ("1.5 weeks, after vandaag", &[]),
                ("1.5 weeks - after vandaag", &[]),
                ("1.5 weeks \u{2013} after vandaag", &[]),
            ],
        );
    }
}

#[test]
fn the_duration_survives_a_sentence_break() {
    let query = "1.5 weeks. after vandaag";
    for language in ["en", "es"] {
        check_surfaces(language, &[(query, &["1.5 weeks"])]);
    }
    // Dutch can also read the date in the second sentence.
    let plan = analyzer("nl").analyze(query).unwrap();
    assert_eq!(plan.filters.iter().map(|f| f.surface.as_str()).collect::<Vec<_>>(), ["1.5 weeks", "after vandaag"]);
}

#[test]
fn a_decimal_with_only_zeroes_after_the_mark_is_whole() {
    for language in ["en", "es"] {
        check_surfaces(
            language,
            &[
                ("1,0 week na vandaag", &["1,0 week"]),
                ("2,0 week na vandaag", &["2,0 week"]),
                ("1.0 weeks after vandaag", &["1.0 weeks"]),
                ("1,05 week na vandaag", &[]),
            ],
        );
    }
}

#[test]
fn a_clock_keeps_its_filter_without_a_quantity_for_the_length() {
    for language in ["en", "es"] {
        check_surfaces(language, &[("1,5 week na vandaag 3pm", &["3pm"]), ("1,5 weken na vandaag 3pm", &["3pm"])]);
    }
    // The Dutch profile reads the day, so the length moves it.
    check_surfaces(
        "nl",
        &[
            ("1,5 week na vandaag 3pm", &["1,5 week na vandaag", "3pm"]),
            ("1,5 weken na vandaag 3pm", &["1,5 weken na vandaag", "3pm"]),
        ],
    );
}

#[test]
fn the_day_in_a_new_sentence_keeps_the_prior_duration() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        // One line break joins as a space does (`moved_day_line_break`).
        for separator in [". ", "! ", "? ", "\n\n", "\u{2029}"] {
            let query = format!("We liggen 1,5 week voor{separator}Morgen beginnen we.");
            let plan = analyzer.analyze(&query).unwrap();
            let duration = plan.filters.first().unwrap_or_else(|| panic!("{language} {query:?}"));
            assert_eq!(duration.surface, "1,5 week", "{language} {query:?}");
            assert_eq!(duration.comparison, QueryComparisonOp::Eq);
            let StructuredFilterPayload::Temporal(t) = &duration.payload else { panic!("{language} {query:?}") };
            assert_eq!(t.duration_ms, Some(907_200_000));
        }
    }
    for language in ["en", "es"] {
        check_surfaces(
            language,
            &[
                ("1,5 week na, vandaag", &[]),
                ("1,5 week na - vandaag", &[]),
                ("1,5 week na de. Maandag", &["1,5 week"]),
            ],
        );
    }
}

#[test]
fn grouping_in_the_integer_part_keeps_the_fraction() {
    check_surfaces(
        "en",
        &[
            ("1,000.5 days after today", &["1,000.5 days after today"]),
            ("1000.5 days after today", &["1000.5 days after today"]),
            ("1,000.0 week na vandaag", &["1,000.0 week"]),
            ("1,0 week na vandaag", &["1,0 week"]),
        ],
    );
    check_surfaces(
        "nl",
        &[
            ("1.000,5 week na vandaag", &["1.000,5 week na vandaag"]),
            ("1000,5 week na vandaag", &["1000,5 week na vandaag"]),
        ],
    );
}

#[test]
fn an_unread_day_also_refuses_the_first_part_of_a_joined_length() {
    for language in LANGUAGES {
        check_surfaces(
            language,
            &[
                ("2 días y 1,5 meses después de hoy", &[]),
                ("2 días y 1 1/2 meses después de hoy", &[]),
                ("2 días y 1/2 meses después de hoy", &[]),
                ("2 dagen en ½ maand na vandaag", &[]),
                ("2 días y 1 mes y 1,5 años después de hoy", &[]),
                ("2 dagen en 1,5 maand na vandaag", &[]),
                ("2 días. Y 1,5 meses después de hoy", &["2 días"]),
                ("2 días y. 1,5 meses después de hoy", &["2 días"]),
                ("2 días 1,5 meses después de hoy", &["2 días"]),
                ("2 días y 1,5 meses después de la reunión", &["2 días", "1,5 meses"]),
            ],
        );
    }
    check_surfaces(
        "nl",
        &[
            ("2 dagen. En 1,5 maand na vandaag", &["2 dagen"]),
            ("2 dagen en 1,5 maand na de vergadering", &["2 dagen", "1,5 maand"]),
        ],
    );
}

#[test]
fn a_later_conjunction_cannot_join_two_sentences() {
    let one = analyzer("es");
    for query in ["2 días y 1 mes. Y 1,5 años después de hoy", "2 días y 1 mes! Y 1,5 años después de hoy"] {
        let plan = one.analyze(query).unwrap();
        let actual = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}") };
                (f.surface.as_str(), f.comparison, t.duration_ms)
            })
            .collect::<Vec<_>>();
        assert_eq!(
            actual,
            [
                ("2 días", QueryComparisonOp::Eq, Some(172_800_000)),
                ("1 mes", QueryComparisonOp::Eq, Some(2_592_000_000))
            ],
            "{query}"
        );
        check_surfaces("es", &[(query, &["2 días", "1 mes"])]);
    }
    check_surfaces(
        "es",
        &[
            ("2 días y 1 mes y 1,5 años después de hoy", &[]),
            ("2 días y 1 mes y 1,5 años después de hoy 3pm", &["3pm"]),
        ],
    );
}

#[test]
fn a_slash_date_counts_as_an_amount_only_when_it_moves_the_unread_day() {
    for language in LANGUAGES {
        check_surfaces(
            language,
            &[
                ("1/2 meses después de hoy", &[]),
                ("3/4 meses antes de hoy", &[]),
                ("1/2 maand na vandaag", &[]),
                ("1/2", &["1/2"]),
                ("1/2 1,5 meses después de hoy", &["1/2"]),
                ("1/2/2026 meses después de hoy", &["1/2/2026"]),
            ],
        );
    }
    check_surfaces("es", &[("1/2. Meses después de hoy", &["1/2", "después de hoy"])]);
}

/// A written plain amount in an earlier part refuses like its digit
/// twin: `one month and one and a half days` is no duration when the
/// day is unread, and the shared walk heals the readable path too.
#[test]
fn a_written_plain_amount_in_an_earlier_part_refuses_like_its_digit_twin() {
    for language in LANGUAGES {
        check_surfaces(
            language,
            &[
                ("one month and one and a half days na vandaag", &[]),
                ("un mes y 1,5 días na vandaag", &[]),
                ("dos meses y 1,5 días na vandaag", &[]),
                ("one month and 1.5 days after today", &[]),
            ],
        );
    }
}

#[test]
fn the_first_part_of_a_joined_length_can_end_in_a_half() {
    for language in LANGUAGES {
        check_surfaces(
            language,
            &[
                ("2 días y medio y 1,5 meses después de hoy", &[]),
                ("2 días y medio y 1,5 meses después de 2026-07-01", &[]),
                ("2 días y medio y 1,5 meses después de hoy 3pm", &["3pm"]),
                ("2 días y medio. Y 1,5 meses después de hoy", &["2 días y medio"]),
                ("2 días y medio y 1,5 meses después de la reunión", &["2 días y medio", "1,5 meses"]),
                ("2 days and a half and 1.5 months after today", &[]),
                ("2 dagen en een half en 1,5 maand na vandaag", &[]),
            ],
        );
    }
}

/// A fortnight and a quincena are two weeks, so a whole number of their
/// halves is whole weeks: `1.5 fortnights after today` is the day three
/// weeks after today. Before a day no grammar reads, such a length is a
/// length like `3 weeks`, which keeps its duration, in each spelling of
/// the half.
#[test]
fn halves_of_a_two_week_unit_are_whole_weeks() {
    const WEEK_MS: i64 = 7 * 24 * 3_600_000;
    let cases = [
        ("1.5 fortnights na vandaag", "1.5 fortnights", 3),
        ("0.5 fortnights na vandaag", "0.5 fortnights", 1),
        ("2.50 fortnights na vandaag", "2.50 fortnights", 5),
        ("1 1/2 fortnights na vandaag", "1 1/2 fortnights", 3),
        ("3/2 fortnights na vandaag", "3/2 fortnights", 3),
        ("2/4 fortnights na vandaag", "2/4 fortnights", 1),
        ("½ fortnights na vandaag", "½ fortnights", 1),
        ("1½ fortnights na vandaag", "1½ fortnights", 3),
        ("1 and a half fortnights na vandaag", "1 and a half fortnights", 3),
        ("1 fortnight and a half na vandaag", "1 fortnight and a half", 3),
        ("1.5 fortnights and a half na vandaag", "1.5 fortnights and a half", 4),
        ("1.5 fortnights voor vandaag", "1.5 fortnights", 3),
        ("1,5 quincenas na vandaag", "1,5 quincenas", 3),
        ("1 y media quincenas na vandaag", "1 y media quincenas", 3),
        ("1 quincena y media na vandaag", "1 quincena y media", 3),
    ];
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, surface, weeks) in cases {
            let plan = analyzer.analyze(query).unwrap();
            let got = plan
                .filters
                .iter()
                .map(|f| match &f.payload {
                    StructuredFilterPayload::Temporal(t) => (f.surface.as_str(), f.comparison, t.duration_ms),
                    _ => (f.surface.as_str(), f.comparison, None),
                })
                .collect::<Vec<_>>();
            if got != [(surface, QueryComparisonOp::Eq, Some(weeks * WEEK_MS))] {
                failures.push(format!("{language} {query:?}: got {got:?}; want {surface:?} as {weeks} weeks"));
            }
        }
        // The profile analyzer keeps the same filter.
        let surfaces = cases.map(|(_, surface, _)| [surface]);
        let both = cases.iter().zip(&surfaces).map(|(case, s)| (case.0, s.as_slice())).collect::<Vec<_>>();
        check_surfaces(language, &both);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    // Dutch reads the day too, as it does after `2 fortnights`.
    check_surfaces(
        "nl",
        &[
            ("2 fortnights na vandaag", &["2 fortnights", "na vandaag"]),
            ("1.5 fortnights na vandaag", &["1.5 fortnights", "na vandaag"]),
            ("1,5 quincenas na vandaag", &["1,5 quincenas", "na vandaag"]),
        ],
    );
}

/// An amount whose double is no whole number is a fraction of a week
/// (`1.25 fortnights` is two and a half weeks): before a day no grammar
/// reads the length has no filter, and `1.25 fortnights after today`
/// moves today by its exact hours, as `1.5 weeks after today` does.
#[test]
fn other_fractions_of_a_two_week_unit_are_still_refused() {
    for language in LANGUAGES {
        check_surfaces(
            language,
            &[
                ("1.25 fortnights na vandaag", &[]),
                ("1.75 fortnights na vandaag", &[]),
                ("1.05 fortnights na vandaag", &[]),
                ("1/3 fortnights na vandaag", &[]),
                ("1 1/4 fortnights na vandaag", &[]),
                ("¼ fortnights na vandaag", &[]),
                ("¾ fortnights na vandaag", &[]),
                ("1.25 fortnights and a half na vandaag", &[]),
                ("1,25 quincenas na vandaag", &[]),
                ("1.5 weeks na vandaag", &[]),
                ("1.5 months na vandaag", &[]),
                ("2 fortnights and 1.5 days na vandaag", &[]),
            ],
        );
    }
    for language in ["en", "es"] {
        check_surfaces(
            language,
            &[
                ("1.25 fortnights after today", &["1.25 fortnights after today"]),
                ("1,25 quincenas después de hoy", &["1,25 quincenas después de hoy"]),
            ],
        );
    }
}

/// The half after a unit adds to the whole count before it, in every
/// spelling: `1/4 fortnights and a half` is three quarters of a
/// fortnight, as `1.5 weeks` is, and no whole number of weeks, while
/// `1/2 fortnights and a half` is two weeks. A slash or vulgar count
/// starts at its numerator or symbol, so a refused span holds the
/// whole amount and a date read from it alone.
#[test]
fn a_halved_slash_or_vulgar_count_reads_its_true_total() {
    for language in LANGUAGES {
        check_surfaces(
            language,
            &[
                ("1/4 fortnights and a half na vandaag", &[]),
                ("1/3 fortnights and a half na vandaag", &[]),
                ("2/3 fortnights and a half na vandaag", &[]),
                ("1 1/3 fortnights and a half na vandaag", &[]),
                ("1 1/4 fortnights and a half na vandaag", &[]),
                ("¼ fortnights and a half na vandaag", &[]),
                ("¾ fortnights and a half na vandaag", &[]),
                ("1¼ fortnights and a half na vandaag", &[]),
                ("1 ¼ fortnights and a half na vandaag", &[]),
                ("1/4 quincenas y media na vandaag", &[]),
                ("1/4 months and a half na vandaag", &[]),
            ],
        );
    }
    let kept = [
        "1/2 fortnights and a half",
        "2/4 fortnights and a half",
        "3/2 fortnights and a half",
        "½ fortnights and a half",
        "1½ fortnights and a half",
        "1 ½ fortnights and a half",
        "1 1/2 fortnights and a half",
    ];
    for language in ["en", "es"] {
        let cases = kept.map(|s| (format!("{s} na vandaag"), s));
        let both = cases.iter().map(|(q, s)| (q.as_str(), std::slice::from_ref(s))).collect::<Vec<_>>();
        check_surfaces(language, &both);
    }
    check_surfaces(
        "nl",
        &[
            ("1/2 fortnights and a half na vandaag", &["1/2 fortnights and a half", "na vandaag"]),
            ("½ fortnights and a half na vandaag", &["½ fortnights and a half", "na vandaag"]),
            ("1 1/2 fortnights and a half na vandaag", &["1 1/2 fortnights and a half", "na vandaag"]),
        ],
    );
    for language in ["en", "es"] {
        check_surfaces(
            language,
            &[
                ("1/3 fortnights and a half after today", &[]),
                ("1/3 months and a half after today", &[]),
                ("1 1/3 fortnights and a half after today", &[]),
                ("1/4 months and a half after today", &[]),
            ],
        );
    }
}

/// A halved fortnight count moves a readable day as its twin in weeks
/// does: `1/2 fortnights and a half after today` as `2 weeks after
/// today`, and `1/4 fortnights and a half after today` by the exact
/// hours of `1.5 weeks after today`.
#[test]
fn a_halved_fortnight_count_moves_a_day_as_its_week_twin() {
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, twin) in [
            ("1/2 fortnights and a half after today", "2 weeks after today"),
            ("1/4 fortnights and a half after today", "1.5 weeks after today"),
        ] {
            let (got, got_free) = rows(&analyzer, query);
            let (want, _) = rows(&analyzer, twin);
            let bounds = |rows: &[Row]| rows.iter().map(|r| (r.1, r.2, r.3)).collect::<Vec<_>>();
            assert_eq!(bounds(&got), bounds(&want), "{language} {query:?} vs {twin:?}: {got:?}");
            assert_eq!(got.len(), 1, "{language} {query:?}: {got:?}");
            assert_eq!(got[0].0, query, "{language} {query:?}");
            assert!(got_free.is_empty(), "{language} {query:?}: free {got_free:?}");
        }
    }
}
