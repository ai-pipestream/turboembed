//! Spanish `entre el <día> y el <día> de <mes>` reads as `entre <día> y
//! <día> de <mes>` does: one range from the first day to the end of the
//! last day, with the whole phrase as the surface and nothing left in free
//! text, in every default profile.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn day(s: &str) -> i64 {
    DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each temporal filter as (surface, comparison, start, end), after
/// checking that no two filter spans overlap, with the free text.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    for (i, a) in plan.filters.iter().enumerate() {
        for b in &plan.filters[i + 1..] {
            assert!(a.span.end <= b.span.start || b.span.end <= a.span.start, "{query}: {a:?} overlaps {b:?}");
        }
    }
    let rows = plan
        .filters
        .iter()
        .map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
            (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

/// The reference is 2026-07-14. A yearless day range keeps the reference
/// year, as `entre 1 y 3 de julio` does.
#[test]
fn entre_el_a_day_and_a_day_of_a_month_is_one_range() {
    let cases = [
        ("entre el 1 y el 3 de julio", "entre el 1 y el 3 de julio", "", "2026-07-01", "2026-07-04"),
        ("entre el 1 y 3 de julio", "entre el 1 y 3 de julio", "", "2026-07-01", "2026-07-04"),
        ("entre 1 y el 3 de julio", "entre 1 y el 3 de julio", "", "2026-07-01", "2026-07-04"),
        ("Entre El 10 Y El 15 De Agosto", "Entre El 10 Y El 15 De Agosto", "", "2026-08-10", "2026-08-16"),
        ("entre el uno y el tres de julio", "entre el uno y el tres de julio", "", "2026-07-01", "2026-07-04"),
        ("informes entre el 1 y el 3 de julio", "entre el 1 y el 3 de julio", "informes", "2026-07-01", "2026-07-04"),
        (
            "entre el 1 y el treinta y uno de julio",
            "entre el 1 y el treinta y uno de julio",
            "",
            "2026-07-01",
            "2026-08-01",
        ),
        (
            "entre el treinta y uno y el treinta y uno de julio",
            "entre el treinta y uno y el treinta y uno de julio",
            "",
            "2026-07-31",
            "2026-08-01",
        ),
        ("entre el primero y el 3 de julio", "entre el primero y el 3 de julio", "", "2026-07-01", "2026-07-04"),
        ("entre el primero y el tres de julio", "entre el primero y el tres de julio", "", "2026-07-01", "2026-07-04"),
    ];
    let mut wrong = Vec::new();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, surface, free, start, end) in cases {
            let row = (surface.to_owned(), QueryComparisonOp::Range, Some(day(start)), Some(day(end)));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], free.to_owned()) {
                wrong.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: [{row:?}] free {free:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// `entre el` and `entre` give the same bounds.
#[test]
fn entre_el_reads_as_entre_does() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (with_article, bare) in [
            ("entre el 1 y el 3 de julio", "entre 1 y 3 de julio"),
            ("entre el 20 y el 25 de diciembre", "entre 20 y 25 de diciembre"),
        ] {
            let bounds = |query| {
                let (rows, free) = rows(&analyzer, query);
                (rows.into_iter().map(|r| (r.1, r.2, r.3)).collect::<Vec<_>>(), free)
            };
            assert_eq!(bounds(with_article), bounds(bare), "{language} {with_article:?}");
        }
    }
}

/// The single ordinal words the grammar reads as a day, with the day.
const ORDINALS: [(&str, u8); 26] = [
    ("primer", 1),
    ("primero", 1),
    ("segundo", 2),
    ("tercer", 3),
    ("tercero", 3),
    ("cuarto", 4),
    ("quinto", 5),
    ("sexto", 6),
    ("septimo", 7),
    ("séptimo", 7),
    ("setimo", 7),
    ("sétimo", 7),
    ("octavo", 8),
    ("noveno", 9),
    ("nono", 9),
    ("decimo", 10),
    ("décimo", 10),
    ("undecimo", 11),
    ("undécimo", 11),
    ("duodecimo", 12),
    ("duodécimo", 12),
    ("decimoctavo", 18),
    ("vigesimo", 20),
    ("vigésimo", 20),
    ("trigesimo", 30),
    ("trigésimo", 30),
];

/// An ordinal names the first day as a number does: `entre el cuarto y
/// el 31 de julio` is one range from the 4th, with nothing in free text.
#[test]
fn entre_el_takes_an_ordinal_first_day() {
    let mut wrong = Vec::new();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (ordinal, d) in ORDINALS {
            let query = format!("entre el {ordinal} y el 31 de julio");
            let row = (
                query.clone(),
                QueryComparisonOp::Range,
                Some(day(&format!("2026-07-{d:02}"))),
                Some(day("2026-08-01")),
            );
            let got = rows(&analyzer, &query);
            if got != (vec![row.clone()], String::new()) {
                wrong.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: [{row:?}]"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// `cuarto` and the apocopated `primer`/`tercer` in either day position,
/// capitalised, with a year, after another word, and before a spelled 31.
#[test]
fn entre_el_takes_cuarto_as_either_day() {
    let cases = [
        ("entre el cuarto y el 5 de julio", "entre el cuarto y el 5 de julio", "", "2026-07-04", "2026-07-06"),
        ("entre el 1 y el cuarto de julio", "entre el 1 y el cuarto de julio", "", "2026-07-01", "2026-07-05"),
        ("entre el 1 y el primer de julio", "entre el 1 y el primer de julio", "", "2026-07-01", "2026-07-02"),
        ("entre el 1 y el tercer de julio", "entre el 1 y el tercer de julio", "", "2026-07-01", "2026-07-04"),
        ("entre el cuarto y 5 de julio", "entre el cuarto y 5 de julio", "", "2026-07-04", "2026-07-06"),
        ("entre 1 y el cuarto de julio", "entre 1 y el cuarto de julio", "", "2026-07-01", "2026-07-05"),
        // The window stops at the spelled 31 and still finds its opener.
        (
            "entre el segundo y el treinta y uno de julio",
            "entre el segundo y el treinta y uno de julio",
            "",
            "2026-07-02",
            "2026-08-01",
        ),
        (
            "entre el cuarto y el treinta y uno de julio",
            "entre el cuarto y el treinta y uno de julio",
            "",
            "2026-07-04",
            "2026-08-01",
        ),
        ("Entre El Cuarto Y El 5 De Julio", "Entre El Cuarto Y El 5 De Julio", "", "2026-07-04", "2026-07-06"),
        (
            "entre el cuarto y el 5 de julio de 2025",
            "entre el cuarto y el 5 de julio de 2025",
            "",
            "2025-07-04",
            "2025-07-06",
        ),
        (
            "informes entre el 1 y el cuarto de julio",
            "entre el 1 y el cuarto de julio",
            "informes",
            "2026-07-01",
            "2026-07-05",
        ),
        (
            "reuniones entre el sexto y el 31 de julio",
            "entre el sexto y el 31 de julio",
            "reuniones",
            "2026-07-06",
            "2026-08-01",
        ),
    ];
    let mut wrong = Vec::new();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, surface, free, start, end) in cases {
            let row = (surface.to_owned(), QueryComparisonOp::Range, Some(day(start)), Some(day(end)));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], free.to_owned()) {
                wrong.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: [{row:?}] free {free:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// Every day form the grammar reads names either day of the range: the
/// apocopated `primer` and `tercer`, compound and glued ordinals, a
/// spelled 31 ending in `un` or `una`, and a dotted `1.º`.
const DAY_FORMS: [(&str, u8); 12] = [
    ("primer", 1),
    ("tercer", 3),
    ("décimo tercero", 13),
    ("decimo tercero", 13),
    ("vigésimo primero", 21),
    ("trigésimo primero", 31),
    ("vigesimoprimero", 21),
    ("vigésimoprimero", 21),
    ("decimotercero", 13),
    ("treinta y un", 31),
    ("treinta y una", 31),
    ("1.º", 1),
];

#[test]
fn entre_el_takes_every_day_form_as_either_day() {
    let mut wrong = Vec::new();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (form, d) in DAY_FORMS {
            let after = if d == 31 { "2026-08-01".to_owned() } else { format!("2026-07-{:02}", d + 1) };
            let cases = [
                (format!("entre el {form} y el 31 de julio"), format!("2026-07-{d:02}"), "2026-08-01".to_owned()),
                (format!("entre el 1 y el {form} de julio"), "2026-07-01".to_owned(), after),
            ];
            for (query, start, end) in cases {
                let row = (query.clone(), QueryComparisonOp::Range, Some(day(&start)), Some(day(&end)));
                let got = rows(&analyzer, &query);
                if got != (vec![row.clone()], String::new()) {
                    wrong.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: [{row:?}]"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// `treinta y uno` with no article after its `y` is one day, the 31st,
/// with or without `el` before it: never a range from the 30th to the
/// 1st of the same month a year on. The free text is the Spanish
/// profile's.
#[test]
fn a_spelled_thirty_one_after_entre_is_one_day() {
    let cases = [
        ("entre el treinta y uno de julio", "treinta y uno de julio", "", "2026-07-31", "2026-08-01"),
        ("entre treinta y uno de julio", "treinta y uno de julio", "", "2026-07-31", "2026-08-01"),
        ("entre el treinta y un de julio", "treinta y un de julio", "", "2026-07-31", "2026-08-01"),
        ("entre el treinta y una de julio", "treinta y una de julio", "", "2026-07-31", "2026-08-01"),
        ("entre treinta y una de julio", "treinta y una de julio", "", "2026-07-31", "2026-08-01"),
        ("entre el treinta y uno de agosto", "treinta y uno de agosto", "", "2026-08-31", "2026-09-01"),
        ("Entre El Treinta Y Uno De Julio", "Treinta Y Uno De Julio", "", "2026-07-31", "2026-08-01"),
        ("entre el treinta y uno de julio de 2025", "treinta y uno de julio de 2025", "", "2025-07-31", "2025-08-01"),
        ("reunión entre el treinta y uno de julio", "treinta y uno de julio", "reunión", "2026-07-31", "2026-08-01"),
        // The 30th and the 31st are still two days.
        (
            "entre el treinta y el treinta y uno de julio",
            "entre el treinta y el treinta y uno de julio",
            "",
            "2026-07-30",
            "2026-08-01",
        ),
        (
            "entre treinta y treinta y uno de julio",
            "entre treinta y treinta y uno de julio",
            "",
            "2026-07-30",
            "2026-08-01",
        ),
        (
            "entre treinta y uno y treinta y uno de julio",
            "entre treinta y uno y treinta y uno de julio",
            "",
            "2026-07-31",
            "2026-08-01",
        ),
    ];
    let mut wrong = Vec::new();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, surface, free, start, end) in cases {
            let row = (surface.to_owned(), QueryComparisonOp::Range, Some(day(start)), Some(day(end)));
            let (got, got_free) = rows(&analyzer, query);
            // Only the Spanish profile drops `entre el` from free text.
            if got != vec![row.clone()] || (language == "es" && got_free != free) {
                wrong.push(format!(
                    "{language} {query:?}\n  got:  {got:?} free {got_free:?}\n  want: [{row:?}] free {free:?}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// `treinta y dos` through `treinta y nueve` name no day, so `entre`
/// opens no range over them: the phrase reads as it does with no
/// `entre`. A digit 30 before `y uno`, or an article after the `y`, makes
/// no spelled number: those stay the two days `el 30 y el 1` are.
#[test]
fn entre_and_no_day_number_reads_as_the_words_alone() {
    let bounds = |analyzer: &OnePassQueryAnalyzer, query: &str| {
        let (rows, _) = rows(analyzer, query);
        rows.into_iter().map(|r| (r.1, r.2, r.3)).collect::<Vec<_>>()
    };
    let two_days = "entre el 30 y el 1 de julio";
    let mut pairs: Vec<(String, String)> =
        ["entre 30 y uno de julio", "entre el 30 y uno de julio", "entre treinta y el uno de julio"]
            .map(|q| (q.to_owned(), two_days.to_owned()))
            .into();
    for unit in ["dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"] {
        let alone = format!("treinta y {unit} de julio");
        pairs.push((format!("entre el {alone}"), alone.clone()));
        pairs.push((format!("entre {alone}"), alone));
    }
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (with_entre, twin) in &pairs {
            let got = bounds(&analyzer, with_entre);
            assert!(!got.is_empty(), "{language} {with_entre:?}");
            assert_eq!(got, bounds(&analyzer, twin), "{language} {with_entre:?}");
        }
    }
}

#[test]
fn day_one_aliases_work_with_an_article_on_either_endpoint() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for alias in ["un", "una"] {
            for article in ["el ", ""] {
                for (query, end) in [
                    (format!("entre el {alias} y {article}31 de julio"), "2026-08-01"),
                    (format!("entre {article}{alias} y el 31 de julio"), "2026-08-01"),
                    (format!("entre el 1 y {article}{alias} de julio"), "2026-07-02"),
                ] {
                    let expected =
                        vec![(query.clone(), QueryComparisonOp::Range, Some(day("2026-07-01")), Some(day(end)))];
                    assert_eq!(rows(&analyzer, &query), (expected, String::new()), "{language}: {query}");
                }
            }
        }
    }
}

/// A yearless February 29 pairs with February 28 of the next year
/// (docs/grammar.md). That pairing is no descent, so an article or a
/// spelled day keeps the bare form's range and its whole surface.
#[test]
fn a_february_29_pair_reads_the_same_leap_range_in_every_form() {
    let bare = "entre 29 y 28 de febrero";
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        let want = |query: &str| {
            let row = (query.to_owned(), QueryComparisonOp::Range, Some(day("2028-02-29")), Some(day("2029-03-01")));
            (vec![row], String::new())
        };
        assert_eq!(rows(&analyzer, bare), want(bare), "{language}");
        for query in [
            "entre el 29 y el 28 de febrero",
            "entre el 29 y 28 de febrero",
            "entre 29 y el 28 de febrero",
            "entre veintinueve y veintiocho de febrero",
            "entre el veintinueve y el veintiocho de febrero",
        ] {
            assert_eq!(rows(&analyzer, query), want(query), "{language} {query}");
        }
    }
}

/// With a year the February 29 pair is an inverted range, refused whole
/// in its bare form. With an article the last day keeps its own reading
/// and takes the year: one filter, never a yearless leap range beside a
/// separate year. A year with no February 29 has no pairing at all.
#[test]
fn a_february_29_pair_with_a_year_keeps_the_year_on_one_date() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for year in [" de 2032", " 2032", " del 2032", ", 2032", ", de 2032", ", del 2032", " del 32"] {
            for days in ["entre 29 y 28", "entre veintinueve y veintiocho"] {
                let query = format!("{days} de febrero{year}");
                assert_eq!(rows(&analyzer, &query).0, Vec::new(), "{language} {query}");
            }
            for days in ["entre el 29 y el 28", "entre el 29 y 28", "entre 29 y el 28"] {
                let query = format!("{days} de febrero{year}");
                let row = (
                    format!("28 de febrero{year}"),
                    QueryComparisonOp::Range,
                    Some(day("2032-02-28")),
                    Some(day("2032-02-29")),
                );
                assert_eq!(rows(&analyzer, &query).0, vec![row], "{language} {query}");
            }
        }
        // The month takes `, de <year>` as the day does.
        let month =
            ("febrero, de 2032".to_owned(), QueryComparisonOp::Range, Some(day("2032-02-01")), Some(day("2032-03-01")));
        assert_eq!(rows(&analyzer, "febrero, de 2032").0, vec![month], "{language}");
        for (days, last) in
            [("entre 29 y 28", "28"), ("entre el 29 y el 28", "28"), ("entre veintinueve y veintiocho", "veintiocho")]
        {
            let query = format!("{days} de febrero de 2026");
            let row = (
                format!("{last} de febrero de 2026"),
                QueryComparisonOp::Range,
                Some(day("2026-02-28")),
                Some(day("2026-03-01")),
            );
            assert_eq!(rows(&analyzer, &query).0, vec![row], "{language} {query}");
        }
    }
}

/// A number the month does not take as its year leaves the yearless leap
/// range whole, beside its own filter.
#[test]
fn a_february_29_pair_keeps_its_range_beside_a_quantity_or_a_clock() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for days in ["entre el 29 y el 28", "entre 29 y el 28", "entre 29 y 28"] {
            let range = format!("{days} de febrero");
            for (tail, other) in [(" 10 kg", "10 kg"), (" 12:30", "12:30"), (" a las 12:30", "12:30")] {
                let query = format!("{range}{tail}");
                let surfaces: Vec<_> =
                    analyzer.analyze(&query).unwrap().filters.into_iter().map(|f| f.surface).collect();
                assert_eq!(surfaces, [range.as_str(), other], "{language} {query}");
            }
        }
    }
}

/// `uno` after `y` falls back before `del` as before `de`: the phrase
/// reads as its article twin does.
#[test]
fn a_trailing_uno_before_del_reads_as_its_article_twin() {
    let bounds = |rows: Vec<Row>| rows.into_iter().map(|r| (r.1, r.2, r.3)).collect::<Vec<_>>();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        let twin = bounds(rows(&analyzer, "entre el 30 y el 1 del próximo mes").0);
        assert!(!twin.is_empty(), "{language}");
        assert_eq!(bounds(rows(&analyzer, "entre 30 y uno del próximo mes").0), twin, "{language}");
    }
}
