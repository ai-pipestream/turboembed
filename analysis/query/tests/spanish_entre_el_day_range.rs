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
const ORDINALS: [(&str, u8); 24] = [
    ("primero", 1),
    ("segundo", 2),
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

/// `cuarto` as either day, capitalised, with a year, and after another
/// word; an ordinal before a spelled 31.
#[test]
fn entre_el_takes_cuarto_as_either_day() {
    let cases = [
        ("entre el cuarto y el 5 de julio", "entre el cuarto y el 5 de julio", "", "2026-07-04", "2026-07-06"),
        ("entre el 1 y el cuarto de julio", "entre el 1 y el cuarto de julio", "", "2026-07-01", "2026-07-05"),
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
