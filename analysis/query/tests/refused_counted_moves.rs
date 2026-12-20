//! A counted move by a length with no exact span (`1.5 to 3 months from
//! today`) is refused as a whole, as a single move by such a length is
//! (`1.5 months after today`): no filter reads the upper count alone, and
//! the phrase stays free text. The refused lengths are a fraction of a
//! month, a year, a quarter, a weekend or a working day, and days that
//! come to no whole second. A counted move the grammar reads exactly
//! keeps its window.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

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

#[test]
fn a_refused_counted_move_leaves_the_whole_phrase_as_free_text() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        // The query, then words its free text keeps: both counts with the
        // unit, and the day the move is from.
        for (query, kept) in [
            ("1.5 to 3 months from today", ["1.5", "3 months", "today"]),
            ("1.5 to 3 months after today", ["1.5", "3 months", "today"]),
            ("1.5 to 3 months before today", ["1.5", "3 months", "today"]),
            ("1.5 to 3 months from now", ["1.5", "3 months", "now"]),
            ("1.5 to 3 months ago", ["1.5", "3 months", ""]),
            ("1.5 until 3 months from today", ["1.5", "3 months", "today"]),
            ("1.5 ~ 3 months from today", ["1.5", "3 months", "today"]),
            ("1.5 \u{2013} 3 months from today", ["1.5", "3 months", "today"]),
            ("1.5 to 3 quarters from today", ["1.5", "3 quarters", "today"]),
            ("0.001 to 3 nights from today", ["0.001", "3 nights", "today"]),
            ("between 1.5 and 3 months from today", ["1.5", "3 months", "today"]),
            ("from 1.5 to 3 months from today", ["1.5", "3 months", "today"]),
            ("3 to 4.5 months from today", ["3", "4.5 months", "today"]),
            ("1.5 to 3 years from today", ["1.5", "3 years", "today"]),
            ("1.5 to 3 weekends from today", ["1.5", "3 weekends", "today"]),
            ("1.5 to 3 working days from today", ["1.5", "3 working days", "today"]),
            ("1.5 to 3 business days after today", ["1.5", "3 business days", "today"]),
            ("0.001 to 3 days from today", ["0.001", "3 days", "today"]),
            ("1.5 TO 3 MONTHS FROM TODAY", ["1.5", "3 MONTHS", "TODAY"]),
            ("1.5-3 months from today", ["1.5", "3 months", "today"]),
            ("1.5 to 3 months\nfrom today", ["1.5", "3 months", "today"]),
            ("sales 1.5 to 3 months from today", ["sales", "3 months", "today"]),
            ("de 1,5 a 3 meses después de hoy", ["1,5", "3 meses", "hoy"]),
            ("1,5 a 3 meses antes de hoy", ["1,5", "3 meses", "hoy"]),
            ("entre 1,5 y 3 meses después de hoy", ["1,5", "3 meses", "hoy"]),
            ("de 1,5 a 3 meses a partir de hoy", ["1,5", "3 meses", "hoy"]),
            ("de 1,5 a 3 meses desde ahora", ["1,5", "3 meses", "ahora"]),
            ("de 1,5 a 3 meses a partir de ahora", ["1,5", "3 meses", "ahora"]),
            ("de 1,5 a 3 meses después de ahora", ["1,5", "3 meses", "ahora"]),
            ("hace de 1,5 a 3 meses", ["1,5", "3 meses", ""]),
            ("1,5 tot 3 maanden geleden", ["1,5", "3 maanden", "geleden"]),
            ("1,5 tot en met 3 maanden geleden", ["1,5", "3 maanden", "geleden"]),
            ("1,5 t/m 3 maanden geleden", ["1,5", "3 maanden", "geleden"]),
            ("1,5 t / m 3 maanden geleden", ["1,5", "3 maanden", "geleden"]),
            ("1,5 tot 3 maanden gerekend vanaf vandaag", ["1,5", "3 maanden", "vandaag"]),
            ("tussen 1,5 en 3 maanden gerekend vanaf vandaag", ["1,5", "3 maanden", "vandaag"]),
            ("1,5 tot 3 maanden vanaf nu", ["1,5", "3 maanden", ""]),
            ("1,5 tot 3 maanden na nu", ["1,5", "3 maanden", ""]),
            ("1,5 tot 3 maanden gerekend vanaf nu", ["1,5", "3 maanden", ""]),
            ("tussen 1,5 en 3 maanden geleden", ["1,5", "3 maanden", "geleden"]),
            ("1,5 tot 3 werkdagen geleden", ["1,5", "3 werkdagen", "geleden"]),
            ("1,5 tot 3 kwartalen geleden", ["1,5", "3 kwartalen", "geleden"]),
        ] {
            let (filters, free) = rows(&analyzer, query);
            if !filters.is_empty() || !kept.iter().all(|w| free.contains(w)) {
                failures.push(format!(
                    "{language} {query:?}: got {filters:?}, free {free:?}; want no filter, free text with {kept:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn an_exact_counted_move_keeps_its_window() {
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, start, end) in [
            ("1.5 to 3 days from today", "2026-07-15T12:00", "2026-07-18T00:00"),
            ("1.5 to 3 hours from today", "2026-07-14T01:30", "2026-07-14T04:00"),
            ("3 to 5 months from today", "2026-10-14T00:00", "2026-12-15T00:00"),
            ("1.0 to 3 months from today", "2026-08-14T00:00", "2026-10-15T00:00"),
            ("1.5 to 3 weeks from today", "2026-07-24T12:00", "2026-08-05T00:00"),
            ("1.5 to 3 nights from today", "2026-07-15T12:00", "2026-07-18T00:00"),
            ("1.5 to 3 fortnights from today", "2026-08-04T00:00", "2026-08-26T00:00"),
            ("1.5-3 days from today", "2026-07-15T12:00", "2026-07-18T00:00"),
            ("1.5 until 3 days from today", "2026-07-15T12:00", "2026-07-18T00:00"),
            ("1.5 till 3 days from today", "2026-07-15T12:00", "2026-07-18T00:00"),
            ("1.5 \u{2013} 3 days from today", "2026-07-15T12:00", "2026-07-18T00:00"),
            ("1.5 ~ 3 days from today", "2026-07-15T12:00", "2026-07-18T00:00"),
            ("1,000.0 to 2,000 months from today", "2109-11-14T00:00", "2193-03-15T00:00"),
            ("1,234.5 to 2,000 days from today", "2029-11-29T12:00", "2032-01-05T00:00"),
            ("de 1,5 a 3 días después de hoy", "2026-07-15T12:00", "2026-07-18T00:00"),
        ] {
            let want = vec![(query.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)))];
            assert_eq!(rows(&analyzer, query), (want, String::new()), "{language} {query}");
        }
    }
    let nl = analyzer("nl");
    for (query, start, end) in [
        ("1,5 tot 3 dagen na vandaag", "2026-07-15T12:00", "2026-07-18T00:00"),
        ("1,5 tot en met 3 dagen geleden", "2026-07-11T00:00", "2026-07-12T13:00"),
        ("1,5 t/m 3 dagen geleden", "2026-07-11T00:00", "2026-07-12T13:00"),
        ("1,5 tot 3 dagen gerekend vanaf vandaag", "2026-07-15T12:00", "2026-07-18T00:00"),
    ] {
        let want = vec![(query.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)))];
        assert_eq!(rows(&nl, query), (want, String::new()), "nl {query}");
    }
}

/// A counted length before a relation that moves no day (`from boston`)
/// is no refused move: the place after it and the month keep their
/// filters.
#[test]
fn a_counted_length_before_a_place_keeps_the_place() {
    let (rows, _) = rows(&analyzer("en"), "1.5 to 3 months from boston in july");
    let surfaces: Vec<&str> = rows.iter().map(|r| r.0.as_str()).collect();
    assert!(surfaces.iter().any(|s| s.starts_with("boston")), "{rows:?}");
    assert!(surfaces.contains(&"in july"), "{rows:?}");
}

/// A counted length before a clock time is no moved day: the clock
/// reading stands, and a counted range of clock times reads as one
/// window.
#[test]
fn a_counted_length_before_a_clock_keeps_the_reading() {
    let got = rows(&analyzer("en"), "1.5 to 3 months from 5pm");
    let want = (
        vec![
            ("3 months".to_owned(), QueryComparisonOp::Eq, None, None),
            ("from 5pm".to_owned(), QueryComparisonOp::Gte, Some(17 * 3600), None),
        ],
        "1.5".to_owned(),
    );
    assert_eq!(got, want);
    let got = rows(&analyzer("en"), "from 5pm to 7pm");
    let want = (
        vec![("from 5pm to 7pm".to_owned(), QueryComparisonOp::Range, Some(17 * 3600), Some(19 * 3600))],
        String::new(),
    );
    assert_eq!(got, want);
    let got = rows(&analyzer("es"), "de 1,5 a 3 meses después de las 5pm");
    let want = (
        vec![
            ("3 meses".to_owned(), QueryComparisonOp::Eq, None, None),
            ("después de las 5pm".to_owned(), QueryComparisonOp::Gt, Some(17 * 3600), None),
        ],
        "1,5".to_owned(),
    );
    assert_eq!(got, want);
}

/// A counted length before a day or `now` that opens a range is no moved
/// day: the range bounds keep their filters.
#[test]
fn a_counted_length_before_an_open_range_keeps_the_bounds() {
    let en = analyzer("en");
    let (got, free) = rows(&en, "1.5 to 3 months from today until next week");
    let want = vec![
        ("from today".to_owned(), QueryComparisonOp::Gte, Some(local("2026-07-14T00:00")), None),
        ("until next week".to_owned(), QueryComparisonOp::Lt, None, Some(local("2026-07-27T00:00"))),
    ];
    assert_eq!((got, free.as_str()), (want, "1.5 3 months"));

    let (got, free) = rows(&en, "1.5 to 3 months from now until next year");
    let (control, _) = rows(&en, "from now until next year");
    assert_eq!(got, control);
    let want = vec![(
        "from now until next year".to_owned(),
        QueryComparisonOp::Range,
        Some(local("2026-07-14T00:00")),
        Some(local("2028-01-01T00:00")),
    )];
    assert_eq!((got, free.as_str()), (want, "1.5 3 months"));

    let (got, free) = rows(&en, "1.5 to 3 months from now until next week");
    let (control, _) = rows(&en, "from now until next week");
    assert_eq!(got, control);
    let want = vec![(
        "from now until next week".to_owned(),
        QueryComparisonOp::Range,
        Some(local("2026-07-14T00:00")),
        Some(local("2026-07-27T00:00")),
    )];
    assert_eq!((got, free.as_str()), (want, "1.5 3 months"));

    let (got, free) = rows(&en, "1.5 to 3 months from today to 2026-08-01");
    let (control, _) = rows(&en, "3 to 5 months from today to 2026-08-01");
    assert_eq!(got, control);
    assert_eq!(
        (got, free.as_str()),
        (
            vec![
                ("from today".to_owned(), QueryComparisonOp::Gte, Some(local("2026-07-14T00:00")), None),
                (
                    "2026-08-01".to_owned(),
                    QueryComparisonOp::Range,
                    Some(local("2026-08-01T00:00")),
                    Some(local("2026-08-02T00:00")),
                ),
            ],
            "1.5 3 months",
        )
    );

    let (got, free) = rows(&en, "1.5 to 3 months from today through 2026-08-01");
    let (control, _) = rows(&en, "3 to 5 months from today through 2026-08-01");
    assert_eq!((got, free.as_str()), (control, "1.5 3 months"));

    let (got, free) = rows(&en, "1.5 to 3 months from today thru 2026-08-01");
    let (control, _) = rows(&en, "3 to 5 months from today thru 2026-08-01");
    assert_eq!((got, free.as_str()), (control, "1.5 3 months thru"));

    let es = analyzer("es");
    for (query, tail) in [
        ("de 1,5 a 3 meses desde ahora hasta mañana", "desde ahora hasta mañana"),
        ("de 1,5 a 3 meses desde hoy al 20 de julio", "desde hoy al 20 de julio"),
    ] {
        let (got, free) = rows(&es, query);
        let (control, _) = rows(&es, tail);
        assert_eq!((got, free.as_str()), (control, "1,5 3 meses"), "{query}");
    }

    let nl = analyzer("nl");
    for (query, tail) in [
        ("1,5 tot 3 maanden na nu tot volgende week", "na nu tot volgende week"),
        ("1,5 tot 3 maanden na nu tot en met vrijdag", "na nu tot en met vrijdag"),
        ("1,5 tot 3 maanden na nu t/m vrijdag", "na nu t/m vrijdag"),
    ] {
        let (got, free) = rows(&nl, query);
        let (control, _) = rows(&nl, tail);
        assert_eq!((got, free.as_str()), (control, "1,5 3 maanden"), "{query}");
    }

    // A non-temporal destination after `to` (`to boston`) is no time range:
    // the fractional counted move is still refused while the place stands.
    for (query, anchor) in
        [("1.5 to 3 months from today to boston", "today"), ("1.5 to 3 months from now to boston", "now")]
    {
        let (got, free) = rows(&en, query);
        assert!(got.iter().all(|r| r.0.ends_with("(not temporal)")), "{query}: got={got:?}, free={free:?}");
        assert!(got.iter().any(|r| r.0.starts_with("boston")), "{query}: got={got:?}");
        assert!(free.contains("1.5") && free.contains("3 months") && free.contains(anchor), "{query}: free={free:?}");
    }
}

/// A sentence or paragraph break after the counted length separates two
/// mentions: the date clause after the break keeps its filter.
#[test]
fn a_sentence_break_inside_a_counted_phrase_preserves_the_following_date() {
    let en = analyzer("en");
    for query in [
        "1.5 to 3 months. From today",
        "1.5 to 3 months! From today",
        "1.5 to 3 months? From today",
        "1.5 to 3 months\n\nFrom today",
    ] {
        let (got, free) = rows(&en, query);
        let want = vec![
            ("3 months".to_owned(), QueryComparisonOp::Eq, None, None),
            ("From today".to_owned(), QueryComparisonOp::Gte, Some(local("2026-07-14T00:00")), None),
        ];
        assert_eq!((got, free.as_str()), (want, "1.5"), "{query:?}");
    }

    let es = analyzer("es");
    for query in ["de 1,5 a 3 meses. Desde hoy", "de 1,5 a 3 meses! Desde hoy", "de 1,5 a 3 meses\n\nDesde hoy"] {
        let (got, free) = rows(&es, query);
        let want = vec![
            ("3 meses".to_owned(), QueryComparisonOp::Eq, None, None),
            ("Desde hoy".to_owned(), QueryComparisonOp::Gte, Some(local("2026-07-14T00:00")), None),
        ];
        assert_eq!((got, free.as_str()), (want, "1,5"), "{query:?}");
    }

    let nl = analyzer("nl");
    for query in
        ["1,5 tot 3 maanden. Vanaf vandaag", "1,5 tot 3 maanden? Vanaf vandaag", "1,5 tot 3 maanden\n\nVanaf vandaag"]
    {
        let (got, free) = rows(&nl, query);
        let want = vec![
            ("3 maanden".to_owned(), QueryComparisonOp::Eq, None, None),
            ("Vanaf vandaag".to_owned(), QueryComparisonOp::Gte, Some(local("2026-07-14T00:00")), None),
        ];
        assert_eq!((got, free.as_str()), (want, "1,5"), "{query:?}");
    }
}

/// [`QueryAnalysisProfile`] applies the same counted-move refusal and range
/// preservation as [`OnePassQueryAnalyzer`].
#[test]
fn query_analysis_profile_matches_counted_move_refusal() {
    let en = QueryAnalysisProfile::builder()
        .with_default_language("en")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    assert_eq!(en.analyze("1.5 to 3 months from now until next year").unwrap().filters.len(), 1);
    assert_eq!(en.analyze("1.5 to 3 months. From today").unwrap().filters.len(), 2);

    let es = QueryAnalysisProfile::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    assert!(es.analyze("de 1,5 a 3 meses desde ahora").unwrap().filters.is_empty());

    let nl = QueryAnalysisProfile::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for query in
        ["1,5 tot en met 3 maanden geleden", "1,5 t/m 3 maanden geleden", "1,5 tot 3 maanden gerekend vanaf vandaag"]
    {
        assert!(nl.analyze(query).unwrap().filters.is_empty(), "{query}");
    }
}

#[test]
fn inexact_counts_preserve_day_and_present_ranges() {
    let mut failures = Vec::new();
    for (language, prefix, residual, tails) in [
        ("en", "1.5 to 3 months and 2 days", "1.5 3 months 2 days", &["from today until next year"][..]),
        ("en", "½ to 3 months", "3 months", &["from today until next year"][..]),
        ("en", "1/2 to 3 months", "1 2 3 months", &["from today until next year"][..]),
        ("en", "two and a half to four months", "two half four months", &["from today until next year"][..]),
        (
            "en",
            "1.5 to 3 months",
            "1.5 3 months",
            &[
                "from today until next year",
                "from today through next year",
                "from today to next year",
                "from today until 2027",
                "from today to 2027",
                "from today until friday",
                "from today until january",
                "from tomorrow until next year",
                "from yesterday until next year",
            ][..],
        ),
        (
            "nl",
            "1,5 tot 3 maanden",
            "1,5 3 maanden",
            &[
                "vanaf nu tot en met vrijdag",
                "vanaf nu t/m vrijdag",
                "vanaf nu tot volgende week",
                "vanaf nu tot volgend jaar",
                "vanaf vandaag tot en met vrijdag",
                "vanaf vandaag tot volgend jaar",
            ][..],
        ),
    ] {
        let analyzer = analyzer(language);
        let profile = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        for tail in tails {
            let query = format!("{prefix} {tail}");
            let (got, free) = rows(&analyzer, &query);
            let (control, _) = rows(&analyzer, tail);
            let plan = profile.analyze(&query).unwrap();
            let expected = profile.analyze(tail).unwrap();
            if control.is_empty()
                || got != control
                || free != residual
                || plan.filters.len() != expected.filters.len()
                || !plan
                    .filters
                    .iter()
                    .zip(&expected.filters)
                    .all(|(a, b)| a.kind == b.kind && a.surface == b.surface && query[a.span.range()] == a.surface)
            {
                failures.push(format!("{query}: got {got:?}, free {free:?}, expected {control:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn dutch_ranges_keep_source_spans_and_use_the_document_date_first() {
    use turbo_analysis::{Annotator, Document, Key, Provenance};
    use turbo_analysis_layers::{DocumentDate, Times};
    use turbo_query::QueryTimeAnnotator;

    let profile = |day| {
        QueryAnalysisProfile::builder()
            .with_default_language("nl")
            .with_reference_date(Date::new(2026, 7, day).unwrap())
            .build()
            .unwrap()
    };
    let query = "café 1,5 tot 3 maanden vanaf nu t/m vrijdag en 1,5 tot 3 maanden vanaf vandaag tot volgend jaar";
    let key = Key::<Times>::named("nl");
    let configured = profile(14);
    let (first, _) = configured.analyze_document(query).unwrap();
    let (second, _) = profile(15).analyze_document(query).unwrap();
    let prov = first.provenance(key.id()).unwrap();
    assert_eq!(prov.version, QueryTimeAnnotator::VERSION);
    assert_ne!(prov.config, second.provenance(key.id()).unwrap().config);

    let mut dated = Document::new(query);
    let date = DocumentDate { date: Some(Date::new(2026, 7, 15).unwrap()), mention: None };
    dated.add(&Key::DEFAULT, date, Provenance::by("test")).unwrap();
    configured.query_analyzer().run(std::slice::from_mut(&mut dated)).pop().unwrap().unwrap();
    for (doc, start) in [(&first, "2026-07-14T00:00"), (&second, "2026-07-15T00:00"), (&dated, "2026-07-15T00:00")] {
        let times = doc.get_key(&key).unwrap();
        let ranges: Vec<_> = times
            .spans
            .iter()
            .filter_map(|(i, span)| {
                let m = times.get(i);
                Some((&query[span.range()], m.start?, m.end?))
            })
            .collect();
        assert_eq!(
            ranges,
            [
                ("vanaf nu t/m vrijdag", local(start), local("2026-07-18T00:00")),
                ("vanaf vandaag tot volgend jaar", local(start), local("2028-01-01T00:00")),
            ]
        );
    }
}

/// A decimal, a number word and a fraction can occupy either end of a
/// pair. A clock count follows the same whole-second rule as a day count.
#[test]
fn inexact_written_counts_and_split_seconds_keep_neither_bound() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let a = analyzer(language);
        let p = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        for query in [
            "two and a half to four months from today",
            "two and half to four months from today",
            "a quarter to three months from today",
            "one and a quarter to three months from today",
            ".5 to 3 months from today",
            "two and a half to 4.5 quarters from today",
            "one and a half to 3 months from today",
            "1.5 to three months from today",
            "one to two and a half months from today",
            "between two and a half and four months from today",
            "½ to 3 months from today",
            "1½ to three months from today",
            "a half to 3 months from today",
            "1/2 to 3 months from today",
            "1 1/2 to three months from today",
            "three to 7/2 months from today",
            "two and a half to four months ago",
            "1.5 to three business days from today",
            "0.001 to 3 hours from today",
            "0.001 to 3 minutes after today",
            "1.5 to 3 seconds from today",
            "1/2 to 3 seconds from now",
            "two and a half to four seconds ago",
            "de 1,5 a tres meses después de hoy",
            "de uno y medio a tres meses después de hoy",
            "de un cuarto a tres meses después de hoy",
            "entre uno y medio y tres meses después de hoy",
            "de 1/2 a 3 meses después de hoy",
            "de 0,001 a 3 horas después de hoy",
            "de 1,5 a 3 segundos después de hoy",
            "anderhalf tot 3 maanden vanaf vandaag",
            "anderhalve tot drie maanden geleden",
            "een kwart tot drie maanden geleden",
            "1,5 tot drie maanden geleden",
            "tussen een en een half en drie maanden geleden",
            "1/2 tot 3 maanden geleden",
            "1,5 tot 3 seconden geleden",
            "0,001 tot 3 uur vanaf vandaag",
            "1.5 to 3 months after the weekend",
            "1.5 to 3 months after the long weekend",
            "de 1,5 a 3 meses después del fin de semana",
            "1,5 tot 3 maanden na het weekend",
            "1.5 to 3 months and 2 days from today",
            "1.5 to 3 months and two days ago",
            "1.5 to 3 months and 2 days and 2 hours from today",
            "de 1,5 a 3 meses y 2 días después de hoy",
            "1,5 tot 3 maanden en 2 dagen vanaf vandaag",
            "1,5 tot 3 maanden en 2 dagen geleden",
            "1/3 to 3 hours ago",
            "5/6 to 3 hours from now",
            "⅓ to 3 days from today",
            "1/7 to 3 weeks from today",
            "0.0625 to 3 days from today",
            "1 to 5/3 hours ago",
            "1 to 1⅓ days from today",
            "1 to 3.0625 days from today",
            "de 1/3 a 3 horas después de hoy",
            "de 1 a 5/3 horas después de hoy",
            "de ⅓ a 3 días después de hoy",
            "de 0,0625 a 3 días después de hoy",
            "1/3 tot 3 uur geleden",
            "1 tot 5/3 uur geleden",
            "⅓ tot 3 dagen vanaf vandaag",
            "1 tot 3,0625 dagen vanaf vandaag",
            "3/4 to 3 months from today",
            "1/2 a 3 meses después de hoy",
            "15.06 a 3 meses después de hoy",
        ] {
            let (got, free) = rows(&a, query);
            let plan = p.analyze(query).unwrap();
            if !got.is_empty() || !plan.filters.is_empty() || free.is_empty() || plan.free_text.is_empty() {
                failures.push(format!(
                    "{language} {query:?}: got {got:?}, free {free:?}, profile {} filters",
                    plan.filters.len()
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn exact_written_counts_still_move_the_day() {
    let en = analyzer("en");
    for (query, start, end) in [
        ("1/4 to 3 hours from today", "2026-07-14T00:15", "2026-07-14T04:00"),
        ("1/8 to 3 hours from today", "2026-07-14T00:07:30", "2026-07-14T04:00"),
        ("1/2/2026 to 3 months from today", "2026-01-02T00:00", "2026-10-15T00:00"),
        ("½ to 3 days from today", "2026-07-14T12:00", "2026-07-18T00:00"),
        ("1/2 to 3 days from today", "2026-07-14T12:00", "2026-07-18T00:00"),
        ("two and a half to four days from today", "2026-07-16T12:00", "2026-07-19T00:00"),
        ("1.5 to three weeks from today", "2026-07-24T12:00", "2026-08-05T00:00"),
        ("three to five months from today", "2026-10-14T00:00", "2026-12-15T00:00"),
        ("1.5 to 3 minutes from today", "2026-07-14T00:01:30", "2026-07-14T00:04:00"),
        ("1.0 to 3 seconds from today", "2026-07-14T00:00:01", "2026-07-14T00:00:04"),
    ] {
        let want = vec![(query.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)))];
        assert_eq!(rows(&en, query), (want, String::new()), "{query}");
    }
}

#[test]
fn a_complete_range_can_start_on_a_day_with_only_one_month_reading() {
    for (language, query, first) in [
        ("en", "7/14 to 3 months from today", "2026-07-14T00:00"),
        ("en", "2/15 to 3 months from today", "2026-02-15T00:00"),
        ("es", "15/06 a 3 meses después de hoy", "2026-06-15T00:00"),
        ("es", "de 15/06 a 3 meses después de hoy", "2026-06-15T00:00"),
    ] {
        let bounds = (Some(local(first)), Some(local("2026-10-15T00:00")));
        let expected = vec![(query.to_owned(), QueryComparisonOp::Range, bounds.0, bounds.1)];
        assert_eq!(rows(&analyzer(language), query), (expected, String::new()), "{query}");
    }
}

#[path = "refused_counted_moves/scales.rs"]
mod scales;

#[path = "refused_counted_moves/calendar_bounds.rs"]
mod calendar_bounds;
