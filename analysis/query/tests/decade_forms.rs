//! A decade named through its noun reads as the decade: Spanish `la
//! década de los 90`, `la década del noventa`, `el decenio de 1990`,
//! `los años 2000`, and Dutch `het decennium 1990`, `het decennium van
//! de jaren 90`, `de jaren nul`. A year that names no decade keeps its
//! year reading, and `00` is the decade from 2000 in every form. A bare
//! `het decennium` before digits that name no decade reads nothing.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);
type Bounds = (Option<i64>, Option<i64>);
/// A query, the surface it should read over, its comparison and bounds.
type Case<'a> = (&'a str, &'a str, QueryComparisonOp, Bounds);

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// Every temporal filter of `query`, and the free text left over.
fn temporal(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                assert_eq!(&query[f.span.range()], f.surface, "{query}");
                Some((f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
            }
            _ => None,
        })
        .collect();
    (rows, plan.free_text)
}

fn check(langs: &[&str], cases: &[Case<'_>]) {
    let mut misses = Vec::new();
    for lang in langs {
        let analyzer = analyzer(lang);
        for &(query, surface, op, (start, end)) in cases {
            let want = vec![(surface.to_string(), op, start, end)];
            let (got, free) = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?} free {free:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

fn nineties() -> Bounds {
    (Some(local("1990-01-01T00:00")), Some(local("2000-01-01T00:00")))
}

#[test]
fn a_spanish_decade_through_its_noun_reads_as_the_decade() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let n = nineties();
    let eighties = (Some(local("1980-01-01T00:00")), Some(local("1990-01-01T00:00")));
    let d = (Some(local("2000-01-01T00:00")), Some(local("2010-01-01T00:00")));
    check(
        &["es", "en"],
        &[
            ("la década de los 90", "década de los 90", Range, n),
            ("la década de los noventa", "década de los noventa", Range, n),
            ("la década de los ochenta", "década de los ochenta", Range, eighties),
            ("la década del 90", "década del 90", Range, n),
            ("la década del noventa", "década del noventa", Range, n),
            ("la decada de los 90", "decada de los 90", Range, n),
            ("La Década De Los Noventa", "Década De Los Noventa", Range, n),
            ("la década de los 90.", "década de los 90", Range, n),
            ("la década de los\n90", "década de los\n90", Range, n),
            ("el decenio de 1990", "decenio de 1990", Range, n),
            ("el decenio de los 90", "decenio de los 90", Range, n),
            ("el decenio de los noventa", "decenio de los noventa", Range, n),
            ("el decenio del 80", "decenio del 80", Range, eighties),
            ("antes de la década de los 90", "antes de la década de los 90", Lt, (None, n.0)),
            ("desde el decenio de 1990", "desde el decenio de 1990", Gte, (n.0, None)),
            ("la década de los 2000", "década de los 2000", Range, d),
            ("la década de los 1990", "década de los 1990", Range, n),
            ("la década de los 1980", "década de los 1980", Range, eighties),
            ("el decenio de los 2000", "decenio de los 2000", Range, d),
            ("el decenio de los 1990", "decenio de los 1990", Range, n),
            ("la decada de los 2000", "decada de los 2000", Range, d),
            ("La Década De Los 2000", "Década De Los 2000", Range, d),
            ("la década de los\n2000", "década de los\n2000", Range, d),
            ("la década de 2000", "década de 2000", Range, d),
            ("antes de la década de los 2000", "antes de la década de los 2000", Lt, (None, d.0)),
            ("desde el decenio de los 2000", "desde el decenio de los 2000", Gte, (d.0, None)),
        ],
    );
    let (_, free) = temporal(&analyzer("es"), "la década de los 2000");
    assert_eq!(free, "", "the decade reading leaves no free text");
}

/// `veinte` and `diez` are filed as teens, not tens, yet name a decade as
/// `treinta` does. With no century they read as the digits do: the last
/// such decade that starts by the reference, so the twenties are
/// 2020..2030 on 2026-07-14, as `los años 20` and `the twenties` are.
#[test]
fn a_spanish_decade_in_teen_words_reads_as_the_decade() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let twenties = (Some(local("2020-01-01T00:00")), Some(local("2030-01-01T00:00")));
    let tens = (Some(local("2010-01-01T00:00")), Some(local("2020-01-01T00:00")));
    check(
        &["es", "en"],
        &[
            ("los años veinte", "los años veinte", Range, twenties),
            ("los años 20", "los años 20", Range, twenties),
            ("los anos veinte", "los anos veinte", Range, twenties),
            ("Los Años Veinte", "Los Años Veinte", Range, twenties),
            ("los años\nveinte.", "los años\nveinte", Range, twenties),
            ("la década de los veinte", "década de los veinte", Range, twenties),
            ("la década del veinte", "década del veinte", Range, twenties),
            ("el decenio de los veinte", "decenio de los veinte", Range, twenties),
            ("el decenio del veinte", "decenio del veinte", Range, twenties),
            ("los años diez", "los años diez", Range, tens),
            ("la década de los diez", "década de los diez", Range, tens),
            ("desde los años veinte", "desde los años veinte", Gte, (twenties.0, None)),
            ("antes de los años veinte", "antes de los años veinte", Lt, (None, twenties.0)),
        ],
    );
}

/// A teen that is not a round ten names no decade.
#[test]
fn a_teen_that_is_not_a_round_ten_names_no_decade() {
    let analyzer = analyzer("es");
    for query in ["los años once", "los años veintiuno", "los años veintidós", "la década de los quince"] {
        let (got, _) = temporal(&analyzer, query);
        assert_eq!(got, Vec::<Row>::new(), "{query}");
    }
}

#[test]
fn a_dutch_decade_through_its_noun_reads_as_the_decade() {
    use QueryComparisonOp::Range;
    let n = nineties();
    check(
        &["nl"],
        &[
            ("het decennium 1990", "het decennium 1990", Range, n),
            ("het decennium van 1990", "het decennium van 1990", Range, n),
            ("decennium 1990", "decennium 1990", Range, n),
            ("Het Decennium 1990", "Het Decennium 1990", Range, n),
            ("het decennium van de jaren 90", "het decennium van de jaren 90", Range, n),
            ("het decennium van de jaren negentig", "het decennium van de jaren negentig", Range, n),
            ("het decennium van de jaren '90", "het decennium van de jaren '90", Range, n),
        ],
    );
}

/// `00` is a written decade as it is in `the 00s`: every form that reads
/// `90` reads `00` as the ten years from 2000.
#[test]
fn a_decade_written_00_is_the_ten_years_from_2000() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let d = (Some(local("2000-01-01T00:00")), Some(local("2010-01-01T00:00")));
    check(
        &["es", "en"],
        &[
            ("la década de los 00", "década de los 00", Range, d),
            ("la década del 00", "década del 00", Range, d),
            ("el decenio de los 00", "decenio de los 00", Range, d),
            ("el decenio del 00", "decenio del 00", Range, d),
            ("LA DÉCADA DE LOS 00", "DÉCADA DE LOS 00", Range, d),
            ("los años 00", "los años 00", Range, d),
            ("desde los años 00", "desde los años 00", Gte, (d.0, None)),
            ("antes de la década de los 00", "antes de la década de los 00", Lt, (None, d.0)),
            ("después de la década de los 00", "después de la década de los 00", Gte, (d.1, None)),
        ],
    );
    check(
        &["nl"],
        &[
            ("het decennium 00", "het decennium 00", Range, d),
            ("het decennium 00 jaar", "het decennium 00", Range, d),
            ("het decennium van 00", "het decennium van 00", Range, d),
            ("decennium 00", "decennium 00", Range, d),
            ("het decennium van de jaren 00", "het decennium van de jaren 00", Range, d),
            ("het decennium van de jaren '00", "het decennium van de jaren '00", Range, d),
            ("de jaren 00", "de jaren 00", Range, d),
            ("de jaren '00", "de jaren '00", Range, d),
            ("jaren 00", "jaren 00", Range, d),
            ("sinds de jaren 00", "sinds de jaren 00", Gte, (d.0, None)),
            ("voor de jaren 00", "voor de jaren 00", Lt, (None, d.0)),
        ],
    );
    check(&["en"], &[("the 00s", "00s", Range, d)]);
}

/// A lone zero, a ten with a zero in front, and a run of three or four
/// digits that starts with a zero name no decade.
#[test]
fn a_lone_zero_or_a_padded_run_names_no_decade() {
    let spanish = [
        "la década de los 0",
        "la década del 0",
        "la década de los 05",
        "la década del 05",
        "la década de los 090",
        "la década de los 0090",
        "la década del 090",
        "el decenio de los 090",
        "los años 0",
        "los años 05",
        "los años 090",
        "los años 0090",
    ];
    let dutch =
        ["de jaren 0", "de jaren '0", "de jaren 05", "de jaren '05", "de jaren 090", "de jaren 0090", "jaren 000"];
    let mut misses = Vec::new();
    for (lang, queries) in [("es", &spanish[..]), ("en", &spanish[..]), ("nl", &dutch[..])] {
        let analyzer = analyzer(lang);
        for query in queries {
            let (got, free) = temporal(&analyzer, query);
            if !got.is_empty() {
                misses.push(format!("{lang} {query:?}: got {got:?} free {free:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

/// A year that names no decade, or a plural noun, keeps the year reading.
#[test]
fn a_year_that_names_no_decade_stays_a_year() {
    use QueryComparisonOp::Range;
    let y = |a: &str, b: &str| (Some(local(a)), Some(local(b)));
    check(
        &["es"],
        &[
            ("el decenio de 1995", "1995", Range, y("1995-01-01T00:00", "1996-01-01T00:00")),
            ("las décadas de 1990", "1990", Range, y("1990-01-01T00:00", "1991-01-01T00:00")),
            ("la década de los 1995", "1995", Range, y("1995-01-01T00:00", "1996-01-01T00:00")),
            ("el decenio de los 1995", "1995", Range, y("1995-01-01T00:00", "1996-01-01T00:00")),
        ],
    );
}

/// Two digits after `de` are an amount, not a decade: `una década de 10
/// años` keeps its two durations.
#[test]
fn two_digits_after_de_stay_an_amount() {
    use QueryComparisonOp::Eq;
    let (got, _) = temporal(&analyzer("es"), "una década de 10 años");
    let want = vec![("una década".to_string(), Eq, None, None), ("10 años".to_string(), Eq, None, None)];
    assert_eq!(got, want);
}

/// Dutch digits before a time unit are a count, as Spanish two digits
/// after `de` are: `een decennium van 10 jaar` keeps its two durations,
/// and the digits never read as a short decade.
#[test]
fn dutch_digits_before_a_time_unit_stay_a_count() {
    use QueryComparisonOp::{Eq, Range};
    let analyzer = analyzer("nl");
    let now = (Some(local("2020-01-01T00:00")), Some(local("2030-01-01T00:00")));
    let nineties = (Some(local("1990-01-01T00:00")), Some(local("2000-01-01T00:00")));
    let cases: [(&str, Vec<Row>); 12] = [
        ("het decennium 1990 jaar", vec![("het decennium 1990".to_string(), Range, nineties.0, nineties.1)]),
        (
            "het decennium 5 jaar",
            vec![("het decennium".to_string(), Range, now.0, now.1), ("5 jaar".to_string(), Eq, None, None)],
        ),
        (
            "het decennium 100 jaar",
            vec![("het decennium".to_string(), Range, now.0, now.1), ("100 jaar".to_string(), Eq, None, None)],
        ),
        (
            "een decennium van 10 jaar",
            vec![("een decennium".to_string(), Eq, None, None), ("10 jaar".to_string(), Eq, None, None)],
        ),
        (
            "het decennium van 30 jaar",
            vec![("het decennium".to_string(), Range, now.0, now.1), ("30 jaar".to_string(), Eq, None, None)],
        ),
        (
            "het decennium van 20 jaren",
            vec![("het decennium".to_string(), Range, now.0, now.1), ("20 jaren".to_string(), Eq, None, None)],
        ),
        (
            "het decennium 05 jaar",
            vec![("het decennium".to_string(), Range, now.0, now.1), ("05 jaar".to_string(), Eq, None, None)],
        ),
        (
            "het decennium 20 dagen",
            vec![("het decennium".to_string(), Range, now.0, now.1), ("20 dagen".to_string(), Eq, None, None)],
        ),
        ("het decennium 90", vec![("het decennium 90".to_string(), Range, nineties.0, nineties.1)]),
        ("het decennium 90 projecten", vec![("het decennium 90".to_string(), Range, nineties.0, nineties.1)]),
        ("decennium 90 euro", vec![("decennium 90".to_string(), Range, nineties.0, nineties.1)]),
        ("het decennium van 90", vec![("het decennium van 90".to_string(), Range, nineties.0, nineties.1)]),
    ];
    let mut misses = Vec::new();
    for (query, want) in cases {
        let (got, free) = temporal(&analyzer, query);
        if got != want {
            misses.push(format!("nl {query:?}: got {got:?} free {free:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

/// `nul` names the ten years from 2000, as the written `00` does: `de
/// jaren nul`, bare `jaren nul`, and after `het decennium van`.
#[test]
fn a_dutch_decade_named_nul_is_the_ten_years_from_2000() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let d = (Some(local("2000-01-01T00:00")), Some(local("2010-01-01T00:00")));
    check(
        &["nl"],
        &[
            ("de jaren nul", "de jaren nul", Range, d),
            ("jaren nul", "jaren nul", Range, d),
            ("De Jaren Nul", "De Jaren Nul", Range, d),
            ("het decennium van de jaren nul", "het decennium van de jaren nul", Range, d),
            ("het decennium van jaren nul", "het decennium van jaren nul", Range, d),
            ("sinds de jaren nul", "sinds de jaren nul", Gte, (d.0, None)),
            ("voor de jaren nul", "voor de jaren nul", Lt, (None, d.0)),
        ],
    );
}

/// `los años 2000` names the decade, as `de jaren 2000` and `la década
/// de 2000` do. A four-digit year that names no decade stays a year.
#[test]
fn a_spanish_years_with_a_round_year_reads_as_the_decade() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let d = (Some(local("2000-01-01T00:00")), Some(local("2010-01-01T00:00")));
    let n = nineties();
    let y1995 = (Some(local("1995-01-01T00:00")), Some(local("1996-01-01T00:00")));
    check(
        &["es", "en"],
        &[
            ("los años 2000", "los años 2000", Range, d),
            ("los años 1990", "los años 1990", Range, n),
            ("los anos 2000", "los anos 2000", Range, d),
            ("Los Años 2000", "Los Años 2000", Range, d),
            ("desde los años 2000", "desde los años 2000", Gte, (d.0, None)),
            ("antes de los años 2000", "antes de los años 2000", Lt, (None, d.0)),
            ("los años 1995", "1995", Range, y1995),
        ],
    );
}

/// `het decennium` before digits that name no decade reads nothing: the
/// bare noun no longer falls back to the running decade there. Alone it
/// still reads as the running decade, and a real year after it still
/// reads as that year.
#[test]
fn a_dutch_decennium_before_dead_digits_reads_nothing() {
    use QueryComparisonOp::Range;
    let running = (Some(local("2020-01-01T00:00")), Some(local("2030-01-01T00:00")));
    let y1995 = (Some(local("1995-01-01T00:00")), Some(local("1996-01-01T00:00")));
    check(&["nl"], &[("het decennium", "het decennium", Range, running), ("het decennium 1995", "1995", Range, y1995)]);
    let analyzer = analyzer("nl");
    let mut misses = Vec::new();
    for query in ["het decennium 05", "het decennium 0", "het decennium 090", "het decennium 05\n\njaar"] {
        let (got, free) = temporal(&analyzer, query);
        if !got.is_empty() {
            misses.push(format!("nl {query:?}: got {got:?} free {free:?}"));
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

/// Years listed after `los años` are those years: the first is no decade
/// when another four-digit year follows it, alone or after a comma, `y`,
/// `e` or `o`, including an article or `año` before the next year.
#[test]
fn spanish_years_in_a_list_read_as_each_year() {
    let year = |y: i32| {
        let (start, end) = (local(&format!("{y}-01-01T00:00")), local(&format!("{}-01-01T00:00", y + 1)));
        (y.to_string(), QueryComparisonOp::Range, Some(start), Some(end))
    };
    let lists: [(&str, &[i32]); 17] = [
        ("los años 2020 y 2021", &[2020, 2021]),
        ("los años 2000, 2001 y 2002", &[2000, 2001, 2002]),
        ("en los años 2010 y 2011 hubo crisis", &[2010, 2011]),
        ("durante los años 2000 y 2001", &[2000, 2001]),
        ("los años 2000 o 2001", &[2000, 2001]),
        ("los años 2020, 2021", &[2020, 2021]),
        ("los años 1990, 2000 y 2010", &[1990, 2000, 2010]),
        ("los años 2020 2021", &[2020, 2021]),
        ("los anos 2020 y 2021", &[2020, 2021]),
        ("los años 2000 y el 2001", &[2000, 2001]),
        ("los años 2000 e 2001", &[2000, 2001]),
        ("los años 2000, el 2001 y el 2002", &[2000, 2001, 2002]),
        ("los años 1990 y el 1991", &[1990, 1991]),
        ("los años 2010 y el 2011", &[2010, 2011]),
        ("los años 2020 y el 2021", &[2020, 2021]),
        ("durante los años 2000 y el 2001", &[2000, 2001]),
        ("los años 2000, y el 2001", &[2000, 2001]),
    ];
    let mut misses = Vec::new();
    for lang in ["es", "en", "nl"] {
        let analyzer = analyzer(lang);
        for (query, years) in lists {
            let want: Vec<Row> = years.iter().map(|&y| year(y)).collect();
            let (got, free) = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?} free {free:?}, want {want:?}"));
            }
        }
        let (got, _) = temporal(&analyzer, "los años 2000 y año 2001");
        let mut with_noun = vec![year(2000)];
        let (_, op, start, end) = year(2001);
        with_noun.push(("año 2001".to_string(), op, start, end));
        if got != with_noun {
            misses.push(format!("{lang} repeated año: got {got:?}, want {with_noun:?}"));
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

/// Years listed after `los años` with wider separators are those years:
/// a semicolon, an em dash, `ó`, `ni`, `y/o`, a comma before a
/// conjunction, and a comma or `y/o` after `entre`, where only a `y`
/// that directly joins two years joins a range. An en dash joins the
/// two years as one range instead.
#[test]
fn spanish_years_in_wider_lists_read_as_each_year() {
    let year = |y: i32| {
        let (start, end) = (local(&format!("{y}-01-01T00:00")), local(&format!("{}-01-01T00:00", y + 1)));
        (y.to_string(), QueryComparisonOp::Range, Some(start), Some(end))
    };
    let lists: [(&str, &[i32]); 46] = [
        ("los años 1990 y los 2000 libros", &[1990, 2000]),
        ("los años 1990 y 2000", &[1990, 2000]),
        ("los años 1990 y el 2000", &[1990, 2000]),
        ("los años 1990 y la 2000", &[1990, 2000]),
        ("los años 1991 y los 2000", &[1991, 2000]),
        ("entre los años 1991 y los 2000", &[1991, 2000]),
        ("entre los años 1990 y los 2001", &[1990, 2001]),
        ("los años 2000 o bien el 2001", &[2000, 2001]),
        ("los años 2000 y/o bien los 2001", &[2000, 2001]),
        ("los años 2000 y o ni el 2001", &[2000, 2001]),
        ("los anos 2000 y el ano 2001", &[2000, 2001]),
        ("los años 2000 y los 2001", &[2000, 2001]),
        ("los años 2000 y ano 2001", &[2000, 2001]),
        ("los años 2020 y o 2021", &[2020, 2021]),
        ("entre los años 2000 y los 2001", &[2000, 2001]),
        ("entre los años 2000 y ano 2001", &[2000, 2001]),
        ("entre los años 2020 y o 2021", &[2020, 2021]),
        ("los años 2000 y/o los 2001", &[2000, 2001]),
        ("los años 2000 y/o ano 2001", &[2000, 2001]),
        ("los años 2020 y o el 2021", &[2020, 2021]),
        ("LOS AÑOS 2000 Y/O LOS 2001", &[2000, 2001]),
        ("los años 2020 y ó el 2021", &[2020, 2021]),
        ("los años 2020 y las 2021", &[2020, 2021]),
        ("los años 2020, y o los 2021", &[2020, 2021]),
        ("los años 2020, y / o el 2021", &[2020, 2021]),
        ("los años 2020; 2021", &[2020, 2021]),
        ("los años 2020\u{2014}2021", &[2020, 2021]),
        ("los años 2020 ó 2021", &[2020, 2021]),
        ("los años 2020 ni 2021", &[2020, 2021]),
        ("los años 2020 y/o 2021", &[2020, 2021]),
        ("entre los años 2020, 2021", &[2020, 2021]),
        ("los años 2020, y 2021", &[2020, 2021]),
        ("entre los años 2020 y/o 2021", &[2020, 2021]),
        ("los años 2000 y/o el 2001", &[2000, 2001]),
        ("los años 2000 y/o la 2001", &[2000, 2001]),
        ("los años 2000, y/o el 2001", &[2000, 2001]),
        ("los años 2000; y/o el 2001", &[2000, 2001]),
        ("los años 1990 y/o el 1991", &[1990, 1991]),
        ("los años 2020 y/o el 2021", &[2020, 2021]),
        ("entre los años 2000 y/o el 2010", &[2000, 2010]),
        ("los años 2000 y/o El 2001", &[2000, 2001]),
        ("los años 2000 y/o La 2001", &[2000, 2001]),
        ("los años 2000 y/o EL 2001", &[2000, 2001]),
        ("los años 2000 y/O El 2001", &[2000, 2001]),
        ("LOS AÑOS 2000 Y/O EL 2001", &[2000, 2001]),
        ("Los Años 2000 Y/O El 2001", &[2000, 2001]),
    ];
    let mut misses = Vec::new();
    for lang in ["es", "en", "nl"] {
        let analyzer = analyzer(lang);
        for (query, years) in lists {
            let want: Vec<Row> = years.iter().map(|&y| year(y)).collect();
            let (got, free) = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?} free {free:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
    check(
        &["es", "en", "nl"],
        &[(
            "los años 2020\u{2013}2021",
            "2020\u{2013}2021",
            QueryComparisonOp::Range,
            (Some(local("2020-01-01T00:00")), Some(local("2022-01-01T00:00"))),
        )],
    );
}

/// A round year after `los años` is still the decade when no year
/// follows it in its paragraph: before a second `los años`, two digits
/// or a word, also a time word of four letters, and before a year after
/// a blank line. After `entre` the two years are the ends of one range.
#[test]
fn a_spanish_round_year_with_no_year_after_it_stays_the_decade() {
    use QueryComparisonOp::Range;
    let d = (Some(local("2000-01-01T00:00")), Some(local("2010-01-01T00:00")));
    let tens = (Some(local("2010-01-01T00:00")), Some(local("2020-01-01T00:00")));
    let both = (Some(local("2000-01-01T00:00")), Some(local("2011-01-01T00:00")));
    let yesterday = (Some(local("2026-07-13T00:00")), Some(local("2026-07-14T00:00")));
    let y2001 = (Some(local("2001-01-01T00:00")), Some(local("2002-01-01T00:00")));
    let y2010 = (Some(local("2010-01-01T00:00")), Some(local("2011-01-01T00:00")));
    check(&["es", "en", "nl"], &[("entre los años 2000 y 2010", "entre los años 2000 y 2010", Range, both)]);
    let decade = ("los años 2000".to_string(), Range, d.0, d.1);
    let mut misses = Vec::new();
    for lang in ["es", "en", "nl"] {
        let analyzer = analyzer(lang);
        for (query, rest) in [
            ("los años 2000 y los años 2010", vec![("los años 2010".to_string(), Range, tens.0, tens.1)]),
            ("los años 2000 y los\n\n2010", vec![("2010".to_string(), Range, y2010.0, y2010.1)]),
            ("los años 2000 y los\n\n2001", vec![("2001".to_string(), Range, y2001.0, y2001.1)]),
            ("los años 2000 y o\n\n2001", vec![("2001".to_string(), Range, y2001.0, y2001.1)]),
            ("los años 2000 y los https://example.com 2001", vec![("2001".to_string(), Range, y2001.0, y2001.1)]),
            ("los años 2000 y 90", vec![]),
            ("los años 2000 y algo", vec![]),
            ("los años 2000\n\n2001 fue distinto", vec![("2001".to_string(), Range, y2001.0, y2001.1)]),
            ("los años 2000,\n\n2001 fue distinto", vec![("2001".to_string(), Range, y2001.0, y2001.1)]),
            ("los años 2000\n\ny 2001 fue distinto", vec![("2001".to_string(), Range, y2001.0, y2001.1)]),
            ("los años 2000 y ayer", vec![("ayer".to_string(), Range, yesterday.0, yesterday.1)]),
        ] {
            let want: Vec<Row> = std::iter::once(decade.clone()).chain(rest).collect();
            let (got, free) = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?} free {free:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

/// Only a number in the same paragraph takes the running decade away
/// from `het decennium`: a word after it, or digits after a blank line,
/// leave it. A time count is covered separately above.
/// Other counts like `5 dingen` still suppress the running decade.
#[test]
fn a_dutch_decennium_checks_numbers_in_its_own_paragraph() {
    use QueryComparisonOp::Range;
    let running =
        ("het decennium".to_string(), Range, Some(local("2020-01-01T00:00")), Some(local("2030-01-01T00:00")));
    let year = (Some(local("2026-01-01T00:00")), Some(local("2027-01-01T00:00")));
    check(&["nl"], &[("het jaar 5", "het jaar", Range, year)]);
    let analyzer = analyzer("nl");
    let mut misses = Vec::new();
    for query in ["het decennium was goed", "het decennium\n\n1990 was goed", "het decennium\n\n5 dingen"] {
        let (got, free) = temporal(&analyzer, query);
        if got.first() != Some(&running) {
            misses.push(format!("nl {query:?}: got {got:?} free {free:?}, want the running decade first"));
        }
    }
    for query in ["het decennium 3 keer", "het decennium 5 dingen", "het decennium 5", "het decennium 100"] {
        let (got, free) = temporal(&analyzer, query);
        if !got.is_empty() {
            misses.push(format!("nl {query:?}: got {got:?} free {free:?}, want no filter"));
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

/// A repeated `los` can stand for `los años` between two round years.
#[test]
fn repeated_los_names_a_pair_of_decades() {
    use QueryComparisonOp::Range;
    let start = Some(local("1990-01-01T00:00"));
    let middle = Some(local("2000-01-01T00:00"));
    let end = Some(local("2010-01-01T00:00"));
    let pair = vec![("los años 1990".to_string(), Range, start, middle), ("los 2000".to_string(), Range, middle, end)];
    let range = "entre los años 1990 y los 2000";
    let mut misses = Vec::new();
    for lang in ["es", "en", "nl"] {
        let a = analyzer(lang);
        for q in ["los años 1990 y los 2000", "en los años 1990 y los 2000", "los años 1990 y los 2000.", range] {
            let (got, _) = temporal(&a, q);
            let expected = if q == range { vec![(range.to_string(), Range, start, end)] } else { pair.clone() };
            if got != expected {
                misses.push(format!("{lang} {q:?}: got {got:?}, want {expected:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}
