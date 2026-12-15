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
        ],
    );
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
            ("la década de los 1990", "1990", Range, y("1990-01-01T00:00", "1991-01-01T00:00")),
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

/// Dutch two digits after `decennium` are a count, as Spanish two digits
/// after `de` are: `een decennium van 10 jaar` keeps its two durations,
/// and the digits never read as a short decade.
#[test]
fn dutch_two_digits_after_decennium_stay_a_count() {
    use QueryComparisonOp::{Eq, Range};
    let analyzer = analyzer("nl");
    let now = (Some(local("2020-01-01T00:00")), Some(local("2030-01-01T00:00")));
    let nineties = (Some(local("1990-01-01T00:00")), Some(local("2000-01-01T00:00")));
    let cases: [(&str, Vec<Row>); 7] = [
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
    for query in ["het decennium 05", "het decennium 0", "het decennium 090"] {
        let (got, free) = temporal(&analyzer, query);
        if !got.is_empty() {
            misses.push(format!("nl {query:?}: got {got:?} free {free:?}"));
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}
