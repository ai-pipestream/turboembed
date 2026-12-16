//! A range between two decades named without their century reads as one
//! range over both. The start takes the last such decade that starts by
//! the reference, as a decade on its own does, and the end takes the
//! reading that keeps the range running forward from it, through the
//! whole of the decade it names.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// A filter's surface, comparison and bounds, each bound as its day.
type Row = (String, QueryComparisonOp, Option<String>, Option<String>);
/// A query and the start and end years of the one range it should read as.
type Case<'a> = (&'a str, i32, i32);

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn year(y: i32) -> Option<String> {
    Some(Date::new(y, 1, 1).unwrap().to_string())
}

fn day(seconds: Option<i64>) -> Option<String> {
    seconds.map(|s| DateTime::from_local_seconds(s).unwrap().date().to_string())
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
                Some((f.surface.clone(), f.comparison, day(t.start_epoch_seconds), day(t.end_epoch_seconds)))
            }
            _ => None,
        })
        .collect();
    (rows, plan.free_text)
}

/// Each query reads as one range over all of its text but a closing stop.
fn check(langs: &[&str], cases: &[Case<'_>]) {
    let mut misses = Vec::new();
    for lang in langs {
        let analyzer = analyzer(lang);
        for &(query, start, end) in cases {
            let surface = query.trim_end_matches('.');
            let want = vec![(surface.to_string(), QueryComparisonOp::Range, year(start), year(end))];
            let (got, free) = temporal(&analyzer, query);
            if got != want || !free.is_empty() {
                misses.push(format!("{lang} {query:?}: got {got:?} free {free:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

#[test]
fn a_spanish_range_between_two_decades_reads_forward_from_the_last_start() {
    check(
        &["es", "en"],
        &[
            ("desde los años 80 hasta los años 90", 1980, 2000),
            ("de los años 80 a los años 90", 1980, 2000),
            ("entre los años 80 y los años 90", 1980, 2000),
            ("Desde Los Años 80 Hasta Los Años 90", 1980, 2000),
            ("desde los años 80 hasta los años 90.", 1980, 2000),
            ("desde los años 80\nhasta los años 90", 1980, 2000),
            ("desde los años ochenta hasta los años noventa", 1980, 2000),
            ("desde la década de los 80 hasta la década de los 90", 1980, 2000),
            ("desde los años 80 hasta los años 20", 1980, 2030),
            ("desde los años 90 hasta los años 80", 1990, 2090),
            ("desde 1985 hasta los años 90", 1985, 2000),
            ("desde los años 80 hasta 1995", 1980, 1996),
        ],
    );
}

/// A bare `los <round ten>` opens such a range as it ends one, when the
/// range's end is a decade too.
#[test]
fn a_spanish_range_between_two_bare_decades_reads_forward_from_the_last_start() {
    check(
        &["es", "en"],
        &[
            ("desde los ochenta hasta los noventa", 1980, 2000),
            ("desde los 80 hasta los 90", 1980, 2000),
            ("de los 80 a los 90", 1980, 2000),
            ("entre los ochenta y los noventa", 1980, 2000),
            ("Desde Los Ochenta Hasta Los Noventa.", 1980, 2000),
            ("desde los 80\nhasta los 90", 1980, 2000),
            ("desde los 80 hasta los años 90", 1980, 2000),
            ("desde los años 80 hasta los 90", 1980, 2000),
            ("desde los veinte hasta los treinta", 2020, 2040),
        ],
    );
}

/// Where the end counts something, neither number is a decade.
#[test]
fn a_spanish_range_between_two_counts_names_no_decade() {
    let mut misses = Vec::new();
    for lang in ["es", "en"] {
        let analyzer = analyzer(lang);
        for query in ["de los 20 a los 30 años", "entre los 80 y los 90 minutos", "de los 80 a los 90 libros"] {
            let (got, free) = temporal(&analyzer, query);
            if got.iter().any(|(surface, ..)| surface.contains("los")) {
                misses.push(format!("{lang} {query:?}: got {got:?} free {free:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

#[test]
fn a_dutch_range_between_two_decades_reads_forward_from_the_last_start() {
    check(
        &["nl"],
        &[
            ("van de jaren 80 tot de jaren 90", 1980, 2000),
            ("tussen de jaren 80 en de jaren 90", 1980, 2000),
            ("van jaren 80 tot jaren 90", 1980, 2000),
            ("van de jaren tachtig tot de jaren negentig", 1980, 2000),
            ("van de jaren 80 tot de jaren 20", 1980, 2030),
        ],
    );
}

#[test]
fn an_english_range_between_two_bare_decades_reads_forward_from_the_last_start() {
    check(
        &["en"],
        &[
            ("from 80s to 90s", 1980, 2000),
            ("between 80s and 90s", 1980, 2000),
            ("from 1980s to 1990s", 1980, 2000),
            ("from 80s to 20s", 1980, 2030),
            ("from 1985 to 90s", 1985, 2000),
        ],
    );
}

/// English names a decade bound with its article: `from the 80s to the
/// 90s` is one range, as `from 80s to 90s` is.
#[test]
fn an_english_range_between_two_decades_with_their_article_reads_as_one_range() {
    check(
        &["en", "es"],
        &[
            ("from the 80s to the 90s", 1980, 2000),
            ("from the eighties to the nineties", 1980, 2000),
            ("between the 80s and the 90s", 1980, 2000),
            ("the 80s to the 90s", 1980, 2000),
            ("the 80s through the 90s", 1980, 2000),
            ("From The 80s To The 90s.", 1980, 2000),
            ("from the 80s\nto the 90s", 1980, 2000),
            ("from the 1980s to the 1990s", 1980, 2000),
            ("from the nineteen eighties to the nineteen nineties", 1980, 2000),
            ("from the 80s to the 20s", 1980, 2030),
            ("from the 80s until the 90s", 1980, 2000),
            ("from the 80s to 1995", 1980, 1996),
            ("from 1985 to the 90s", 1985, 2000),
        ],
    );
}
