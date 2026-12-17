//! A Spanish century reads as its hundred years: `el siglo XXI`, `el siglo
//! 21` and `el siglo veintiuno` are 2000-01-01..2100-01-01, as `the 21st
//! century` and `de 21e eeuw` are.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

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

fn span(from: &str, to: &str) -> (Option<i64>, Option<i64>) {
    (Some(local(from)), Some(local(to)))
}

#[test]
fn a_spanish_century_reads_as_its_hundred_years() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let c21 = span("2000-01-01T00:00", "2100-01-01T00:00");
    let c20 = span("1900-01-01T00:00", "2000-01-01T00:00");
    let c19 = span("1800-01-01T00:00", "1900-01-01T00:00");
    let row = |surface: &str, op, (start, end): (Option<i64>, Option<i64>)| (surface.to_string(), op, start, end);
    let mut misses = Vec::new();
    for lang in ["es", "en"] {
        let analyzer = analyzer(lang);
        for (query, want) in [
            // Spanish keeps the article before a bare period out of the
            // mention, as in `el primer trimestre`.
            ("el siglo XXI", vec![row("siglo XXI", Range, c21)]),
            ("el siglo xxi", vec![row("siglo xxi", Range, c21)]),
            ("El Siglo XXI", vec![row("Siglo XXI", Range, c21)]),
            ("EL SIGLO XXI", vec![row("SIGLO XXI", Range, c21)]),
            ("siglo XXI", vec![row("siglo XXI", Range, c21)]),
            ("el siglo XXI.", vec![row("siglo XXI", Range, c21)]),
            ("el siglo\nXXI", vec![row("siglo\nXXI", Range, c21)]),
            ("el siglo 21", vec![row("siglo 21", Range, c21)]),
            ("el siglo veintiuno", vec![row("siglo veintiuno", Range, c21)]),
            ("el siglo 21º", vec![row("siglo 21º", Range, c21)]),
            ("el 21º siglo", vec![row("21º siglo", Range, c21)]),
            ("el siglo XX", vec![row("siglo XX", Range, c20)]),
            ("el siglo diecinueve", vec![row("siglo diecinueve", Range, c19)]),
            ("antes del siglo XXI", vec![row("antes del siglo XXI", Lt, (None, c21.0))]),
            ("desde el siglo XXI", vec![row("desde el siglo XXI", Gte, (c21.0, None))]),
            ("después del siglo XX", vec![row("después del siglo XX", Gte, (c20.1, None))]),
            ("hasta el siglo XIX", vec![row("hasta el siglo XIX", Lt, (None, c19.1))]),
            ("el siglo XXI y el siglo XX", vec![row("siglo XXI", Range, c21), row("siglo XX", Range, c20)]),
            // `y` after a spelled century may join a second mention: only
            // `y` and a unit continue the number.
            (
                "el siglo veintiuno y el siglo veinte",
                vec![row("siglo veintiuno", Range, c21), row("siglo veinte", Range, c20)],
            ),
            ("el siglo veinte y el siglo XXI", vec![row("siglo veinte", Range, c20), row("siglo XXI", Range, c21)]),
            (
                "el siglo XXI, 2005",
                vec![row("siglo XXI", Range, c21), row("2005", Range, span("2005-01-01T00:00", "2006-01-01T00:00"))],
            ),
            // No century: a numeral in mixed case or not in canonical form,
            // past the thirtieth, with a leading zero, parted by a blank
            // line, a spelled ordinal before `siglo` that may end a longer
            // one, and a Roman numeral after anything but `siglo`.
            ("el siglo Xxi", vec![]),
            ("el siglo XIIII", vec![]),
            ("el siglo XXXI", vec![]),
            ("el siglo 31", vec![]),
            // A spelled number reads whole or not at all: its tens alone
            // are no century.
            ("el siglo treinta y uno", vec![]),
            ("el siglo treinta y nueve", vec![]),
            ("el siglo veinte y uno", vec![]),
            // `un` and `una` before a noun are the article, not the
            // first century; `dos` before `mil` heads two thousand.
            ("durante el siglo una gran guerra", vec![]),
            ("en el siglo un cambio", vec![]),
            ("el siglo dos mil", vec![]),
            ("el siglo 021", vec![]),
            ("el siglo\n\nXXI", vec![]),
            ("el vigésimo primer siglo", vec![]),
            ("Luis XIV", vec![]),
        ] {
            let (got, free) = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?} free {free:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

/// The neighbours keep their readings: the English and Dutch centuries.
#[test]
fn english_and_dutch_centuries_keep_their_readings() {
    let c21 = span("2000-01-01T00:00", "2100-01-01T00:00");
    for (lang, query) in [("en", "the 21st century"), ("nl", "de 21e eeuw")] {
        let (got, _) = temporal(&analyzer(lang), query);
        assert_eq!(got, vec![(query.to_string(), QueryComparisonOp::Range, c21.0, c21.1)], "{lang} {query}");
    }
}
