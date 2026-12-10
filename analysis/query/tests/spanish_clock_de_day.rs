//! Query windows that re-parse a Spanish clock before a spelled cardinal.
//! The grammar refusal in #3349 has to show up on the filter, and a spelled
//! day after `del` has to stay a date when the window includes it.

use turbo_analysis_layers::TimeKind;
use turbo_query::{Date, OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2024, 1, 1).unwrap())
        .build()
        .unwrap()
}

fn expect(analyzer: &OnePassQueryAnalyzer, query: &str, want: &[(&str, TimeKind, &str)]) {
    let plan = analyzer.analyze(query).unwrap();
    let got: Vec<_> = plan
        .filters
        .iter()
        .map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
            let start = query.find(&f.surface).unwrap_or_else(|| panic!("surface missing from {query}"));
            assert_eq!(f.span.range(), start..start + f.surface.len(), "{query}");
            assert_eq!(&query[f.span.range()], f.surface, "{query}");
            (f.surface.as_str(), t.kind, t.value_text.as_str())
        })
        .collect();
    assert_eq!(got, want, "{query}");
}

#[test]
fn query_windows_keep_spelled_cardinals_off_the_clock_day() {
    let analyzer = analyzer();
    expect(&analyzer, "a las 6:30 de dos dosis", &[("6:30", TimeKind::Time, "T06:30")]);
    expect(&analyzer, "a las 6 de una hoy", &[("6", TimeKind::Time, "T06"), ("hoy", TimeKind::Date, "2024-01-01")]);
    expect(&analyzer, "hoy a las 6 de una cirugía", &[("hoy a las 6", TimeKind::DateTime, "2024-01-01T06")]);
    expect(
        &analyzer,
        "a las 6 del quince hoy",
        &[("6 del quince", TimeKind::DateTime, "XXXX-XX-15T06"), ("hoy", TimeKind::Date, "2024-01-01")],
    );
    expect(
        &analyzer,
        "mañana a las 6:30 de dos dosis",
        &[("mañana a las 6:30", TimeKind::DateTime, "2024-01-02T06:30")],
    );
    expect(&analyzer, "desde las siete de dieciséis dosis", &[("desde las siete", TimeKind::TimeRange, "T07")]);
}
