//! A query's quantities come from the profile language's unit grammar
//! (#4119): a unit word reads in any case (`3 METER`, `5 KM`), and in the
//! profile language's own words (`tres metros`, `drie meter`), with or
//! without a grammar trigger word in the query. A capital `M` after an
//! amount stays a million, never metres (#4120).

use turbo_query::{Date, OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language(language)
        .build()
        .unwrap()
}

/// Every filter of `query`: a quantity as its value, unit symbol and value
/// surface, anything else by its kind.
fn filters(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<String> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .map(|f| match &f.payload {
            StructuredFilterPayload::Quantity { raw, .. } => {
                format!("{} {} `{}`", raw.decimal_text, raw.unit, &query[f.value_span.range()])
            }
            StructuredFilterPayload::Money { raw, .. } => format!("money {} {}", raw.decimal_text, raw.currency),
            StructuredFilterPayload::Temporal(_) => "temporal".to_owned(),
            StructuredFilterPayload::Place { .. } => "place".to_owned(),
            StructuredFilterPayload::Glossary(_) => "glossary".to_owned(),
            StructuredFilterPayload::Entity { .. } => "entity".to_owned(),
        })
        .collect()
}

fn check(language: &str, cases: &[(&str, &[&str])]) {
    let analyzer = analyzer(language);
    for &(query, want) in cases {
        assert_eq!(filters(&analyzer, query), want, "{language}: {query}");
    }
}

#[test]
fn an_english_unit_word_reads_in_any_case() {
    check(
        "en",
        &[
            ("3 METER", &["3 m `3 METER`"]),
            ("3 meter", &["3 m `3 meter`"]),
            ("3 Meter", &["3 m `3 Meter`"]),
            ("3 METERS", &["3 m `3 METERS`"]),
            ("4 LITER", &["4 l `4 LITER`"]),
            ("3 KILOMETER", &["3 km `3 KILOMETER`"]),
            ("5 KM", &["5 km `5 KM`"]),
            ("5 Km", &["5 km `5 Km`"]),
            ("runs under 10 KILOMETERS", &["10 km `10 KILOMETERS`"]),
        ],
    );
}

#[test]
fn a_spanish_unit_word_reads_without_a_trigger() {
    check(
        "es",
        &[
            ("3 metros", &["3 m `3 metros`"]),
            ("3 METROS", &["3 m `3 METROS`"]),
            ("3 Metros", &["3 m `3 Metros`"]),
            ("tres metros", &["3 m `tres metros`"]),
            ("TRES METROS", &["3 m `TRES METROS`"]),
            ("3 kilómetros", &["3 km `3 kilómetros`"]),
            ("4 litros", &["4 l `4 litros`"]),
            ("3 km", &["3 km `3 km`"]),
            ("5 KM", &["5 km `5 KM`"]),
            ("cinco kilos", &["5 kg `cinco kilos`"]),
        ],
    );
}

#[test]
fn a_dutch_unit_word_reads_without_a_trigger() {
    check(
        "nl",
        &[
            ("drie meter", &["3 m `drie meter`"]),
            ("DRIE METER", &["3 m `DRIE METER`"]),
            ("3 METER", &["3 m `3 METER`"]),
            ("3 Meter", &["3 m `3 Meter`"]),
            ("5 KM", &["5 km `5 KM`"]),
            ("twee liter", &["2 l `twee liter`"]),
        ],
    );
}

#[test]
fn a_capital_m_after_an_amount_is_no_metre() {
    for language in ["en", "es", "nl", "it", "pt"] {
        check(language, &[("5 M", &[]), ("5 G", &[]), ("5 T", &[]), ("5 m", &["5 m `5 m`"])]);
    }
}

/// Business days are a span of time, never an age, also where the time
/// grammar reads no window from them (#4253).
#[test]
fn a_count_of_business_days_is_no_age() {
    for language in ["es", "en", "nl"] {
        check(
            language,
            &[
                ("dentro de una hora y 2 días hábiles", &[]),
                ("dentro de una hora y un día hábil", &[]),
                ("dentro de 1 hora y 2 dias habiles", &[]),
                ("dentro de una hora, 2 días laborables", &[]),
                ("dentro de una hora y 2 dias laborales", &[]),
            ],
        );
    }
}
