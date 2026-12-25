//! The conversion step that keeps the rate and the date of each amount.

mod money_common;

use money_common::{cur, day, load};
use turbo_analysis::export::{Codecs, DocumentGraph, export, import};
use turbo_analysis::{Analyzer, Annotator, Document, Ix, Key, KeyId};
use turbo_analysis_layers::export::register_codecs;
use turbo_numeric::{
    CONVERTED_MONEY, ConversionDate, DocumentDateSelector, DocumentMoneyConverter, EcbRates, Money, MoneyExtractor,
    MoneyRates, NO_RATES, TemporalExtractor,
};

/// Friday 10 July and Monday 13 July 2026.
const RATES: &str = "Date,USD,AUD,JPY,\n2026-07-13,1.2500,1.7500,170.00,\n2026-07-10,1.2000,1.8000,168.00,\n";

type Converter = DocumentMoneyConverter<EcbRates>;

fn to(target: &str) -> Converter {
    DocumentMoneyConverter::new(Some(load(RATES)), cur(target))
}

fn run(converter: Converter, text: &str) -> (Document, Result<(), turbo_analysis::Error>) {
    let analyzer = Analyzer::builder()
        .add(TemporalExtractor::new())
        .add(DocumentDateSelector)
        .add(MoneyExtractor::default())
        .step(converter.bound())
        .build()
        .unwrap();
    let mut doc = Document::new(text);
    let result = analyzer.run(std::slice::from_mut(&mut doc)).remove(0);
    (doc, result)
}

/// The converted amounts of `text` as `amount currency @ rate of day`, and
/// the record of the document.
fn convert(converter: Converter, text: &str) -> (Vec<String>, MoneyRates) {
    let (doc, result) = run(converter, text);
    result.unwrap();
    let rates = doc.get::<MoneyRates>().unwrap().clone();
    let (money, converted) = (doc.get::<Money>().unwrap(), doc.get_key(&CONVERTED_MONEY).unwrap());
    let row = |i: usize| {
        let ix = Ix::new(i as u32);
        let source = money.spans.iter().find(|&(_, span)| span == converted.spans.get(ix)).unwrap().0;
        assert_eq!(money.currency[source.get()], rates.from[i]);
        let (amount, currency) = (converted.amount(ix).to_plain_string(), converted.currency[i]);
        format!("{amount} {currency} @ {} of {}", rates.rate(i).to_plain_string(), rates.published[i])
    };
    let rows = (0..rates.rows()).map(row).collect();
    assert_eq!(rates.rows(), converted.spans.len());
    (rows, rates)
}

#[test]
fn each_amount_keeps_its_rate_and_the_day_of_it() {
    let text = "Sunday, 12 July 2026. The bridge cost AUD 900, CHF 20 for paint and USD 1.50 for a stamp.";
    let (rows, rates) = convert(to("USD"), text);
    // The rates of a weekend are those of the Friday before it.
    assert_eq!(rows, ["600 USD @ 0.6666666666666667 of 2026-07-10", "1.50 USD @ 1 of 2026-07-10"]);
    assert_eq!(rates.as_of, ConversionDate::Document(day("2026-07-12")));
    assert_eq!(rates.from, [cur("AUD"), cur("USD")]);
    assert_eq!((rates.target, rates.without_rate), (cur("USD"), 1), "there is no rate for CHF");
}

#[test]
fn a_given_date_is_for_a_document_without_its_own() {
    let monday = Some(day("2026-07-13"));
    let (rows, rates) = convert(to("USD").with_date_for_undated(monday), "The bridge cost AUD 700.");
    assert_eq!(rows, ["500 USD @ 0.7142857142857143 of 2026-07-13"]);
    assert_eq!(rates.as_of, ConversionDate::Given(day("2026-07-13")));

    let dated = "10 July 2026. The bridge cost AUD 900.";
    let (rows, rates) = convert(to("USD").with_date_for_undated(monday), dated);
    assert_eq!(rows, ["600 USD @ 0.6666666666666667 of 2026-07-10"]);
    assert_eq!(rates.as_of, ConversionDate::Document(day("2026-07-10")));
}

#[test]
fn with_no_date_nothing_is_converted_and_the_record_shows_it() {
    let (rows, rates) = convert(to("USD"), "The bridge cost AUD 700.");
    assert!(rows.is_empty());
    assert_eq!((rates.as_of, rates.without_rate), (ConversionDate::None, 0));
}

#[test]
fn an_amount_of_a_day_before_the_table_has_no_rate() {
    let (rows, rates) = convert(to("USD"), "1 March 1990. The bridge cost AUD 700.");
    assert!(rows.is_empty());
    assert_eq!((rates.as_of, rates.without_rate), (ConversionDate::Document(day("1990-03-01")), 1));
}

#[test]
fn amounts_are_rounded_when_asked_and_rates_are_not() {
    let text = "13 July 2026. The bridge cost AUD 123.";
    assert_eq!(convert(to("USD"), text).0, ["87.85714285714286 USD @ 0.7142857142857143 of 2026-07-13"]);
    let rounded = |target| convert(to(target).with_minor_unit_rounding(true), text).0;
    assert_eq!(rounded("USD"), ["87.86 USD @ 0.7142857142857143 of 2026-07-13"]);
    assert_eq!(rounded("JPY"), ["11949 JPY @ 97.14285714285714 of 2026-07-13"]);
}

#[test]
fn without_a_table_of_rates_the_step_fails_and_the_others_run() {
    let (doc, result) = run(DocumentMoneyConverter::new(None, cur("USD")), "10 July 2026. It cost AUD 900.");
    assert!(result.unwrap_err().to_string().contains(NO_RATES));
    assert_eq!(doc.get::<Money>().unwrap().spans.len(), 1);
    for key in [CONVERTED_MONEY.id(), Key::<MoneyRates>::DEFAULT.id()] {
        let failed = matches!(doc.status(key), Some(turbo_analysis::Status::Failed(_)));
        assert!(failed, "{key}");
    }
}

#[test]
fn the_rates_cross_the_document_graph() {
    let mut codecs = Codecs::new();
    register_codecs(&mut codecs);
    let texts =
        ["12 July 2026. It cost AUD 900, CHF 5 and USD 1.", "It cost AUD 900.", "10 July 2026. No bridge was sold."];
    for text in texts {
        let (doc, _) = run(to("USD"), text);
        let bytes = export(&doc, &codecs).unwrap().to_bytes().unwrap();
        let back = import(&DocumentGraph::from_bytes(&bytes).unwrap(), &codecs).unwrap();
        assert_eq!(export(&back, &codecs).unwrap().to_bytes().unwrap(), bytes, "{text}");
        let (a, b) = (doc.get::<MoneyRates>().unwrap(), back.get::<MoneyRates>().unwrap());
        assert_eq!((a.target, a.as_of, a.without_rate, &a.from), (b.target, b.as_of, b.without_rate, &b.from));
        assert_eq!((&a.scale, &a.published), (&b.scale, &b.published));
        let on: Vec<KeyId> = back.made_on(Key::<MoneyRates>::DEFAULT.id()).to_vec();
        assert_eq!(on.contains(&CONVERTED_MONEY.id()), a.rows() > 0, "{text}");
    }
}

#[test]
fn the_configuration_hash_has_every_option() {
    let day_given = to("USD").with_date_for_undated(Some(day("1970-01-01")));
    let all = [to("USD"), to("EUR"), day_given, to("USD").with_minor_unit_rounding(true)];
    let mut hashes: Vec<u64> = all.iter().map(Annotator::config_hash).collect();
    hashes.sort_unstable();
    hashes.dedup();
    assert_eq!(hashes.len(), all.len());
}
