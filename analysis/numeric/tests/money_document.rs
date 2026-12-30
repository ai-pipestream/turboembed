//! The conversion step that keeps the rate and the date of each amount.

mod money_common;

use money_common::{cur, day, load};
use turbo_analysis::export::{Codecs, DocumentGraph, export, import};
use turbo_analysis::{Analyzer, Annotator, Document, Ix, Key, KeyId, Provenance, View, ViewId};
use turbo_analysis_layers::export::register_codecs;
use turbo_analysis_layers::{CountryEvidence, CountryNames, CurrencySource, RegionCode};
use turbo_numeric::{
    CONVERTED_MONEY, ConversionDate, DocumentDate, DocumentDateSelector, DocumentMoneyAnnotator,
    DocumentMoneyConverter, EcbRates, Money, MoneyExtractor, MoneyRates, NO_RATES, TemporalExtractor,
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

/// As [`run`], with the step that says what decided each currency.
fn run_decided(money: DocumentMoneyAnnotator, converter: Converter, text: &str) -> (Vec<String>, u32) {
    let (amounts, rates) = run_counted(money, converter, text);
    assert_eq!(rates.without_date, 0);
    (amounts, rates.left_out)
}

fn run_counted(money: DocumentMoneyAnnotator, converter: Converter, text: &str) -> (Vec<String>, MoneyRates) {
    let countries = Key::<CountryEvidence>::DEFAULT;
    let steps = Analyzer::builder().given(countries).add(TemporalExtractor::new()).add(DocumentDateSelector);
    let analyzer = steps.add(money).step(converter.bound()).build().unwrap();
    let mut doc = Document::new(text);
    // The text names Australia twice.
    let names = vec![CountryNames {
        country: RegionCode::parse("AU").unwrap(),
        sure: 2,
        sentences: 2,
        doubtful: 0,
        left_out: 0,
    }];
    let evidence = CountryEvidence { names, ..Default::default() };
    doc.add(&countries, evidence, Provenance::by("test")).unwrap();
    analyzer.run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
    let (converted, rates) = (doc.get_key(&CONVERTED_MONEY).unwrap(), doc.get::<MoneyRates>().unwrap());
    let amounts = converted.spans.iter().map(|(ix, _)| converted.amount(ix).to_plain_string());
    let counts = rates.rows() as u32 + rates.without_rate + rates.left_out + rates.without_date;
    assert_eq!(counts as usize, doc.get::<Money>().unwrap().spans.len(), "each amount has one count: {text}");
    // The counts cross the document graph.
    let mut codecs = Codecs::new();
    register_codecs(&mut codecs);
    let back = import(&export(&doc, &codecs).unwrap(), &codecs).unwrap();
    let back = back.get::<MoneyRates>().unwrap();
    assert_eq!((back.left_out, back.without_date), (rates.left_out, rates.without_date));
    assert_eq!((back.least, back.least_deciding), (rates.least, rates.least_deciding));
    (amounts.collect(), rates.clone())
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

/// The first full date of a text can be another day than the one it is from.
#[test]
fn the_day_of_publication_goes_before_the_dates_of_the_text() {
    let text = "SYDNEY, July 13 - Orex, founded on 10 July 2026, paid AUD 700 for the bridge.";
    let own = convert(to("USD"), text).1;
    assert_eq!(own.as_of, ConversionDate::Document(day("2026-07-10")));
    let (monday, friday) = (Some(day("2026-07-13")), Some(day("2026-07-10")));
    let published = to("USD").with_publication_date(monday).with_date_for_undated(friday);
    for text in [text, "It paid AUD 700 for the bridge."] {
        let (rows, rates) = convert(published.clone(), text);
        assert_eq!(rows, ["500 USD @ 0.7142857142857143 of 2026-07-13"], "{text}");
        assert_eq!(rates.as_of, ConversionDate::Published(day("2026-07-13")), "{text}");
    }
}

#[test]
fn with_no_date_nothing_is_converted_and_the_record_shows_it() {
    let (rows, rates) = convert(to("USD"), "The bridge cost AUD 700.");
    assert!(rows.is_empty());
    assert_eq!((rates.as_of, rates.without_rate, rates.without_date), (ConversionDate::None, 0, 1));
    // One without a sure currency is not converted with a date either.
    let text = "The bridge cost A$700, US$5, CHF 9 and $8.";
    let money = || DocumentMoneyAnnotator::new().with_least_source(CurrencySource::Written);
    let (rows, rates) = run_counted(money(), to("USD"), text);
    assert_eq!((rows.len(), rates.without_date, rates.left_out, rates.without_rate), (0, 3, 1, 0));
    let dated = to("USD").with_publication_date(Some(day("2026-07-13")));
    let (rows, rates) = run_counted(money(), dated, text);
    assert_eq!((rows.len(), rates.without_date, rates.left_out, rates.without_rate), (2, 0, 1, 1));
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
fn amounts_of_another_view_are_refused() {
    let doc = Document::new("The bridge cost AUD 700.");
    let run = |view| {
        let input = (doc.get::<View>().unwrap(), &Money::new(view), &DocumentDate::default(), None);
        to("USD").annotate(input).map(|_| ())
    };
    assert!(run(ViewId::SOURCE).is_ok());
    assert!(run(ViewId(1)).unwrap_err().to_string().contains("the amounts are in another view"));
}

#[test]
fn an_amount_whose_currency_is_a_guess_is_left_out_unless_asked_for() {
    let money = DocumentMoneyAnnotator::new;
    let bare = "13 July 2026. The bridge cost $700 and 7 AUD.";
    // Written, and read as US dollars for want of anything better.
    assert_eq!(run_decided(money().with_least_source(CurrencySource::Written), to("AUD"), bare), (vec!["7".into()], 1));
    // `7 AUD` after `$700` says nothing of it.
    assert_eq!(run_decided(money(), to("AUD"), bare), (vec!["7".into()], 1));
    let all = to("AUD").with_least_source(CurrencySource::Default);
    assert_eq!(run_decided(money(), all, bare), (vec!["980".into(), "7".into()], 0));
    // The document and the caller are evidence enough.
    let carried = "13 July 2026. The bridge cost A$7 and the paint $14.";
    assert_eq!(run_decided(money(), to("USD"), carried), (vec!["5".into(), "10".into()], 0));
    let written = to("USD").with_least_source(CurrencySource::Written);
    assert_eq!(run_decided(money(), written, carried), (vec!["5".into()], 1));
    let home = money().with_home(RegionCode::parse("AU").ok());
    assert_eq!(run_decided(home, to("USD"), "13 July 2026. The bridge cost $7."), (vec!["5".into()], 0));
    // Without the layer that says what decided a currency, as behind the plain
    // step, the amount says it or nothing does.
    let (rows, rates) = convert(to("AUD"), "13 July 2026. The bridge cost $700, 7 AUD and 700 dollars.");
    assert_eq!((rows, rates.left_out), (vec!["7 AUD @ 1 of 2026-07-13".into()], 2));
    assert_eq!((rates.least, rates.least_deciding), (CurrencySource::Document, None));
    // The two that the caller asks for are in the record.
    let (least, deciding) = (CurrencySource::Default, CurrencySource::Vote);
    let rates = run_counted(money().with_least_source(deciding), to("AUD").with_least_source(least), bare).1;
    assert_eq!((rates.least, rates.least_deciding), (least, Some(deciding)));
    // In a document without a date too.
    assert_eq!(run_decided(money(), to("AUD"), "The bridge cost $700."), (vec![], 1));
}

#[test]
fn the_rates_cross_the_document_graph() {
    let mut codecs = Codecs::new();
    register_codecs(&mut codecs);
    let texts =
        ["12 July 2026. It cost AUD 900, CHF 5 and USD 1.", "It cost AUD 900.", "10 July 2026. No bridge was sold."];
    let published = to("USD").with_publication_date(Some(day("2026-07-13")));
    let undated = to("USD").with_date_for_undated(Some(day("2026-07-13")));
    let steps = [to("USD"), published, undated];
    for (step, text) in steps.iter().flat_map(|step| texts.map(|text| (step, text))) {
        let (doc, _) = run(step.clone(), text);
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
    let all = [
        to("USD"),
        to("EUR"),
        day_given,
        to("USD").with_publication_date(Some(day("1970-01-01"))),
        to("USD").with_minor_unit_rounding(true),
        to("USD").with_least_source(CurrencySource::Vote),
        to("USD").with_least_source(CurrencySource::Given),
    ];
    let mut hashes: Vec<u64> = all.iter().map(Annotator::config_hash).collect();
    hashes.sort_unstable();
    hashes.dedup();
    assert_eq!(hashes.len(), all.len());
}

/// A new export may correct a past day even when its date stays put.
#[test]
fn a_corrected_history_changes_the_document_conversion_provenance() {
    use std::sync::Arc;
    let pipeline = |csv: &str| {
        let rates = Arc::new(load(csv));
        Analyzer::builder()
            .add(TemporalExtractor::new())
            .add(DocumentDateSelector)
            .add(MoneyExtractor::default())
            .step(DocumentMoneyConverter::new(Some(rates), cur("USD")).bound())
            .build()
            .unwrap()
    };
    let amount = |doc: &Document| doc.get_key(&CONVERTED_MONEY).unwrap().amount(Ix::new(0)).to_plain_string();
    let mut doc = Document::new("Sunday, 12 July 2026. The bridge cost AUD 900.");
    pipeline(RATES).analyze_incremental(&mut doc).unwrap();
    assert_eq!(amount(&doc), "600");
    let provenance = |doc: &Document| {
        [CONVERTED_MONEY.id(), Key::<MoneyRates>::DEFAULT.id()].map(|key| doc.provenance_digest(key).unwrap())
    };
    let first = provenance(&doc);
    pipeline(RATES).analyze_incremental(&mut doc).unwrap();
    assert_eq!(provenance(&doc), first);
    let corrected = RATES.replace("1.2000", "1.5000");
    pipeline(&corrected).analyze_incremental(&mut doc).unwrap();
    assert_eq!(amount(&doc), "750");

    assert_eq!(doc.get::<MoneyRates>().unwrap().rate(0).to_plain_string(), "0.8333333333333333");
    for (before, after) in first.into_iter().zip(provenance(&doc)) {
        assert_ne!(before, after);
    }
    pipeline(RATES).analyze_incremental(&mut doc).unwrap();
    assert_eq!(amount(&doc), "600");
    assert_eq!(provenance(&doc), first);
}
