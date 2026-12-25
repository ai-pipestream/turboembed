//! The steps from the words of a document to its country and its converted
//! money (#5091, #5083), as a client asks for them: which steps a request
//! gets, what decides the currency of an amount, and what the answer has
//! when a date, a rate or the file of rates is missing.

#![cfg(feature = "full")]

mod common;

use std::sync::Arc;

use tokio_stream::StreamExt as _;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::typed_annotation::Value;
use turbo_kserve::proto::result::{
    AnalyzePipelineRequest, CountryEvidenceAnnotation, CurrencySource, LayerErrorKind, LayerWireStatus,
    MoneyConversion, MoneyCurrency, MoneyRatesAnnotation, OffsetMode, TypedAnnotation, TypedDocumentResult, TypedLayer,
    TypedResultOptions,
};
use turbo_kserve::results::typed::round_trip_typed_document;
use turbo_kserve::{Serve, Server};
use turbo_numeric::EcbRates;

use common::{Analysis, refusal, serve_with};

/// Made-up rates, units of each currency for one euro.
const RATES: &str = "Date,USD,AUD,NZD,GBP\n2011-01-28,2,4,5,N/A\n2011-01-27,1.6,1.25,2,0.5\n";

const COUNTRY: &str = "turbo-geo:document-country";
const MONEY: &str = "turbo-numeric:document-money";
const CONVERTED: &str = "turbo-numeric:converted-money";

/// A made-up report from one country, with its date.
const REPORT: &str = "27 January 2011\n\nQueensland was under water. Farmers in Tasmania sent hay, and Perth sent \
                      nurses. Australia set A$900 aside. Each Australian household gets $50, and a shop in \
                      Norway gave \u{20AC}8.";

async fn serve(rates: Option<&str>) -> (Server, Analysis) {
    let exchange_rates = rates.map(|table| Arc::new(EcbRates::parse(table).unwrap()));
    serve_with(Serve { exchange_rates, ..Serve::default() }).await
}

fn request(text: &str, steps: &[&str]) -> AnalyzePipelineRequest {
    AnalyzePipelineRequest {
        doc_id: "region".into(),
        text: text.into(),
        offsets: OffsetMode::Utf8 as i32,
        steps: steps.iter().map(|&s| s.into()).collect(),
        typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: false }),
        ..Default::default()
    }
}

fn into(target: &str) -> Option<MoneyConversion> {
    Some(MoneyConversion { target_currency: target.into(), ..Default::default() })
}

fn least(source: CurrencySource) -> Option<MoneyCurrency> {
    Some(MoneyCurrency { least_source: source as i32, ..Default::default() })
}

fn home(country: &str) -> Option<MoneyCurrency> {
    Some(MoneyCurrency { home_country: country.into(), ..Default::default() })
}

/// The answer for a request: its typed result, which reads back as it is,
/// and its graph.
async fn ask(client: &mut Analysis, request: AnalyzePipelineRequest) -> (TypedDocumentResult, Vec<u8>) {
    let (typed, graph, failures) = answer(client, request).await;
    assert_eq!(failures, [""; 0]);
    (typed, graph)
}

/// As [`ask`], with the message of each step that failed.
async fn answer(client: &mut Analysis, request: AnalyzePipelineRequest) -> (TypedDocumentResult, Vec<u8>, Vec<String>) {
    let mut failures = Vec::new();
    let mut stream = client.analyze_document_progressive(request).await.unwrap().into_inner();
    let mut done = None;
    while let Some(event) = stream.next().await {
        match event.unwrap().event {
            Some(Event::Complete(complete)) => done = Some(complete),
            Some(Event::StepFailed(step)) => failures.push(step.failure.unwrap().message),
            _ => {}
        }
    }
    let done = done.expect("a complete event");
    let typed = done.typed.expect("the typed result");
    assert_eq!(round_trip_typed_document(&typed).unwrap(), typed);
    (typed, done.graph.to_vec(), failures)
}

fn layer<'a>(doc: &'a TypedDocumentResult, id: &str, instance: &str) -> &'a TypedLayer {
    let found = doc.layers.iter().find(|l| l.id == id && l.instance == instance);
    found.unwrap_or_else(|| panic!("no {id}@{instance} in {:?}", ids(doc)))
}

fn ids(doc: &TypedDocumentResult) -> Vec<String> {
    let name = |l: &TypedLayer| if l.instance.is_empty() { l.id.clone() } else { format!("{}@{}", l.id, l.instance) };
    let mut ids: Vec<String> = doc.layers.iter().map(name).collect();
    ids.sort();
    ids
}

/// The rows of each layer, whatever the order of the steps.
fn rows(doc: &TypedDocumentResult) -> Vec<(String, Vec<TypedAnnotation>)> {
    let row = |r: &TypedAnnotation| TypedAnnotation { model_ref: None, ..r.clone() };
    let layer = |l: &TypedLayer| (format!("{}@{}", l.id, l.instance), l.annotations.iter().map(row).collect());
    let mut rows: Vec<_> = doc.layers.iter().map(layer).collect();
    rows.sort_by(|a: &(String, Vec<_>), b| a.0.cmp(&b.0));
    rows
}

fn words<'a>(doc: &'a TypedDocumentResult, row: &TypedAnnotation) -> &'a str {
    &doc.raw_text[row.spans[0].start as usize..row.spans[0].end as usize]
}

/// Each entity as `words kind country`.
fn entities(doc: &TypedDocumentResult, instance: &str) -> Vec<String> {
    let row = |row: &TypedAnnotation| {
        let Some(Value::Entity(entity)) = &row.value else { panic!("no entity: {row:?}") };
        format!("{} {} {}", words(doc, row), entity.kind, entity.country_code.as_deref().unwrap_or("-"))
    };
    layer(doc, "turbo:entities", instance).annotations.iter().map(row).collect()
}

/// Each vote as `country share winner mentions/words`.
fn votes(doc: &TypedDocumentResult) -> Vec<String> {
    let row = |row: &TypedAnnotation| {
        let Some(Value::RegionVote(vote)) = &row.value else { panic!("no vote: {row:?}") };
        let (mentions, words) = (vote.mentions.unwrap(), vote.words.unwrap());
        format!("{} {:.2} {} {mentions}/{words}", vote.country_code, vote.share, vote.winner.unwrap())
    };
    layer(doc, "turbo:regions", "").annotations.iter().map(row).collect()
}

/// Each amount as `words = amount currency (source confidence mentions)`,
/// and a converted one with `from currency at rate of date` behind it.
fn money(doc: &TypedDocumentResult, instance: &str) -> Vec<String> {
    let row = |row: &TypedAnnotation| {
        let Some(Value::Money(m)) = &row.value else { panic!("no amount: {row:?}") };
        let mut out = format!("{} = {} {}", words(doc, row), m.plain_amount, m.currency);
        if let Some(source) = m.currency_source {
            let source = CurrencySource::try_from(source).unwrap().as_str_name();
            let source = source.trim_start_matches("CURRENCY_SOURCE_").to_lowercase();
            let names = m.currency_mentions.map_or(String::new(), |n| format!(" {n}"));
            out += &format!(" ({source} {}{names})", m.currency_confidence.unwrap());
        }
        if let (Some(from), Some(rate), Some(date)) = (&m.source_currency, &m.rate, &m.rate_date) {
            out += &format!(" from {from} at {rate} of {date}");
        }
        out
    };
    layer(doc, "turbo:money", instance).annotations.iter().map(row).collect()
}

fn converted(doc: &TypedDocumentResult) -> Vec<String> {
    money(doc, "converted")
}

fn rates(doc: &TypedDocumentResult) -> MoneyRatesAnnotation {
    match &layer(doc, "turbo:money-rates", "").annotations[..] {
        [TypedAnnotation { value: Some(Value::MoneyRates(rates)), .. }] => rates.clone(),
        other => panic!("no rates: {other:?}"),
    }
}

/// What the row of the rates has, as `target date from source, converted n,
/// no rate n, left out n`.
fn used(doc: &TypedDocumentResult) -> String {
    let r = rates(doc);
    let date = r.date.as_deref().unwrap_or("-");
    format!("{} {date} {}, {}/{}/{}", r.target_currency, r.date_source, r.converted, r.without_rate, r.left_out)
}

#[tokio::test]
async fn a_report_from_one_country_gives_its_places_its_country_and_its_money() {
    let (s, mut c) = serve(Some(RATES)).await;
    let req = AnalyzePipelineRequest { money_conversion: into("EUR"), ..request(REPORT, &[COUNTRY, CONVERTED]) };
    let (doc, _) = ask(&mut c, req).await;
    assert_eq!(
        entities(&doc, ""),
        [
            "Queensland location AU",
            "Tasmania location AU",
            "Perth location -",
            "Australia location AU",
            "Australian nationality AU",
            "Norway location NO",
        ]
    );
    assert_eq!(votes(&doc), ["AU 0.82 true 5/5", "NO 0.18 false 1/1"]);
    assert_eq!(
        money(&doc, ""),
        ["A$900 = 900 AUD (written 1)", "$50 = 50 AUD (document 0.8)", "\u{20AC}8 = 8 EUR (written 1)",]
    );
    assert_eq!(
        converted(&doc),
        [
            "A$900 = 720 EUR (written 1) from AUD at 0.8 of 2011-01-27",
            "$50 = 40 EUR (document 0.8) from AUD at 0.8 of 2011-01-27",
            "\u{20AC}8 = 8 EUR (written 1) from EUR at 1 of 2011-01-27",
        ]
    );
    assert_eq!(used(&doc), "EUR 2011-01-27 document, 3/0/0");
    s.stop().await;
}

/// The list a request names is run as if it had named what it reads from.
#[tokio::test]
async fn a_step_brings_the_steps_it_reads_from() {
    const TOKENS: &str = "turbo-tokenize:uax29-untyped";
    let (s, mut c) = serve(Some(RATES)).await;
    let plain = |steps: &[&str]| request(REPORT, steps);
    let conversion = |steps: &[&str]| AnalyzePipelineRequest { money_conversion: into("EUR"), ..plain(steps) };
    let given = |request| AnalyzePipelineRequest { money_currency: home("AU"), ..request };
    let named = [TOKENS, "turbo-geo:names", "turbo-geo:countries"];
    let voted = [&named[..], &["turbo-geo:geocode", COUNTRY]].concat();
    let dated = ["turbo-numeric:temporal", "turbo-numeric:document-date", MONEY, CONVERTED];
    let cases = [
        (plain(&["turbo-geo:countries"]), plain(&named)),
        (plain(&["turbo-geo:geocode"]), plain(&voted[..4])),
        (plain(&[COUNTRY]), plain(&voted)),
        (plain(&[MONEY]), plain(&[&voted[..], &[MONEY]].concat())),
        (conversion(&[CONVERTED]), conversion(&[&voted[..], &dated].concat())),
        // With a home country the amounts read no countries.
        (given(conversion(&[CONVERTED])), given(conversion(&dated))),
    ];
    for (short, long) in cases {
        let steps = short.steps.clone();
        let ((short, _), (long, _)) = (ask(&mut c, short).await, ask(&mut c, long).await);
        assert_eq!(rows(&short), rows(&long), "{steps:?}");
    }
    let (doc, _) = ask(&mut c, given(plain(&[MONEY]))).await;
    assert_eq!(ids(&doc), ["turbo:money", "turbo:money-sources"]);
    let guess = Some(MoneyCurrency { home_country: "AU".into(), least_source: CurrencySource::Vote as i32 });
    let (doc, _) = ask(&mut c, AnalyzePipelineRequest { money_currency: guess, ..plain(&[MONEY]) }).await;
    assert!(ids(&doc).contains(&"turbo:country-evidence".to_owned()));
    s.stop().await;
}

/// What decides the currency of a bare `$`, by what the text has and what
/// the request says.
#[tokio::test]
async fn the_strongest_evidence_of_the_level_decides_a_bare_sign() {
    const SHOP: &str = "The shop asks $50.";
    const NAMES: &str = "Queensland and New South Wales grow it. Australia sells it, and Tasmania buys it, for $50.";
    const DATELINE: &str = "OTTAWA, Jan 27 - The shop asks $50.";
    const BOTH: &str = "Australia and Canada share the cost. Australia and Canada pay $50.";
    const AGAINST: &str =
        "Queensland and New South Wales grow it. Australia sells it, and Tasmania buys it, for US$50.";
    let (vote, dateline) = (least(CurrencySource::Vote), least(CurrencySource::Dateline));
    let au_vote = Some(MoneyCurrency { home_country: "AU".into(), least_source: CurrencySource::Vote as i32 });
    let written = least(CurrencySource::Written);
    let cases = [
        (SHOP, None, "$50 = 50 USD (default 0)"),
        (SHOP, home("AU"), "$50 = 50 AUD (given 0.9)"),
        (SHOP, home("GB"), "$50 = 50 USD (default 0)"),
        ("It sells for 50 rupees.", home("PK"), "50 rupees = 50 PKR (given 0.9)"),
        ("It sells for 50 rupees.", home("AU"), "50 rupees = 50 INR (default 0)"),
        (SHOP, vote.clone(), "$50 = 50 USD (default 0)"),
        // The names of a text decide only when the request lets them.
        (NAMES, None, "$50 = 50 USD (default 0)"),
        (NAMES, dateline.clone(), "$50 = 50 USD (default 0)"),
        (NAMES, vote.clone(), "$50 = 50 AUD (vote 1 4)"),
        (NAMES, home("CA"), "$50 = 50 CAD (given 0.9)"),
        (DATELINE, None, "$50 = 50 USD (default 0)"),
        (DATELINE, dateline, "$50 = 50 CAD (dateline 0.7)"),
        (DATELINE, vote.clone(), "$50 = 50 CAD (dateline 0.7)"),
        (DATELINE, au_vote, "$50 = 50 AUD (given 0.9)"),
        (BOTH, vote.clone(), "$50 = 50 USD (default 0)"),
        (AGAINST, vote, "US$50 = 50 USD (written 1)"),
        (AGAINST, written, "US$50 = 50 USD (written 1)"),
    ];
    let (s, mut c) = serve(None).await;
    for (text, currency, want) in cases {
        let case = format!("{text} {currency:?}");
        let (doc, _) =
            ask(&mut c, AnalyzePipelineRequest { money_currency: currency, ..request(text, &[MONEY]) }).await;
        assert_eq!(money(&doc, ""), [want], "{case}");
    }
    s.stop().await;
}

/// One foreign price says nothing of the others where the text names another
/// country with a dollar, and a home country goes before it.
#[tokio::test]
async fn the_other_amounts_decide_when_no_other_country_can() {
    const MILL: &str = "The mill in Perth cost A$12 million. ";
    let (s, mut c) = serve(None).await;
    for (rest, currency, want) in [
        ("The firm will spend $45 million.", None, "AUD (document 0.8)"),
        ("The firm will spend $45 million in Ohio.", None, "USD (default 0)"),
        ("The firm will spend $45 million in Ohio.", home("US"), "USD (given 0.9)"),
        ("The firm will spend $45 million.", least(CurrencySource::Given), "USD (default 0)"),
    ] {
        let text = format!("{MILL}{rest}");
        let request = AnalyzePipelineRequest { money_currency: currency, ..request(&text, &[MONEY]) };
        let (doc, _) = ask(&mut c, request).await;
        assert_eq!(money(&doc, "")[1], format!("$45 million = 45000000 {want}"), "{text}");
    }
    s.stop().await;
}

/// `Australia's` is one token.
#[tokio::test]
async fn a_name_before_an_apostrophe_reads_back() {
    let (s, mut c) = serve(None).await;
    let (doc, _) = ask(&mut c, request("Australia's government paid A$5 million.", &[COUNTRY, MONEY])).await;
    assert_eq!(entities(&doc, ""), ["Australia location AU"]);
    s.stop().await;
}

#[tokio::test]
async fn an_even_vote_has_no_winner_and_a_text_without_a_place_no_vote() {
    let (s, mut c) = serve(None).await;
    let (doc, _) = ask(&mut c, request("Australia and Canada share the cost.", &[COUNTRY])).await;
    assert_eq!(votes(&doc), ["AU 0.50 false 1/1", "CA 0.50 false 1/1"]);
    let (doc, _) = ask(&mut c, request("The shop is shut.", &[COUNTRY])).await;
    assert_eq!((entities(&doc, ""), votes(&doc)), (vec![], vec![]));
    let evidence = |doc: &TypedDocumentResult| match &layer(doc, "turbo:country-evidence", "").annotations[..] {
        [TypedAnnotation { value: Some(Value::CountryEvidence(e)), .. }] => e.clone(),
        other => panic!("no evidence: {other:?}"),
    };
    assert_eq!(evidence(&doc), CountryEvidenceAnnotation { dateline_country: None });
    let (doc, _) = ask(&mut c, request("OTTAWA, Jan 27 - The shop is shut.", &[COUNTRY])).await;
    assert_eq!(evidence(&doc).dateline_country.as_deref(), Some("CA"));
    s.stop().await;
}

/// An amount is converted when its currency has the evidence the request
/// asks for, and the others are counted.
#[tokio::test]
async fn a_guess_is_converted_only_when_the_request_asks_for_guesses() {
    const TEXT: &str =
        "27 January 2011. A shop sold it. Australia, Queensland, Tasmania and New South Wales paid $50 or \u{20AC}8.";
    let (s, mut c) = serve(Some(RATES)).await;
    let eur = |least_source: CurrencySource| {
        Some(MoneyConversion { target_currency: "EUR".into(), least_source: least_source as i32, ..Default::default() })
    };
    const EUR: &str = "\u{20AC}8 = 8 EUR (written 1) from EUR at 1 of 2011-01-27";
    const VOTED: &str = "$50 = 40 EUR (vote 1 4) from AUD at 0.8 of 2011-01-27";
    const USUAL: &str = "$50 = 31.25 EUR (default 0) from USD at 0.625 of 2011-01-27";
    let vote = || least(CurrencySource::Vote);
    let cases = [
        (None, into("EUR"), vec![EUR], "1/0/1"),
        (vote(), into("EUR"), vec![VOTED, EUR], "2/0/0"),
        (vote(), eur(CurrencySource::Given), vec![EUR], "1/0/1"),
        (None, eur(CurrencySource::Default), vec![USUAL, EUR], "2/0/0"),
    ];
    for (money_currency, money_conversion, want, counts) in cases {
        let case = format!("{money_currency:?} {money_conversion:?}");
        let req = AnalyzePipelineRequest { money_currency, money_conversion, ..request(TEXT, &[CONVERTED]) };
        let (doc, _) = ask(&mut c, req).await;
        assert_eq!(converted(&doc), want, "{case}");
        assert_eq!(used(&doc), format!("EUR 2011-01-27 document, {counts}"), "{case}");
    }
    // Every amount is converted when the money step may take the default.
    let (money_currency, money_conversion) = (least(CurrencySource::Default), into("EUR"));
    let bare = request("27 January 2011. It cost $50.", &[CONVERTED]);
    let (doc, _) = ask(&mut c, AnalyzePipelineRequest { money_currency, money_conversion, ..bare }).await;
    assert_eq!(converted(&doc), [USUAL]);
    s.stop().await;
}

/// The date is the document's, then the request's, and without either no
/// amount is converted: the rate of today is wrong for an old document.
#[tokio::test]
async fn the_date_and_the_rate_of_a_conversion_or_why_there_is_none() {
    const TEXT: &str = "The farm sold \u{20AC}8 of hay and GBP 5 of milk.";
    let (s, mut c) = serve(Some(RATES)).await;
    let dated = format!("{TEXT} It was 27 January 2011.");
    let conversion = |target: &str, date: &str, round: bool| MoneyConversion {
        target_currency: target.into(),
        date_for_undated: date.into(),
        round_to_minor_unit: round,
        ..Default::default()
    };
    let published =
        |date: &str| MoneyConversion { publication_date: date.into(), ..conversion("USD", "2011-01-27", false) };
    const HAY: &str = "\u{20AC}8 = 12.8 USD (written 1) from EUR at 1.6 of 2011-01-27";
    const MILK: &str = "GBP 5 = 16 USD (written 1) from GBP at 3.2 of 2011-01-27";
    let cases = [
        (TEXT, conversion("USD", "", false), vec![], "USD - none, 0/0/0"),
        (TEXT, conversion("USD", "2011-01-27", false), vec![HAY, MILK], "USD 2011-01-27 request, 2/0/0"),
        // The date of the document goes before the one of the request.
        (&dated, conversion("USD", "2011-01-28", false), vec![HAY, MILK], "USD 2011-01-27 document, 2/0/0"),
        // And the day of publication before both.
        (
            &dated,
            published("2011-01-28"),
            vec!["\u{20AC}8 = 16 USD (written 1) from EUR at 2 of 2011-01-28"],
            "USD 2011-01-28 publication, 1/1/0",
        ),
        // The table has no pound on the 28th, and no day in 2012 or 2010.
        (
            TEXT,
            conversion("USD", "2011-01-28", false),
            vec!["\u{20AC}8 = 16 USD (written 1) from EUR at 2 of 2011-01-28"],
            "USD 2011-01-28 request, 1/1/0",
        ),
        (TEXT, conversion("USD", "2012-01-27", false), vec![], "USD 2012-01-27 request, 0/2/0"),
        (TEXT, conversion("USD", "2010-01-27", false), vec![], "USD 2010-01-27 request, 0/2/0"),
        // A Sunday has the rates of the Friday before it.
        (
            TEXT,
            conversion("EUR", "2011-01-30", false),
            vec!["\u{20AC}8 = 8 EUR (written 1) from EUR at 1 of 2011-01-28"],
            "EUR 2011-01-30 request, 1/1/0",
        ),
        // Seven yen and the like: a currency the table does not have.
        (TEXT, conversion("JPY", "2011-01-27", false), vec![], "JPY 2011-01-27 request, 0/2/0"),
    ];
    for (text, money_conversion, want, row) in cases {
        let case = format!("{money_conversion:?}");
        let req = AnalyzePipelineRequest { money_conversion: Some(money_conversion), ..request(text, &[CONVERTED]) };
        let (doc, _) = ask(&mut c, req).await;
        assert_eq!(
            (converted(&doc), used(&doc).as_str()),
            (want.iter().map(|w| w.to_string()).collect(), row),
            "{case}"
        );
        // The amounts of the text are there in each case.
        assert_eq!(money(&doc, "").len(), 2, "{case}");
    }
    let round = |on| AnalyzePipelineRequest {
        money_conversion: Some(conversion("GBP", "2011-01-27", on)),
        ..request("It cost US$1.", &[CONVERTED])
    };
    let mut amounts = Vec::new();
    for on in [false, true] {
        amounts.extend(converted(&ask(&mut c, round(on)).await.0));
    }
    assert_eq!(
        amounts,
        [
            "US$1 = 0.3125 GBP (written 1) from USD at 0.3125 of 2011-01-27",
            "US$1 = 0.31 GBP (written 1) from USD at 0.3125 of 2011-01-27",
        ]
    );
    s.stop().await;
}

#[tokio::test]
async fn without_the_file_of_rates_the_conversion_fails_and_the_other_steps_answer() {
    let (s, mut c) = serve(None).await;
    let req = AnalyzePipelineRequest { money_conversion: into("EUR"), ..request(REPORT, &[COUNTRY, CONVERTED]) };
    let (doc, _, failures) = answer(&mut c, req).await;
    assert_eq!(
        failures,
        ["step 'turbo-numeric:converted-money' failed: the server has no exchange rates; its operator gives it a \
          file of them with --exchange-rates"]
    );
    for (id, instance) in [("turbo:money", "converted"), ("turbo:money-rates", "")] {
        let failed = layer(&doc, id, instance);
        assert_eq!(failed.status, LayerWireStatus::Failed as i32, "{id}");
        let error = failed.error.as_ref().unwrap();
        assert_eq!(error.kind, LayerErrorKind::Unconfigured as i32, "{id}");
        assert_eq!(error.turbo_code, turbo_kserve::api::TURBO_E_INVALID_STATE, "{id}");
        assert_eq!(error.annotator, CONVERTED, "{id}");
        assert!(failed.annotations.is_empty());
    }
    assert_eq!((votes(&doc).len(), money(&doc, "").len()), (2, 3));
    s.stop().await;
}

#[tokio::test]
async fn a_request_the_steps_cannot_run_is_refused_with_its_field() {
    let (s, mut c) = serve(Some(RATES)).await;
    let conversion = |target: &str, date: &str, least_source: i32| {
        Some(MoneyConversion {
            target_currency: target.into(),
            date_for_undated: date.into(),
            least_source,
            ..Default::default()
        })
    };
    let published = |date: &str| {
        Some(MoneyConversion { target_currency: "EUR".into(), publication_date: date.into(), ..Default::default() })
    };
    let currency = |home: &str, least_source: i32| Some(MoneyCurrency { home_country: home.into(), least_source });
    let cases = [
        (CONVERTED, None, None, "turbo-numeric:converted-money requires money_conversion"),
        (MONEY, None, into("EUR"), "money_conversion is set but the steps do not include"),
        (CONVERTED, None, conversion("", "", 0), "money_conversion.target_currency must be an ISO 4217 code"),
        (CONVERTED, None, conversion("euro", "", 0), "money_conversion.target_currency must be an ISO 4217 code"),
        (CONVERTED, None, conversion("EUR", "27/1/2011", 0), "money_conversion.date_for_undated must be a date"),
        (CONVERTED, None, conversion("EUR", "2011-02-30", 0), "money_conversion.date_for_undated must be a date"),
        (CONVERTED, None, published("27 January 2011"), "money_conversion.publication_date must be a date"),
        // Codes are in capital letters, those of a currency and a country.
        (CONVERTED, None, conversion("eur", "", 0), "money_conversion.target_currency must be an ISO 4217 code"),
        (MONEY, currency("au", 0), None, "money_currency.home_country must be the ISO 3166-1 code"),
        (MONEY, currency("ZZ", 0), None, "money_currency.home_country must be the ISO 3166-1 code"),
        (MONEY, currency("UK", 0), None, "the code of the United Kingdom is GB"),
        (CONVERTED, None, conversion("EUR", "", 99), "money_conversion.least_source is no CurrencySource"),
        (MONEY, currency("A1", 0), None, "money_currency.home_country must be the ISO 3166-1 code"),
        (MONEY, currency("Australia", 0), None, "money_currency.home_country must be the ISO 3166-1 code"),
        (MONEY, currency("", 99), None, "money_currency.least_source is no CurrencySource"),
        (COUNTRY, currency("AU", 0), None, "money_currency is set but no step of the request"),
        ("turbo-numeric:money", currency("AU", 0), None, "money_currency is set but no step of the request"),
    ];
    for (step, money_currency, money_conversion, want) in cases {
        let req = AnalyzePipelineRequest { money_currency, money_conversion, ..request(REPORT, &[step]) };
        let refused = c.analyze_document_progressive(req).await.expect_err(want);
        assert_eq!(refusal(&refused), (tonic::Code::InvalidArgument, turbo_kserve::api::TURBO_E_INVALID_ARGUMENT));
        assert!(refused.message().contains(want), "{want}: {refused:?}");
    }
    s.stop().await;
}

/// `US` is a country and `us` is not, so the steps read the text before
/// its case is folded, and answer in the source text.
#[tokio::test]
async fn a_folded_text_gives_the_same_answer() {
    const FOLD: &str = "turbo:normalize:case-fold";
    let (s, mut c) = serve(Some(RATES)).await;
    let text = REPORT.replace("Each", "Tell us all, gro\u{DF} or small, how each");
    let req = |steps: &[&str]| AnalyzePipelineRequest {
        money_conversion: into("EUR"),
        money_currency: least(CurrencySource::Vote),
        ..request(&text, steps)
    };
    let (plain, _) = ask(&mut c, req(&[COUNTRY, CONVERTED])).await;
    let (folded, _) = ask(&mut c, req(&[FOLD, COUNTRY, CONVERTED])).await;
    assert_eq!(entities(&folded, ""), entities(&plain, ""));
    assert_eq!(votes(&folded), votes(&plain));
    assert_eq!(money(&folded, ""), money(&plain, ""));
    assert_eq!(converted(&folded), converted(&plain));
    assert_eq!(converted(&plain).len(), 3);
    // A normalizer behind the fold works on the text with its case for the
    // money step alone too: here it makes the full-width sign a `$`.
    let wide = request("The shop asks \u{FF04}50.", &[FOLD, "turbo:normalize:unicode-form", MONEY]);
    let (one, _) = ask(&mut c, AnalyzePipelineRequest { money_currency: home("AU"), ..wide }).await;
    assert_eq!(money(&one, ""), ["\u{FF04}50 = 50 AUD (given 0.9)"]);
    // The amounts are stored on the source text, so what reads them behind
    // the step finds them there.
    assert_eq!(layer(&one, "turbo:money", "").native_view, Some(0));
    assert_eq!(layer(&one, "turbo:money-sources", "").native_view, Some(0));
    // The amounts wait for the countries, whatever the order of the list.
    let late = request("The mill in Perth cost A$12. A pole cost $5.", &[FOLD, MONEY, COUNTRY]);
    let (doc, _) = ask(&mut c, late).await;
    assert_eq!(money(&doc, "")[1], "$5 = 5 AUD (document 0.8)");
    s.stop().await;
}

/// A second request on a stored graph reads the layers it has.
#[tokio::test]
async fn a_stored_graph_gives_the_next_request_its_layers() {
    let (s, mut c) = serve(Some(RATES)).await;
    let vote = least(CurrencySource::Vote);
    let first = AnalyzePipelineRequest { money_currency: vote.clone(), ..request(REPORT, &[MONEY]) };
    let (stored, graph) = ask(&mut c, first).await;
    let steps = ["turbo-numeric:temporal", CONVERTED];
    let next = AnalyzePipelineRequest { initial_graph: graph, money_conversion: into("EUR"), ..request("", &steps) };
    let (doc, _) = ask(&mut c, next).await;
    assert_eq!(money(&doc, ""), money(&stored, ""));
    assert_eq!(votes(&doc), votes(&stored));
    assert_eq!(converted(&doc).len(), 3);
    assert_eq!(converted(&doc)[1], "$50 = 40 EUR (document 0.8) from AUD at 0.8 of 2011-01-27");
    s.stop().await;
}

/// The layers of a stored graph are read as those of the same request are:
/// the countries, what decided a currency, and entities of another step.
#[tokio::test]
async fn each_stored_layer_is_read() {
    const TEXT: &str = "27 January 2011. The mill in Perth cost A$12. A pole cost $5.";
    let (s, mut c) = serve(Some(RATES)).await;
    let next = |graph, steps: &[&str], money_conversion| AnalyzePipelineRequest {
        initial_graph: graph,
        money_conversion,
        ..request("", steps)
    };
    let (_, graph) = ask(&mut c, request(TEXT, &[COUNTRY])).await;
    let (doc, _) = ask(&mut c, next(graph, &[MONEY], None)).await;
    assert_eq!(money(&doc, "")[1], "$5 = 5 AUD (document 0.8)");
    // A bare sign without evidence is left out.
    let (_, graph) = ask(&mut c, request("A pole cost $5 in Ohio. It was 27 January 2011.", &[MONEY])).await;
    let (doc, _) = ask(&mut c, next(graph, &[CONVERTED], into("EUR"))).await;
    assert_eq!(used(&doc), "EUR 2011-01-27 document, 0/0/1");
    // The country step leaves the entities of the document as they are.
    let (_, graph) = ask(&mut c, request(TEXT, &["turbo-tokenize:uax29-untyped", "turbo-geo:names"])).await;
    let (doc, _) = ask(&mut c, next(graph, &["turbo-geo:countries"], None)).await;
    assert_eq!(entities(&doc, ""), ["Perth location -"]);
    assert_eq!(entities(&doc, "countries"), ["Perth location -"]);
    s.stop().await;
}

/// The merged layer has the names that are places. A nationality word and a
/// doubtful name stay in the layer of the country step.
#[tokio::test]
async fn the_merged_entities_have_no_nationality_and_no_doubtful_name() {
    let (s, mut c) = serve(None).await;
    let text = "Reading is fun for an Australian. Norway paid $50.";
    let steps = ["turbo-tokenize:uax29-untyped", "turbo-geo:countries", "turbo-namefind:rule-entities"];
    let (doc, _) = ask(&mut c, request(text, &steps)).await;
    assert_eq!(entities(&doc, ""), ["Norway location -", "$50 money -"]);
    let own = entities(&doc, "countries");
    assert_eq!(own, ["Reading location -", "Australian nationality AU", "Norway location NO"]);
    s.stop().await;
}
