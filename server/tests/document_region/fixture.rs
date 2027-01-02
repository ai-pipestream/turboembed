//! A server with a table of rates, and the layers of its answers as text.

use std::sync::Arc;

use tokio_stream::StreamExt as _;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::typed_annotation::Value;
use turbo_kserve::proto::result::{
    AnalyzePipelineRequest, CurrencySource, CurrencyUndecided, MoneyConversion, MoneyCurrency, MoneyRatesAnnotation,
    OffsetMode, TypedAnnotation, TypedDocumentResult, TypedLayer, TypedResultOptions,
};
use turbo_kserve::results::typed::round_trip_typed_document;
use turbo_kserve::{Serve, Server};
use turbo_numeric::EcbRates;

use crate::document_region::common::{Analysis, serve_with};

pub(crate) async fn serve(rates: Option<&str>) -> (Server, Analysis) {
    let exchange_rates = rates.map(|table| Arc::new(EcbRates::parse(table).unwrap()));
    serve_with(Serve { exchange_rates, ..Serve::default() }).await
}

pub(crate) fn request(text: &str, steps: &[&str]) -> AnalyzePipelineRequest {
    AnalyzePipelineRequest {
        doc_id: "region".into(),
        text: text.into(),
        offsets: OffsetMode::Utf8 as i32,
        steps: steps.iter().map(|&s| s.into()).collect(),
        typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: false }),
        ..Default::default()
    }
}

pub(crate) fn into(target: &str) -> Option<MoneyConversion> {
    Some(MoneyConversion { target_currency: target.into(), ..Default::default() })
}

pub(crate) fn least(source: CurrencySource) -> Option<MoneyCurrency> {
    Some(MoneyCurrency { least_source: source as i32, ..Default::default() })
}

pub(crate) fn home(country: &str) -> Option<MoneyCurrency> {
    Some(MoneyCurrency { home_country: country.into(), ..Default::default() })
}

/// The answer for a request: its typed result, which reads back as it is,
/// and its graph.
pub(crate) async fn ask(client: &mut Analysis, request: AnalyzePipelineRequest) -> (TypedDocumentResult, Vec<u8>) {
    let (typed, graph, failures) = answer(client, request).await;
    assert_eq!(failures, [""; 0]);
    (typed, graph)
}

/// As [`ask`], with the message of each step that failed.
pub(crate) async fn answer(
    client: &mut Analysis,
    request: AnalyzePipelineRequest,
) -> (TypedDocumentResult, Vec<u8>, Vec<String>) {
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

pub(crate) fn layer<'a>(doc: &'a TypedDocumentResult, id: &str, instance: &str) -> &'a TypedLayer {
    let found = doc.layers.iter().find(|l| l.id == id && l.instance == instance);
    found.unwrap_or_else(|| panic!("no {id}@{instance} in {:?}", ids(doc)))
}

pub(crate) fn ids(doc: &TypedDocumentResult) -> Vec<String> {
    let name = |l: &TypedLayer| if l.instance.is_empty() { l.id.clone() } else { format!("{}@{}", l.id, l.instance) };
    let mut ids: Vec<String> = doc.layers.iter().map(name).collect();
    ids.sort();
    ids
}

/// The rows of each layer, whatever the order of the steps.
pub(crate) fn rows(doc: &TypedDocumentResult) -> Vec<(String, Vec<TypedAnnotation>)> {
    let row = |r: &TypedAnnotation| TypedAnnotation { model_ref: None, ..r.clone() };
    let layer = |l: &TypedLayer| (format!("{}@{}", l.id, l.instance), l.annotations.iter().map(row).collect());
    let mut rows: Vec<_> = doc.layers.iter().map(layer).collect();
    rows.sort_by(|a: &(String, Vec<_>), b| a.0.cmp(&b.0));
    rows
}

pub(crate) fn words<'a>(doc: &'a TypedDocumentResult, row: &TypedAnnotation) -> &'a str {
    &doc.raw_text[row.spans[0].start as usize..row.spans[0].end as usize]
}

/// Each entity as `words kind country`.
pub(crate) fn entities(doc: &TypedDocumentResult, instance: &str) -> Vec<String> {
    let row = |row: &TypedAnnotation| {
        let Some(Value::Entity(entity)) = &row.value else { panic!("no entity: {row:?}") };
        format!("{} {} {}", words(doc, row), entity.kind, entity.country_code.as_deref().unwrap_or("-"))
    };
    layer(doc, "turbo:entities", instance).annotations.iter().map(row).collect()
}

/// Each vote as `country share winner mentions/words`.
pub(crate) fn votes(doc: &TypedDocumentResult) -> Vec<String> {
    let row = |row: &TypedAnnotation| {
        let Some(Value::RegionVote(vote)) = &row.value else { panic!("no vote: {row:?}") };
        let (mentions, words) = (vote.mentions.unwrap(), vote.words.unwrap());
        format!("{} {:.2} {} {mentions}/{words}", vote.country_code, vote.share, vote.winner.unwrap())
    };
    layer(doc, "turbo:regions", "").annotations.iter().map(row).collect()
}

/// What the text says of its country: the country of the dateline, the names of
/// each as `country sure/sentences+doubtful-left out`, and what it says of its origin.
pub(crate) fn evidence(doc: &TypedDocumentResult) -> (Option<String>, Vec<String>, &'static str) {
    let [TypedAnnotation { value: Some(Value::CountryEvidence(e)), .. }] =
        &layer(doc, "turbo:country-evidence", "").annotations[..]
    else {
        panic!("no evidence")
    };
    let names =
        e.names.iter().map(|n| format!("{} {}/{}+{}-{}", n.country_code, n.sure, n.sentences, n.doubtful, n.left_out));
    let origin = match (e.international_agency, e.foreign_dateline) {
        (false, false) => "",
        (true, false) => "agency",
        (false, true) => "abroad",
        (true, true) => "agency abroad",
    };
    (e.dateline_country.clone(), names.collect(), origin)
}

/// Each amount as `words = amount currency (source confidence mentions)`,
/// and a converted one with `from currency at rate of date` behind it.
pub(crate) fn money(doc: &TypedDocumentResult, instance: &str) -> Vec<String> {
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

/// Why the currency of each undecided amount is open, with the other country.
pub(crate) fn reasons(doc: &TypedDocumentResult, instance: &str) -> Vec<String> {
    let row = |row: &TypedAnnotation| {
        let Some(Value::Money(m)) = &row.value else { panic!("no amount: {row:?}") };
        assert_eq!(m.undecided.is_some(), m.currency_source == Some(CurrencySource::Default as i32), "{m:?}");
        let why = CurrencyUndecided::try_from(m.undecided?).unwrap().as_str_name();
        let why = why.trim_start_matches("CURRENCY_UNDECIDED_").to_lowercase();
        Some(m.undecided_country.as_ref().map_or(why.clone(), |country| format!("{why} {country}")))
    };
    layer(doc, "turbo:money", instance).annotations.iter().filter_map(row).collect()
}

pub(crate) fn converted(doc: &TypedDocumentResult) -> Vec<String> {
    money(doc, "converted")
}

pub(crate) fn rates(doc: &TypedDocumentResult) -> MoneyRatesAnnotation {
    match &layer(doc, "turbo:money-rates", "").annotations[..] {
        [TypedAnnotation { value: Some(Value::MoneyRates(rates)), .. }] => rates.clone(),
        other => panic!("no rates: {other:?}"),
    }
}

/// What the row of the rates has, as `target date from source, converted/no
/// rate/left out/no date`. The four are all amounts of the text.
pub(crate) fn used(doc: &TypedDocumentResult) -> String {
    let r = rates(doc);
    let date = r.date.as_deref().unwrap_or("-");
    let counts = [r.converted, r.without_rate, r.left_out, r.without_date];
    assert_eq!(counts.iter().sum::<u32>() as usize, money(doc, "").len(), "{r:?}");
    let [converted, no_rate, left_out, no_date] = counts;
    format!("{} {date} {}, {converted}/{no_rate}/{left_out}/{no_date}", r.target_currency, r.date_source)
}

/// A corrected history changes conversion provenance. The source
/// evidence stays the same through a typed response round trip.
#[tokio::test]
async fn a_reissued_quote_changes_only_the_conversion() {
    async fn response(csv: &str) -> TypedDocumentResult {
        let (server, mut client) = serve(Some(csv)).await;
        let req = AnalyzePipelineRequest {
            money_conversion: into("EUR"),
            ..request("27 January 2011. The bridge cost A$900.", &[super::CONVERTED])
        };
        let (doc, _) = ask(&mut client, req).await;
        server.stop().await;
        doc
    }
    let digest = |doc: &TypedDocumentResult, layer: &str, instance: &str| {
        let entry = doc.provenance.iter().find(|p| p.layer == layer && p.instance == instance).unwrap();
        assert_eq!(entry.provenance_digest.len(), 32);
        entry.provenance_digest.clone()
    };
    let before = response(super::RATES).await;
    let after = response(&super::RATES.replace("1.25", "2.5")).await;
    let restored = response(super::RATES).await;
    assert_eq!(converted(&before), ["A$900 = 720 EUR (written 1) from AUD at 0.8 of 2011-01-27"]);
    assert_eq!(converted(&after), ["A$900 = 360 EUR (written 1) from AUD at 0.4 of 2011-01-27"]);
    assert_eq!(converted(&before), converted(&restored));
    assert_eq!(digest(&before, "turbo:money", ""), digest(&after, "turbo:money", ""));
    for (id, instance) in [("turbo:money", "converted"), ("turbo:money-rates", "")] {
        assert_ne!(digest(&before, id, instance), digest(&after, id, instance));
        assert_eq!(digest(&before, id, instance), digest(&restored, id, instance));
    }
}
