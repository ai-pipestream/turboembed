//! The vote for a document's country and its money (`Regions`,
//! `CountryEvidence`, `Money`, `MoneySources`, `MoneyRates`): each amount with
//! its currency, what decided that, and for a converted amount the rate.

use std::any::TypeId;

use turbo_analysis::{Annotator, Ix, Key, KeyId, Layer, Span};
use turbo_analysis_layers::{
    CONVERTED_MONEY, ConversionDate, CountryEvidence, Money, MoneyRates, MoneySources, RegionCode, Regions, Undecided,
};
use turbo_geo::{DocumentCountryAnnotator, REGION_MARGIN};
use turbo_numeric::{DocumentMoneyAnnotator, DocumentMoneyConverter, EcbRates};

use super::{ProjectionCx, build_layer};
use crate::progressive::currency_source_to_wire;
use crate::proto::result::typed_annotation::Value;
use crate::proto::result::{
    CountryEvidenceAnnotation, CountryNameCounts, CurrencyUndecided, MoneyAnnotation, MoneyRatesAnnotation, RegionVote,
    TypedAnnotation, TypedLayer,
};

pub(super) fn project_money_layer(cx: &mut ProjectionCx<'_>, key: KeyId) -> Option<TypedLayer> {
    let ty = key.ty;
    if ty == TypeId::of::<Money>() {
        return Some(project_money(cx, key));
    }
    if ty == TypeId::of::<MoneySources>() {
        // Each row is in the annotation of its amount.
        return Some(build_layer::<MoneySources>(cx, key, |_, _, _| Vec::new()));
    }
    if ty == TypeId::of::<MoneyRates>() {
        return Some(build_layer::<MoneyRates>(cx, key, |_, rates, mref| {
            vec![document_row(mref, None, Value::MoneyRates(money_rates(rates)))]
        }));
    }
    if ty == TypeId::of::<CountryEvidence>() {
        return Some(build_layer::<CountryEvidence>(cx, key, |_, evidence, mref| {
            vec![document_row(mref, None, Value::CountryEvidence(country_evidence(evidence)))]
        }));
    }
    if ty == TypeId::of::<Regions>() {
        return Some(project_votes(cx, key));
    }
    None
}

fn project_votes(cx: &mut ProjectionCx<'_>, key: KeyId) -> TypedLayer {
    let counted = written_by(cx, key, DocumentCountryAnnotator::ID);
    let evidence = cx.doc.get::<CountryEvidence>().filter(|_| counted);
    build_layer::<Regions>(cx, key, |_, votes, mref| {
        let won: Option<RegionCode> =
            votes.winner(REGION_MARGIN).expect("the margin is from 0 to 1").map(|vote| vote.country_code);
        let row = |v: turbo_analysis_layers::RegionVote| {
            let names = evidence.and_then(|e| e.votes().find(|names| names.country == v.country_code));
            RegionVote {
                country_code: v.country_code().to_owned(),
                share: v.share,
                winner: counted.then_some(won == Some(v.country_code)),
                mentions: names.map(|names| names.mentions),
                words: names.map(|names| names.words),
            }
        };
        votes.iter().map(|v| document_row(mref, Some(v.share), Value::RegionVote(row(v)))).collect()
    })
}

fn document_row(model_ref: Option<&str>, probability: Option<f64>, value: Value) -> TypedAnnotation {
    TypedAnnotation { spans: Vec::new(), probability, model_ref: model_ref.map(ToOwned::to_owned), value: Some(value) }
}

fn written_by(cx: &ProjectionCx<'_>, key: KeyId, annotator: &str) -> bool {
    cx.doc.provenance(key).is_some_and(|p| p.annotator == annotator)
}

fn project_money(cx: &mut ProjectionCx<'_>, key: KeyId) -> TypedLayer {
    let doc = cx.doc;
    let text_money = Key::<Money>::DEFAULT.id();
    let converted = key == CONVERTED_MONEY.id() && written_by(cx, key, DocumentMoneyConverter::<EcbRates>::ID);
    let rates = doc.get::<MoneyRates>().filter(|_| converted);
    // The sources are those of the default amounts, which a converted one
    // is on the span of.
    let decided = (key == text_money || converted) && written_by(cx, text_money, DocumentMoneyAnnotator::ID);
    let sources = doc.get::<MoneySources>().filter(|_| decided);
    let source = |span: Span| sources.and_then(|sources| Some((sources, sources.on(span)?.get())));

    build_layer::<Money>(cx, key, |cx, l, mref| {
        let row = |i: usize| {
            let ix = Ix::new(i as u32);
            let source = source(l.spans.get(ix));
            let rate = rates.filter(|r| i < r.rows());
            let undecided = source.and_then(|(s, at)| s.undecided[at]);
            TypedAnnotation {
                spans: cx.project_spans(&l.spans, ix),
                probability: None,
                model_ref: mref.map(ToOwned::to_owned),
                value: Some(Value::Money(MoneyAnnotation {
                    currency: l.currency[i].as_str().to_owned(),
                    negative: l.negative[i],
                    coefficient: l.coefficient.get(i).to_owned(),
                    scale: l.scale[i],
                    plain_amount: l.amount(ix).to_plain_string(),
                    currency_source: source.map(|(s, at)| currency_source_to_wire(s.source[at]) as i32),
                    source_currency: rate.map(|r| r.from[i].as_str().to_owned()),
                    rate: rate.map(|r| r.rate(i).to_plain_string()),
                    rate_date: rate.map(|r| r.published[i].to_string()),
                    currency_confidence: source.map(|(s, at)| s.confidence[at]),
                    currency_mentions: source.map(|(s, at)| s.mentions[at]).filter(|&names| names > 0),
                    undecided: undecided.map(|why| undecided_to_wire(why) as i32),
                    undecided_country: undecided.and_then(Undecided::country).map(|c| c.as_str().to_owned()),
                })),
            }
        };
        (0..l.len()).map(row).collect()
    })
}

fn undecided_to_wire(why: Undecided) -> CurrencyUndecided {
    match why {
        Undecided::Words => CurrencyUndecided::Words,
        Undecided::SaidTwice => CurrencyUndecided::SaidTwice,
        Undecided::Agency => CurrencyUndecided::Agency,
        Undecided::ForeignDateline => CurrencyUndecided::ForeignDateline,
        Undecided::HomeCountry => CurrencyUndecided::HomeCountry,
        Undecided::NoneWritten => CurrencyUndecided::NoneWritten,
        Undecided::WrittenDisagree => CurrencyUndecided::WrittenDisagree,
        Undecided::OnlyUsDollars => CurrencyUndecided::OnlyUsDollars,
        Undecided::BareFirst => CurrencyUndecided::BareFirst,
        Undecided::OtherCountry(_) => CurrencyUndecided::OtherCountry,
        Undecided::Places => CurrencyUndecided::Places,
        Undecided::LeastSource => CurrencyUndecided::LeastSource,
    }
}

fn country_evidence(evidence: &CountryEvidence) -> CountryEvidenceAnnotation {
    let counts = |names: &turbo_analysis_layers::CountryNames| CountryNameCounts {
        country_code: names.country.as_str().to_owned(),
        sure: names.sure,
        sentences: names.sentences,
        doubtful: names.doubtful,
        left_out: names.left_out,
    };
    CountryEvidenceAnnotation {
        dateline_country: evidence.dateline.map(|country| country.as_str().to_owned()),
        international_agency: evidence.international_agency,
        names: evidence.names.iter().map(counts).collect(),
        foreign_dateline: evidence.foreign_dateline,
    }
}

fn money_rates(rates: &MoneyRates) -> MoneyRatesAnnotation {
    let date_source = match rates.as_of {
        ConversionDate::None => "none",
        ConversionDate::Published(_) => "publication",
        ConversionDate::Document(_) => "document",
        ConversionDate::Given(_) => "request",
    };
    MoneyRatesAnnotation {
        target_currency: rates.target.as_str().to_owned(),
        date_source: date_source.to_owned(),
        date: rates.as_of.date().map(|date| date.to_string()),
        converted: rates.rows() as u32,
        without_rate: rates.without_rate,
        left_out: rates.left_out,
        without_date: rates.without_date,
        least_source: currency_source_to_wire(rates.least) as i32,
        least_deciding_source: rates.least_deciding.map(|least| currency_source_to_wire(least) as i32),
    }
}
