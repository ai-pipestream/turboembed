//! The vote for a document's country and its money (`Regions`, `Money`,
//! `MoneyRates`): each amount with its currency, why it has that one, and
//! for a converted amount the rate.

use std::any::TypeId;

use turbo_analysis::{Annotator, Ix, KeyId, Layer};
use turbo_analysis_layers::{CONVERTED_MONEY, ConversionDate, Money, MoneyRates, RegionCode, Regions};
use turbo_geo::{DocumentRegionAnnotator, REGION_MARGIN};
use turbo_numeric::{CurrencySource, DocumentMoneyConverter, EcbRates, RegionAwareMoneyAnnotator, currency_source};

use super::{ProjectionCx, build_layer};
use crate::proto::result::typed_annotation::Value;
use crate::proto::result::{MoneyAnnotation, MoneyRatesAnnotation, RegionVote, TypedAnnotation, TypedLayer};

pub(super) fn project_money_layer(cx: &mut ProjectionCx<'_>, key: KeyId) -> Option<TypedLayer> {
    let ty = key.ty;
    if ty == TypeId::of::<Money>() {
        return Some(project_money(cx, key));
    }
    if ty == TypeId::of::<MoneyRates>() {
        return Some(build_layer::<MoneyRates>(cx, key, |_, rates, mref| {
            vec![document_row(mref, None, Value::MoneyRates(money_rates(rates)))]
        }));
    }
    if ty == TypeId::of::<Regions>() {
        let won = written_by(cx, key, DocumentRegionAnnotator::ID).then(|| winner(cx));
        return Some(build_layer::<Regions>(cx, key, |_, votes, mref| {
            let row = |v: turbo_analysis_layers::RegionVote| RegionVote {
                country_code: v.country_code().to_owned(),
                share: v.share,
                winner: won.map(|won| won.is_some_and(|won| won.as_str() == v.country_code())),
            };
            votes.iter().map(|v| document_row(mref, Some(v.share), Value::RegionVote(row(v)))).collect()
        }));
    }
    None
}

fn document_row(model_ref: Option<&str>, probability: Option<f64>, value: Value) -> TypedAnnotation {
    TypedAnnotation { spans: Vec::new(), probability, model_ref: model_ref.map(ToOwned::to_owned), value: Some(value) }
}

fn written_by(cx: &ProjectionCx<'_>, key: KeyId, annotator: &str) -> bool {
    cx.doc.provenance(key).is_some_and(|p| p.annotator == annotator)
}

/// The country that leads the vote of the document by [`REGION_MARGIN`], by
/// which the money step of this server reads the amounts.
fn winner(cx: &ProjectionCx<'_>) -> Option<RegionCode> {
    let won = cx.doc.get::<Regions>()?.winner(REGION_MARGIN).expect("the margin is from 0 to 1");
    won.map(|vote| vote.country_code)
}

fn project_money(cx: &mut ProjectionCx<'_>, key: KeyId) -> TypedLayer {
    // Only the step with the margin of this server, whose winner is known.
    let step = RegionAwareMoneyAnnotator::with_minimum_margin(REGION_MARGIN).expect("the margin is from 0 to 1");
    let by_region = written_by(cx, key, RegionAwareMoneyAnnotator::ID)
        && cx.doc.provenance(key).is_some_and(|p| p.config == step.config_hash());
    let won = by_region.then(|| winner(cx));
    let converted = key == CONVERTED_MONEY.id() && written_by(cx, key, DocumentMoneyConverter::<EcbRates>::ID);
    let doc = cx.doc;
    let rates = doc.get::<MoneyRates>().filter(|_| converted);

    build_layer::<Money>(cx, key, |cx, l, mref| {
        let text = doc.text(l.spans.view());
        let row = |i: usize| {
            let ix = Ix::new(i as u32);
            let mention = text.get(l.spans.get(ix).range()).unwrap_or_default();
            let source = won.map(|won| source_name(currency_source(mention, l.currency[i], won)).to_owned());
            let rate = rates.filter(|r| i < r.rows());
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
                    currency_source: source,
                    source_currency: rate.map(|r| r.from[i].as_str().to_owned()),
                    rate: rate.map(|r| r.rate(i).to_plain_string()),
                    rate_date: rate.map(|r| r.published[i].to_string()),
                })),
            }
        };
        (0..l.len()).map(row).collect()
    })
}

fn source_name(source: CurrencySource) -> &'static str {
    match source {
        CurrencySource::Written => "written",
        CurrencySource::Region => "region",
        CurrencySource::Default => "default",
    }
}

fn money_rates(rates: &MoneyRates) -> MoneyRatesAnnotation {
    let date_source = match rates.as_of {
        ConversionDate::None => "none",
        ConversionDate::Document(_) => "document",
        ConversionDate::Given(_) => "request",
    };
    MoneyRatesAnnotation {
        target_currency: rates.target.as_str().to_owned(),
        date_source: date_source.to_owned(),
        date: rates.as_of.date().map(|date| date.to_string()),
        converted: rates.rows() as u32,
        without_rate: rates.without_rate,
    }
}
