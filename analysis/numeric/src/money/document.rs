//! Restates the money of a document in one currency and keeps the rate of
//! each amount.

use turbo_analysis::{Annotator, Bound, Error, Refs};
use turbo_analysis_layers::{
    CONVERTED_MONEY, ConversionDate, Currency, CurrencySource, Date, DocumentDate, Money, MoneyMention, MoneyRates,
    MoneySources,
};

use super::tables::minor_units;
use super::{Decimal, FxRates};

/// The detail of the error of a [`DocumentMoneyConverter`] without rates.
/// It has no text of a document in it, so a server may pass it on.
pub const NO_RATES: &str = "there is no table of exchange rates to convert with";

/// Reads `turbo:money` and `turbo:document-date` and writes two layers:
/// under [`CONVERTED_MONEY`] each amount the rates can convert, in the
/// target currency and on its span, and as `turbo:money-rates` the date and
/// the rate of each ([`MoneyRates`]).
///
/// The date is the document's own. For a document without one it is that of
/// [`with_date_for_undated`](DocumentMoneyConverter::with_date_for_undated),
/// and with neither no amount is converted, which the second layer records:
/// a rate of today is wrong for an old document.
///
/// An amount in the target currency already is kept as it is, at a rate of
/// 1.
#[derive(Clone, Debug)]
pub struct DocumentMoneyConverter<R> {
    rates: Option<R>,
    target: Currency,
    undated: Option<Date>,
    minor_unit_rounding: bool,
    least: CurrencySource,
}

impl<R: FxRates + Send + Sync + 'static> DocumentMoneyConverter<R> {
    /// Converts into `target` with `rates`. Without any, the step fails with
    /// [`NO_RATES`] and the others of a pipeline still run.
    pub fn new(rates: Option<R>, target: Currency) -> DocumentMoneyConverter<R> {
        DocumentMoneyConverter {
            rates,
            target,
            undated: None,
            minor_unit_rounding: false,
            least: CurrencySource::Given,
        }
    }

    /// The date for a document that has none of its own.
    pub fn with_date_for_undated(mut self, date: Option<Date>) -> Self {
        self.undated = date;
        self
    }

    /// Configures whether converted values are rounded half-to-even to the
    /// target currency's ISO 4217 minor unit ([`minor_units`]). The rates
    /// are not rounded.
    pub fn with_minor_unit_rounding(mut self, enabled: bool) -> Self {
        self.minor_unit_rounding = enabled;
        self
    }

    /// The weakest evidence of a currency
    /// ([`DocumentMoneyAnnotator`](crate::DocumentMoneyAnnotator)) an amount
    /// is converted with, the caller's country unless told. The others are
    /// counted in [`MoneyRates::left_out`]: `$50` in a text that shows no
    /// currency, with [`CurrencySource::Default`] the least, is converted as
    /// 50 US dollars. Without `turbo:money-sources` in the document all
    /// amounts are converted.
    pub fn with_least_source(mut self, least: CurrencySource) -> Self {
        self.least = least;
        self
    }

    /// The step for a pipeline: reads the default money and document date,
    /// writes [`CONVERTED_MONEY`] and the default money rates.
    pub fn bound(self) -> Bound<DocumentMoneyConverter<R>> {
        Bound::new(self).write(0, CONVERTED_MONEY.name)
    }

    fn date(&self, document: &DocumentDate) -> ConversionDate {
        match (document.date, self.undated) {
            (Some(date), _) => ConversionDate::Document(date),
            (None, Some(date)) => ConversionDate::Given(date),
            (None, None) => ConversionDate::None,
        }
    }

    /// Converts `money` as of the date of `document`, or the one for a
    /// document without its own.
    fn convert(
        &self,
        rates: &R,
        money: &Money,
        sources: Option<&MoneySources>,
        document: &DocumentDate,
    ) -> Result<(Money, MoneyRates), R::Error> {
        let as_of = self.date(document);
        let (mut converted, mut used) = (Money::new(money.spans.view()), MoneyRates::new(self.target, as_of));
        let Some(date) = as_of.date() else { return Ok((converted, used)) };
        let mut amount = Decimal::default();
        let round = if self.minor_unit_rounding { minor_units(self.target).map(i32::from) } else { None };
        let published = rates.published(date);
        for (i, span) in money.spans.iter() {
            let from = money.currency[i.get()];
            let source = sources.and_then(|sources| Some(sources.source[sources.on(span)?.get()]));
            if source.is_some_and(|source| source > self.least) {
                used.left_out += 1;
                continue;
            }
            let (Some(rate), Some(published)) = (rates.rate(from, self.target, date)?, published) else {
                used.without_rate += 1;
                continue;
            };
            if !rates.convert(money.amount(i), from, self.target, date, &mut amount)? {
                used.without_rate += 1;
                continue;
            }
            if let Some(scale) = round {
                amount.round_to_scale(scale);
            }
            let mention = MoneyMention {
                span,
                negative: amount.negative,
                coefficient: &amount.digits,
                scale: amount.scale,
                currency: self.target,
            };
            converted.push_with_per(mention, money.per.get(i.get()));
            used.push(from, rate.as_ref(), published);
        }
        Ok((converted, used))
    }
}

impl<R: FxRates + Send + Sync + 'static> Annotator for DocumentMoneyConverter<R> {
    const ID: &'static str = "turbo-numeric:converted-money";
    type Reads = (Money, DocumentDate, Option<MoneySources>);
    type Writes = (Money, MoneyRates);

    fn annotate(&self, (money, date, sources): Refs<'_, Self>) -> Result<(Money, MoneyRates), Error> {
        let fail = |detail: String| Error::Annotator { annotator: Self::ID, detail };
        let rates = self.rates.as_ref().ok_or_else(|| fail(NO_RATES.into()))?;
        self.convert(rates, money, sources, date).map_err(|e| fail(e.to_string()))
    }

    /// FNV-1a over the target code, the date for a document without its own
    /// and the rounding flag. The rates are data the caller loads and are
    /// not part of it.
    fn config_hash(&self) -> u64 {
        let mut hash = turbo_analysis::Fnv1a::new();
        hash.str(self.target.as_str()).bool(self.minor_unit_rounding).bool(self.undated.is_some());
        hash.u64(self.undated.map_or(0, |date| date.epoch_day() as u64)).str(self.least.name());
        hash.finish()
    }
}
