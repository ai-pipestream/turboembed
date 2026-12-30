//! How the amounts of a converted money layer came about: the date, and
//! the rate of each.

use turbo_analysis::{Anchor, KeyId, Layer};

use crate::date::Date;
use crate::{CONVERTED_MONEY, Currency, CurrencySource, DecimalRef, Strs};

/// The date a document's amounts are converted at, and where it is from.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ConversionDate {
    /// There is none, so no amount is converted.
    #[default]
    None,
    /// The day the document was published, which the caller gave.
    Published(Date),
    /// The one the document's text has ([`DocumentDate`](crate::DocumentDate)).
    Document(Date),
    /// The one the caller gave for a document without its own.
    Given(Date),
}

impl ConversionDate {
    /// The date, if there is one.
    pub fn date(self) -> Option<Date> {
        match self {
            ConversionDate::None => None,
            ConversionDate::Published(date) | ConversionDate::Document(date) | ConversionDate::Given(date) => {
                Some(date)
            }
        }
    }
}

/// What a conversion step did with a document: one record for the
/// document, with a row for each amount it converted.
///
/// Row `i` is about amount `i` of [`CONVERTED_MONEY`], which has the
/// converted amount and its currency. Each amount without a row is counted
/// once: in [`left_out`](MoneyRates::left_out) when it has no sure currency,
/// else in [`without_date`](MoneyRates::without_date) when the document has no
/// date to convert at, and else in
/// [`without_rate`](MoneyRates::without_rate). So the rows and the three
/// counts add up to the amounts of the document.
#[derive(Clone, Debug)]
pub struct MoneyRates {
    /// The currency the amounts are converted into.
    pub target: Currency,
    /// The date the rates are asked for.
    pub as_of: ConversionDate,
    /// How many amounts of the document had no usable rate at that date.
    pub without_rate: u32,
    /// How many were left out since what decided their currency
    /// ([`CurrencySource`]) is weaker than the least
    /// the conversion takes.
    pub left_out: u32,
    /// The least source the conversion takes: [`left_out`](MoneyRates::left_out)
    /// counts the amounts with a weaker one.
    pub least: CurrencySource,
    /// The least source that could decide the currencies of the amounts
    /// ([`MoneySources::least`](crate::MoneySources::least)). `None` for amounts
    /// that came without what decided them.
    pub least_deciding: Option<CurrencySource>,
    /// How many were not converted for want of a date: all but those left
    /// out with [`ConversionDate::None`], and else none.
    pub without_date: u32,
    /// The currency each amount was in. The amount itself is the one on the
    /// same span in the layer that was converted.
    pub from: Vec<Currency>,
    /// The digits of each rate, in target units for one source unit.
    pub coefficient: Strs,
    /// How many of the digits are behind the decimal point.
    pub scale: Vec<i32>,
    /// The day each rate was published, which is `as_of` or some days
    /// before it: no rates are published at a weekend.
    pub published: Vec<Date>,
}

impl MoneyRates {
    /// No amounts, for a conversion into `target` at `as_of` of those decided by
    /// `least` or better.
    pub fn new(target: Currency, as_of: ConversionDate, least: CurrencySource) -> MoneyRates {
        MoneyRates {
            target,
            as_of,
            without_rate: 0,
            left_out: 0,
            least,
            least_deciding: None,
            without_date: 0,
            from: Vec::new(),
            coefficient: Strs::default(),
            scale: Vec::new(),
            published: Vec::new(),
        }
    }

    /// Appends the row of one converted amount.
    pub fn push(&mut self, from: Currency, rate: DecimalRef<'_>, published: Date) {
        self.from.push(from);
        self.coefficient.push(rate.digits);
        self.scale.push(i32::try_from(rate.scale).expect("the scale of a rate fits an int, as BigDecimal's does"));
        self.published.push(published);
    }

    /// How many amounts are converted.
    pub fn rows(&self) -> usize {
        self.from.len()
    }

    /// The rate of row `i`.
    pub fn rate(&self, i: usize) -> DecimalRef<'_> {
        DecimalRef { negative: false, digits: self.coefficient.get(i), scale: i64::from(self.scale[i]) }
    }
}

impl Layer for MoneyRates {
    const ID: &'static str = "turbo:money-rates";

    fn anchor() -> Anchor {
        Anchor::Document
    }

    fn len(&self) -> usize {
        1
    }

    fn indexes(&self) -> Vec<(KeyId, usize)> {
        if self.rows() == 0 { Vec::new() } else { vec![(CONVERTED_MONEY.id(), self.rows())] }
    }

    fn check(&self) -> Result<(), String> {
        let rows = self.rows();
        if [self.coefficient.len(), self.scale.len(), self.published.len()].iter().any(|&n| n != rows) {
            return Err("every column as long as the converted amounts".into());
        }
        if self.as_of == ConversionDate::None && (rows > 0 || self.without_rate > 0) {
            return Err("an amount converted without a date".into());
        }
        if self.as_of != ConversionDate::None && self.without_date > 0 {
            return Err("an amount without a date where there is one".into());
        }
        for i in 0..rows {
            let digits = self.coefficient.get(i);
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) || digits.starts_with('0') {
                return Err(format!("rate {i} has the digits {digits:?}, which are not those of a number over 0"));
            }
            if self.as_of.date().is_some_and(|as_of| self.published[i] > as_of) {
                return Err(format!("rate {i} was published after the date of the conversion"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn day(s: &str) -> Date {
        Date::parse(s).unwrap()
    }

    fn rate(digits: &str) -> DecimalRef<'_> {
        DecimalRef { negative: false, digits, scale: 4 }
    }

    fn filled() -> MoneyRates {
        let mut rates = MoneyRates::new(
            Currency::parse("USD").unwrap(),
            ConversionDate::Document(day("2011-01-29")),
            CurrencySource::Document,
        );
        let aud = Currency::parse("AUD").unwrap();
        rates.push(aud, rate("9954"), day("2011-01-28"));
        rates.push(aud, rate("9954"), day("2011-01-28"));
        rates.without_rate = 1;
        rates
    }

    #[test]
    fn a_row_has_its_rate_and_its_amounts() {
        let rates = filled();
        assert_eq!(rates.check(), Ok(()));
        assert_eq!((rates.len(), rates.rows()), (1, 2));
        assert_eq!(rates.rate(1).to_plain_string(), "0.9954");
        assert_eq!(rates.indexes(), [(CONVERTED_MONEY.id(), 2)]);
        assert!(MoneyRates::new(rates.target, ConversionDate::None, CurrencySource::Document).indexes().is_empty());
    }

    #[test]
    fn check_refuses_rows_that_do_not_hold_together() {
        let refused = |change: fn(&mut MoneyRates)| {
            let mut rates = filled();
            change(&mut rates);
            rates.check().unwrap_err()
        };
        assert!(refused(|r| r.scale.truncate(1)).contains("every column"));
        assert!(refused(|r| r.as_of = ConversionDate::None).contains("without a date"));
        assert!(refused(|r| r.published[0] = day("2011-01-30")).contains("after the date"));
        assert!(refused(|r| r.push(r.target, rate("0"), day("2011-01-28"))).contains("over 0"));
        let mut none = MoneyRates::new(filled().target, ConversionDate::None, CurrencySource::Document);
        assert_eq!(none.check(), Ok(()));
        none.without_date = 1;
        assert_eq!(none.check(), Ok(()));
        none.without_rate = 1;
        assert!(none.check().is_err());
        assert!(refused(|r| r.without_date = 1).contains("where there is one"));
    }
}
