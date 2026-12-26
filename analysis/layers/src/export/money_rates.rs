use super::money_sources::get_source;
use super::temporal::{get_date, put_date};
use super::*;
use crate::{ConversionDate, CurrencySource, MoneyRates};

fn get_currency(r: &mut Reader<'_>) -> Result<Currency, ExportError> {
    let code = r.string()?;
    Currency::parse(&code).ok_or_else(|| malformed(format!("an invalid currency code {code:?}")))
}

impl LayerCodec for MoneyRates {
    fn export(&self, _cx: &ExportCx) -> Result<Vec<u8>, ExportError> {
        let mut w = Writer::new();
        w.str(self.target.as_str())?;
        w.u8(match self.as_of {
            ConversionDate::None => 0,
            ConversionDate::Document(_) => 1,
            ConversionDate::Given(_) => 2,
            ConversionDate::Published(_) => 3,
        });
        if let Some(date) = self.as_of.date() {
            put_date(&mut w, date);
        }
        w.u32(self.without_rate);
        w.u32(self.left_out);
        w.u32(self.without_date);
        w.str(self.least.name())?;
        w.u8(u8::from(self.least_deciding.is_some()));
        if let Some(least) = self.least_deciding {
            w.str(least.name())?;
        }
        w.usize(self.rows())?;
        for from in &self.from {
            w.str(from.as_str())?;
        }
        put_strs(&mut w, &self.coefficient)?;
        put_i32s(&mut w, &self.scale)?;
        for &date in &self.published {
            put_date(&mut w, date);
        }
        Ok(w.finish())
    }

    fn import(data: &[u8], _cx: &mut ImportCx, _doc: &Document) -> Result<Self, ExportError> {
        let mut r = Reader::new(data);
        let target = get_currency(&mut r)?;
        let as_of = match r.u8()? {
            0 => ConversionDate::None,
            1 => ConversionDate::Document(get_date(&mut r)?),
            2 => ConversionDate::Given(get_date(&mut r)?),
            3 => ConversionDate::Published(get_date(&mut r)?),
            tag => return Err(malformed(format!("a conversion date tag of {tag}"))),
        };
        let mut rates = MoneyRates::new(target, as_of, CurrencySource::Default);
        rates.without_rate = r.u32()?;
        rates.left_out = r.u32()?;
        rates.without_date = r.u32()?;
        rates.least = get_source(&mut r)?;
        rates.least_deciding = match r.u8()? {
            0 => None,
            1 => Some(get_source(&mut r)?),
            tag => return Err(malformed(format!("a tag of {tag} for a source"))),
        };
        for _ in 0..r.usize()? {
            rates.from.push(get_currency(&mut r)?);
        }
        rates.coefficient = get_strs(&mut r)?;
        rates.scale = get_i32s(&mut r)?;
        for _ in 0..rates.from.len() {
            rates.published.push(get_date(&mut r)?);
        }
        done(&r, "money rates")?;
        Ok(rates)
    }
}
