//! The step that converts the amounts of a document into the currency a
//! request names, at the rates of the file the operator gives the server.

use std::sync::Arc;

use turbo_analysis::Annotator;
use turbo_analysis_layers::{Currency, Date};
use turbo_numeric::{DocumentMoneyConverter, EcbRates};

use super::money::{self, Evidence};
use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT};
use crate::proto::result::MoneyConversion;
use crate::state::State;

/// `AnalyzePipelineRequest.money_conversion`.
const FIELD: u32 = 23;

pub(crate) type Converter = DocumentMoneyConverter<Arc<EcbRates>>;

pub(crate) fn is_step(name: &str) -> bool {
    matches!(name, Converter::ID | "turbo:money-rates")
}

fn bad(message: impl Into<String>) -> Failure {
    Failure::new(TURBO_E_INVALID_ARGUMENT, FIELD, message)
}

/// The refusal of the step in a request that names no currency.
pub(crate) fn missing() -> Failure {
    bad(format!("{} requires money_conversion with the currency to convert into", Converter::ID))
}

/// The converter of a request, when its steps include the conversion.
/// It converts the amounts whose currency has the evidence it names, or that
/// of `evidence`, the one the amounts are read by. Without rates in `state`
/// the step fails when it runs, so that the other steps of the request still
/// answer.
pub(crate) fn resolve(
    state: Option<&State>,
    step_names: &[&str],
    options: Option<&MoneyConversion>,
    evidence: Evidence,
) -> Result<Option<Converter>, Failure> {
    let wanted = step_names.iter().any(|s| is_step(s));
    let options = match (wanted, options) {
        (false, None) => return Ok(None),
        (false, Some(_)) => {
            return Err(bad(format!("money_conversion is set but the steps do not include {}", Converter::ID)));
        }
        (true, None) => return Err(missing()),
        (true, Some(options)) => options,
    };
    let target = Currency::parse(&options.target_currency).ok_or_else(|| {
        bad("money_conversion.target_currency must be an ISO 4217 code of three capital letters, such as EUR")
    })?;
    let date = |field: &str, date: &str| match date {
        "" => Ok(None),
        date => {
            let wrong = || bad(format!("money_conversion.{field} must be a date such as 2011-01-27"));
            // A sign is that of a year before the first or behind 9999.
            Date::parse(date).filter(|_| !date.starts_with(['-', '+'])).map(Some).ok_or_else(wrong)
        }
    };
    let published = date("publication_date", &options.publication_date)?;
    let undated = date("date_for_undated", &options.date_for_undated)?;
    let least = money::source(options.least_source)
        .ok_or_else(|| bad("money_conversion.least_source is no CurrencySource of this server"))?;
    let rates = state.and_then(|s| s.exchange_rates.clone());
    let converter = DocumentMoneyConverter::new(rates, target)
        .with_publication_date(published)
        .with_date_for_undated(undated)
        .with_minor_unit_rounding(options.round_to_minor_unit)
        .with_least_source(least.unwrap_or(evidence.least()));
    Ok(Some(converter))
}
