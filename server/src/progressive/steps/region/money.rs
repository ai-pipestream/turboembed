//! The step that reads the amounts of a document and says what decided the
//! currency of each, with the evidence a request allows.

use turbo_analysis_layers::{CurrencySource, RegionCode};
use turbo_geo::is_country_code;
use turbo_numeric::DocumentMoneyAnnotator;

use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT};
use crate::proto::result::{CurrencySource as Source, MoneyCurrency};

/// `AnalyzePipelineRequest.money_currency`.
const FIELD: u32 = 24;

pub(crate) fn is_step(name: &str) -> bool {
    matches!(name, "turbo-numeric:document-money" | "turbo:money-sources")
}

fn bad(message: impl Into<String>) -> Failure {
    Failure::new(TURBO_E_INVALID_ARGUMENT, FIELD, message)
}

/// The refusal of `money_currency` in a request whose steps read no amount
/// by it. `stored` says that the document has its amounts already, which no
/// step reads again.
pub(crate) fn unused(stored: bool) -> Failure {
    bad(if stored {
        "money_currency is set but initial_graph has the amounts already, with their currencies; send the text to read \
         them again"
    } else {
        "money_currency is set but no step of the request is turbo-numeric:document-money, which reads it"
    })
}

/// What a request says of the currency of its document.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Evidence {
    home: Option<RegionCode>,
    /// The weakest evidence the request names.
    least: Option<CurrencySource>,
    /// Whether the request has the message.
    pub(crate) given: bool,
}

impl Evidence {
    pub(crate) fn resolve(options: Option<&MoneyCurrency>) -> Result<Evidence, Failure> {
        let Some(options) = options else { return Ok(Evidence::default()) };
        let home = match options.home_country.as_str() {
            "" => None,
            "UK" => return Err(bad("money_currency.home_country is UK; the code of the United Kingdom is GB")),
            code => {
                let country = RegionCode::from_uppercase(code).filter(|&code| is_country_code(code));
                Some(country.ok_or_else(|| {
                    bad("money_currency.home_country must be the ISO 3166-1 code of a country, two capital letters such as AU")
                })?)
            }
        };
        let least = source(options.least_source)
            .ok_or_else(|| bad("money_currency.least_source is no CurrencySource of this server"))?;
        Ok(Evidence { home, least, given: true })
    }

    pub(crate) fn least(self) -> CurrencySource {
        self.least.unwrap_or(DocumentMoneyAnnotator::LEAST)
    }

    /// Whether the countries of the text can say something of a currency, so
    /// that the steps that find them are needed. With a home country given
    /// the other amounts say nothing, and only a guess reads the countries.
    pub(crate) fn reads_countries(self) -> bool {
        self.least() >= if self.home.is_some() { CurrencySource::Dateline } else { CurrencySource::Document }
    }

    pub(crate) fn annotator(self) -> DocumentMoneyAnnotator {
        DocumentMoneyAnnotator::new().with_home(self.home).with_least_source(self.least())
    }
}

/// The source with the number `wire`: `Some(None)` for the unset one, and
/// `None` for a number this server does not know.
pub(crate) fn source(wire: i32) -> Option<Option<CurrencySource>> {
    Some(match Source::try_from(wire).ok()? {
        Source::Unspecified => None,
        Source::Written => Some(CurrencySource::Written),
        Source::Document => Some(CurrencySource::Document),
        Source::Given => Some(CurrencySource::Given),
        Source::Dateline => Some(CurrencySource::Dateline),
        Source::Vote => Some(CurrencySource::Vote),
        Source::Default => Some(CurrencySource::Default),
    })
}

/// The wire form of `source`.
pub(crate) fn wire(source: CurrencySource) -> Source {
    match source {
        CurrencySource::Written => Source::Written,
        CurrencySource::Document => Source::Document,
        CurrencySource::Given => Source::Given,
        CurrencySource::Dateline => Source::Dateline,
        CurrencySource::Vote => Source::Vote,
        CurrencySource::Default => Source::Default,
    }
}
