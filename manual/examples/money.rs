//! The run block `money` as a program: a text through a step of
//! `AnalyzeDocumentProgressive` that finds its amounts of money. The first
//! step reads the currency of each by its sign. The second goes by what
//! the rest of the text says, or by the home country of the text, and the
//! third converts the amounts too. It prints a line for each amount, and
//! below them what the server went by.

use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, CountryEvidenceAnnotation, CurrencySource, LayerErrorKind, MoneyAnnotation,
    MoneyConversion, MoneyCurrency, MoneyRatesAnnotation as RatesOf, OffsetMode, TypedDocumentResult,
    TypedResultOptions,
};
use turbo_manual_examples::lines::{columns, count, text_of};
use turbo_manual_examples::pii::{analyzed, layer};
use turbo_manual_examples::samples::sample;
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 7] =
    ["convert-from", "home-country", "publication-date", "sample", "step", "target-currency", "text+"];

/// The steps of the block, each with what the one before it does.
pub const STEPS: [&str; 3] = ["turbo-numeric:money", "turbo-numeric:document-money", "turbo-numeric:converted-money"];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let text = if settings.one("sample").is_some() { sample(settings)?.1 } else { text_of(settings)? };
    let request = request(&text, settings)?;
    let rule = request.money_conversion.as_ref().map(|c| c.least_source()).unwrap_or_default();
    let answer = analyzed(&settings.server(), request).await?;
    Ok(printed(&text, &answer, rule)?)
}

/// Asks for one step. The server adds the ones that it reads from.
pub fn request(text: &str, settings: &Settings) -> Result<AnalyzePipelineRequest, String> {
    let step = settings.one("step").unwrap_or(STEPS[0]);
    if !STEPS.contains(&step) {
        return Err(format!("--step `{step}` is not one of {}", STEPS.join(", ")));
    }
    let rule = match settings.one("convert-from") {
        None => CurrencySource::Unspecified,
        Some(_) if step != STEPS[2] => return Err("--convert-from needs the conversion step".into()),
        Some("document") => CurrencySource::Document,
        Some("given") => CurrencySource::Given,
        Some("written") => CurrencySource::Written,
        Some(_) => return Err("--convert-from takes document, given or written".into()),
    };
    let home = settings.one("home-country").filter(|country| *country != "none");
    Ok(AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: text.into(),
        steps: vec![step.to_owned()],
        typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, ..Default::default() }),
        money_currency: home.map(|country| MoneyCurrency { home_country: country.into(), ..Default::default() }),
        money_conversion: (step == STEPS[2]).then(|| MoneyConversion {
            target_currency: settings.one("target-currency").unwrap_or("USD").into(),
            publication_date: settings.one("publication-date").unwrap_or_default().into(),
            round_to_minor_unit: true,
            least_source: rule as i32,
            ..Default::default()
        }),
        ..Default::default()
    })
}

/// The currency of an amount, or nothing for an undecided one. The field
/// `currency` has one for it too, USD for a `$`, but the text does not say so.
pub fn currency_of(money: &MoneyAnnotation) -> Option<&str> {
    (money.currency_source() != CurrencySource::Default).then_some(money.currency.as_str())
}

/// Why an amount is undecided, by the name in the answer. `OTHER_COUNTRY` comes with the code of that country.
pub fn reason(money: &MoneyAnnotation) -> Option<String> {
    money.undecided?;
    let name = money.undecided().as_str_name().trim_start_matches("CURRENCY_UNDECIDED_");
    Some(format!("{name} {}", money.undecided_country()).trim_end().to_owned())
}

/// One amount: where it starts and ends in the text, in bytes, and what the server says of it.
type Amount<'a> = (usize, usize, &'a MoneyAnnotation);

/// The amounts of a money layer. The converted ones are in a layer with the same id and an instance name.
pub fn amounts<'a>(answer: &'a TypedDocumentResult, instance: &str) -> Result<Vec<Amount<'a>>, String> {
    let layer = answer.layers.iter().find(|layer| layer.id == "turbo:money" && layer.instance == instance);
    let layer = layer.ok_or("the answer has no turbo:money layer")?;
    if layer.error.as_ref().is_some_and(|error| error.kind() == LayerErrorKind::Unconfigured) {
        return Err("the server has no exchange rates: start it with --exchange-rates and a file of rates".into());
    }
    let amounts = layer.annotations.iter().filter_map(|a| {
        let (span, Some(Value::Money(money))) = (a.spans.first()?, &a.value) else { return None };
        Some((span.start as usize, span.end as usize, money))
    });
    Ok(amounts.collect())
}

/// How often the text names each country, and whether it has the credit of an international news agency.
pub fn evidence(answer: &TypedDocumentResult) -> Option<&CountryEvidenceAnnotation> {
    layer(answer, "turbo:country-evidence").ok()?.iter().find_map(|a| match &a.value {
        Some(Value::CountryEvidence(evidence)) => Some(evidence),
        _ => None,
    })
}

/// The date of the rates, and how many amounts were converted.
pub fn rates(answer: &TypedDocumentResult) -> Option<&RatesOf> {
    layer(answer, "turbo:money-rates").ok()?.iter().find_map(|a| match &a.value {
        Some(Value::MoneyRates(rates)) => Some(rates),
        _ => None,
    })
}

/// A line for each amount, and under them what the server went by.
fn printed(text: &str, answer: &TypedDocumentResult, rule: CurrencySource) -> Result<String, String> {
    let (found, rates) = (amounts(answer, "")?, rates(answer));
    // A server without rates answers with the amounts, and says of this layer why it is empty.
    let converts = answer.layers.iter().any(|layer| layer.instance == "converted");
    let converted = if converts { amounts(answer, "converted")? } else { Vec::new() };
    if found.is_empty() {
        return Ok("no amount of money found\n".into());
    }
    // The first step does not say what decided a currency: it always goes by the sign.
    let decided = found.iter().any(|(_, _, money)| money.currency_source.is_some());
    let mut notes: Vec<String> = evidence(answer).map(named).into_iter().collect();
    let mut rows = vec![vec!["amount".to_owned(), "currency".to_owned()]];
    rows[0].extend(rates.map(|rates| format!("in {}", rates.target_currency)));
    if decided {
        rows[0].extend(["decided by", "confidence"].map(str::to_owned));
    }
    for (start, end, money) in found {
        let words = &text[start..end];
        notes.extend(reason(money).map(|why| format!("{words} is undecided: {why}")));
        let mut row = vec![words.to_owned(), currency_of(money).unwrap_or("undecided").to_owned()];
        if rates.is_some() {
            let now = converted.iter().find(|(at, _, _)| *at == start);
            let excluded = matches!(
                (rule, money.currency_source()),
                (CurrencySource::Written, CurrencySource::Given | CurrencySource::Document)
                    | (CurrencySource::Given, CurrencySource::Document)
            );
            if excluded {
                if now.is_some() {
                    return Err("The server converted an amount below the requested evidence level.".into());
                }
                notes.push(format!("{words} falls below the chosen evidence level."));
            }
            row.push(now.map_or("not converted".to_owned(), |(_, _, money)| money.plain_amount.clone()));
        }
        if decided {
            row.push(money.currency_source().as_str_name().trim_start_matches("CURRENCY_SOURCE_").to_owned());
            row.push(money.currency_confidence().to_string());
        }
        rows.push(row);
    }
    if let Some(rates) = rates {
        notes.push(date_and_rates(rates, &converted));
        let RatesOf { converted, left_out, without_date, without_rate, .. } = rates;
        notes.push(format!(
            "converted {converted}, left out {left_out}, without a date {without_date}, without a rate {without_rate}"
        ));
    }
    let notes: String = notes.iter().map(|note| format!("{note}\n")).collect();
    Ok(format!("{}{}{notes}", columns(&rows), if notes.is_empty() { "" } else { "\n" }))
}

/// Which countries the text names, how often, and in how many sentences.
fn named(evidence: &CountryEvidenceAnnotation) -> String {
    let sure = evidence.names.iter().filter(|name| name.sure > 0);
    let sure: Vec<String> = sure
        .map(|name| {
            let [times, sentences] =
                [(name.sure, "time"), (name.sentences, "sentence")].map(|(n, of)| count(n as usize, of));
            format!("{} {times} in {sentences}", name.country_code)
        })
        .collect();
    let countries = if sure.is_empty() { "no country".to_owned() } else { sure.join(" and ") };
    let agency = if evidence.international_agency {
        " The server takes it for a story of an international news agency."
    } else {
        ""
    };
    format!("The text names {countries}.{agency}")
}

/// The day of the rates, and each rate that was used.
fn date_and_rates(rates: &RatesOf, converted: &[Amount]) -> String {
    let mut lines = vec![match rates.date_source.as_str() {
        "none" => "There is no date.".to_owned(),
        "publication" => format!("The date is {}, from the request.", rates.date()),
        _ => format!("The date is {}, from the text.", rates.date()),
    }];
    for (_, _, money) in converted {
        let mut line = format!("1 {} = {} {}", money.source_currency(), money.rate(), rates.target_currency);
        if !money.rate_date().is_empty() && money.rate_date() != rates.date() {
            line.push_str(&format!(" (rate of {})", money.rate_date()));
        }
        if money.source_currency() != rates.target_currency && !lines.contains(&line) {
            lines.push(line);
        }
    }
    lines.join(" ")
}
