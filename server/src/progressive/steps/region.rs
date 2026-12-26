//! The steps from the words of a document to its country and its money:
//! country names and nationality words, coordinates, the vote for the
//! country, the amounts with what decided their currency, and the amounts in
//! another currency.
//!
//! They are the steps of `turbo_geo::document_region_steps` by their own
//! names. A request may name the last one it wants: [`with_needed`] adds
//! those it reads from and that are neither listed nor in the document
//! already.

mod cased;
pub(super) mod conversion;
pub(crate) mod money;
#[cfg(test)]
mod tests;

use turbo_analysis::analyzer::Builder;
use turbo_analysis::{Annotator, Bound, Document, Key};
use turbo_analysis_layers::{
    CONVERTED_MONEY, CountryEvidence, DocumentDate, Entities, Money, PLACE_SCORE, Regions, Temporals, Tokens,
};
use turbo_geo::{
    BundledGazetteer, CountryAnnotator, DocumentCountryAnnotator, DocumentRegionAnnotator, GeocodeAnnotator, Locations,
    PopulationPriorGeocoder,
};
use turbo_numeric::{DocumentDateSelector, DocumentMoneyAnnotator, TemporalExtractor};
use turbo_tokenize::uax29::UntypedWordTokenizer;

use self::cased::CasedStep;
use super::heads::HeadStep;
use super::{PLACES, rule_entities};

/// The `Entities` instance the country step writes when another step
/// writes the default one.
pub(super) const COUNTRIES: &str = "countries";

pub(super) fn is_countries_step(name: &str) -> bool {
    name == CountryAnnotator::ID
}

fn is_geocode_step(name: &str) -> bool {
    matches!(name, "turbo-geo:geocode" | "turbo:locations")
}

fn is_vote_step(name: &str) -> bool {
    matches!(name, "turbo-geo:document-country" | "turbo:regions" | "turbo:country-evidence")
}

fn is_document_date_step(name: &str) -> bool {
    matches!(name, "turbo-numeric:document-date" | "turbo:document-date" | "document-date")
}

pub(super) fn has_countries(step_names: &[&str]) -> bool {
    step_names.iter().copied().any(is_countries_step)
}

/// Whether `name` is a step of this file that reads the text as written:
/// `US` is a country and `us` is not.
pub(super) fn reads_cased_view(name: &str) -> bool {
    is_countries_step(name) || is_geocode_step(name) || is_vote_step(name) || money::is_step(name)
}

/// Adds, before the first step of this file that reads it, each step that
/// writes a layer `doc` lacks and no listed step writes. A list without one
/// of these steps stays as it is. The amounts need the countries of the text
/// only when `countries` lets these say something of a currency.
///
/// A conversion reads the amounts with what decided their currency, so in its
/// list the step for these takes the place of the plain money step, which
/// writes the same layer and reads every `$` as a US dollar. With amounts in
/// `doc` neither can run, and the list keeps the name the request has for the
/// refusal.
pub(super) fn with_needed(steps: &mut Vec<&str>, doc: &Document, countries: bool) {
    let has = |key| doc.present(key);
    let read = has(Key::<Money>::DEFAULT.id());
    if !read && steps.iter().any(|s| conversion::is_step(s)) {
        steps.retain(|s| !rule_entities::is_money_step(s));
    }
    let mut need = |readers: fn(&str) -> bool, name: &'static str, writers: fn(&str) -> bool, given: bool| {
        if !given
            && let Some(at) = steps.iter().position(|s| readers(s))
            && !steps.iter().any(|s| writers(s))
        {
            steps.insert(at, name);
        }
    };
    let converts = conversion::is_step;
    let of_entities = |s: &str| is_vote_step(s) || is_geocode_step(s);
    let of_tokens = |s: &str| is_countries_step(s);
    // From the last step back, since an added step can need one itself.
    need(converts, DocumentMoneyAnnotator::ID, money::is_step, read);
    need(converts, DocumentDateSelector::ID, is_document_date_step, has(Key::<DocumentDate>::DEFAULT.id()));
    let dated = has(Key::<Temporals>::DEFAULT.id()) || has(Key::<DocumentDate>::DEFAULT.id());
    need(converts, TemporalExtractor::ID, rule_entities::is_temporal_step, dated);
    let evidence = !countries || has(Key::<CountryEvidence>::DEFAULT.id());
    need(money::is_step, DocumentCountryAnnotator::ID, is_vote_step, evidence);
    need(is_vote_step, "turbo-geo:geocode", is_geocode_step, has(Key::<Locations>::DEFAULT.id()));
    need(of_entities, CountryAnnotator::ID, is_countries_step, has(Key::<Entities>::named(COUNTRIES).id()));
    let named = has(Key::<Entities>::named(PLACES).id());
    need(is_countries_step, "turbo-geo:names", rule_entities::is_geo_step, named);
    let tokens = has(Key::<Tokens>::DEFAULT.id());
    need(of_tokens, UntypedWordTokenizer::ID, rule_entities::is_tokenizer_step, tokens);
}

/// Registers the layers of this file that `doc` has as given, for a list
/// with a step that needs or writes them. An amount is converted once: with
/// the converted layer of a stored graph given, a list that converts again is
/// refused, and not run beside the old amounts. The country evidence and what
/// decided a currency are not among them: a step reads these where the
/// document has them and runs without them, too.
pub(super) fn with_given(mut builder: Builder, doc: &Document, step_names: &[&str]) -> Builder {
    if !step_names.iter().any(|s| reads_cased_view(s) || conversion::is_step(s)) {
        return builder;
    }
    if doc.present(Key::<Locations>::DEFAULT.id()) {
        builder = builder.given(Key::<Locations>::DEFAULT);
    }
    if doc.present(Key::<Regions>::DEFAULT.id()) {
        builder = builder.given(Key::<Regions>::DEFAULT);
    }
    for name in [PLACES, COUNTRIES] {
        if doc.present(Key::<Entities>::named(name).id()) {
            builder = builder.given(Key::<Entities>::named(name));
        }
    }
    if doc.present(CONVERTED_MONEY.id()) {
        builder = builder.given(CONVERTED_MONEY);
    }
    builder
}

/// The `Entities` instance with the country names: the default one, or
/// [`COUNTRIES`] when `doc` or another step of the list has the default.
pub(super) fn countries_instance(doc: &Document, step_names: &[&str]) -> &'static str {
    let head = |step| step_names.iter().any(|s| HeadStep::parse(s) == Some(step));
    let names = step_names.iter().copied().any(rule_entities::is_geo_step);
    let taken = !has_countries(step_names)
        || doc.present(Key::<Entities>::DEFAULT.id())
        || step_names.contains(&"turbo:gliner")
        || step_names.iter().copied().any(rule_entities::is_rule_entities_step)
        || head(HeadStep::Entities)
        || (head(HeadStep::Spans) && !names);
    if taken { COUNTRIES } else { Key::<Entities>::DEFAULT.name }
}

/// Adds the step `name` when it is one of this file but the conversion.
/// `entities` is the instance of [`countries_instance`], and `cased` the
/// normalized view the text is read from, if any. `evidence` is what the
/// request says of its currency.
pub(super) fn add_step(
    builder: Builder,
    name: &str,
    entities: &'static str,
    cased: Option<&'static str>,
    evidence: money::Evidence,
) -> Result<Builder, Builder> {
    /// A number from 0 to 1, so the steps take it.
    const OK: &str = "the score of a place is from 0 to 1";
    Ok(match name {
        _ if is_countries_step(name) => {
            let step = CountryAnnotator::new();
            match cased {
                None => builder.step(step.after(PLACES).write(0, entities)),
                Some(view) => builder.step(CasedStep::countries(step, view, PLACES, entities)),
            }
        }
        _ if is_geocode_step(name) => {
            let step = GeocodeAnnotator::new(PopulationPriorGeocoder::new(BundledGazetteer::get()))
                .with_min_score(PLACE_SCORE)
                .expect(OK)
                .with_country_names();
            match cased {
                None => builder.step(Bound::new(step).read(1, entities)),
                Some(view) => builder.step(CasedStep::locations(step, view, entities)),
            }
        }
        _ if is_vote_step(name) => {
            let vote = DocumentRegionAnnotator::new().with_min_score(PLACE_SCORE).expect(OK).with_country_names();
            let step = DocumentCountryAnnotator::new(vote);
            match cased {
                None => builder.step(Bound::new(step).read(1, entities)),
                Some(view) => builder.step(CasedStep::country(step, view, entities)),
            }
        }
        _ if money::is_step(name) => {
            let step = evidence.annotator();
            match cased {
                None => builder.add(step),
                Some(view) => builder.step(CasedStep::money(step, view)),
            }
        }
        _ => return Err(builder),
    })
}
