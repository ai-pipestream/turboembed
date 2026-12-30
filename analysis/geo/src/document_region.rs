//! The chain from the words of a document to its country and its money.

use turbo_analysis::analyzer::Builder;
use turbo_analysis::{Bound, Key};
use turbo_analysis_layers::{Entities, PLACE_SCORE};
use turbo_numeric::DocumentMoneyAnnotator;

use crate::{
    CountryAnnotator, DocumentCountryAnnotator, DocumentRegionAnnotator, GeocodeAnnotator, Geocoder, NameAnnotator,
    NameFinder, NamePolicy,
};

/// The instance of `turbo:entities` with the names of the gazetteer alone.
/// The default instance has them too, with the names of countries.
pub const PLACES: Key<Entities> = Key::named("places");

/// How far the first country of the vote has to lead the second one to be
/// the country the text is about, as a part of all votes. Texts about two
/// countries that are named about as often have no such lead.
pub const REGION_MARGIN: f64 = 0.25;

/// Adds the steps that find the places and countries of a document, and read
/// its money by what it says of its currency:
///
/// 1. [`NameAnnotator`] writes the names of `names` that running text uses
///    as places, into [`PLACES`], and the doubtful ones with a score below
///    [`PLACE_SCORE`]. The next steps give a doubtful name no coordinates and
///    no vote. It is still a sign that the text can be from another country.
/// 2. [`CountryAnnotator`] adds the names of countries and regions and the
///    nationality words, and writes the default `turbo:entities`.
/// 3. [`GeocodeAnnotator`] gives the places coordinates with `geocoder`, and
///    none to the name of a country or a region that is a city elsewhere.
/// 4. [`DocumentCountryAnnotator`] votes for the country, with the country
///    names and nationality words.
/// 5. [`DocumentMoneyAnnotator`] reads the amounts. One with a shared sign
///    (`$50`) gets the currency of the document's other amounts, when they
///    say one and the names of the text agree, and is undecided without
///    ([`CurrencySource::Default`](turbo_analysis_layers::CurrencySource)). The
///    vote does not decide it:
///    [`document_region_steps_with`] takes a step that asks for it, or that
///    knows the home country of the text.
///
/// The steps need the tokens of the document, so a tokenizer comes before
/// them, and one that converts the amounts
/// (`turbo_numeric::DocumentMoneyConverter`) can come behind. No other step
/// may write the default `turbo:entities`.
///
/// ```
/// use turbo_analysis::{Analyzer, Document};
/// use turbo_analysis_layers::{Money, Regions};
/// use turbo_geo::{BundledGazetteer, NameFinder, PopulationPriorGeocoder, document_region_steps};
/// use turbo_glossary::ImageBuf;
/// use turbo_tokenize::uax29::UntypedWordTokenizer;
///
/// let cities = BundledGazetteer::get();
/// // The names are read in place, so they live as long as the process.
/// let image = Box::leak(Box::new(ImageBuf::copy_from(&cities.name_image()?)));
/// let steps = Analyzer::builder().add(UntypedWordTokenizer::default());
/// let analyzer = document_region_steps(
///     steps,
///     NameFinder::from_bytes(image.bytes())?,
///     PopulationPriorGeocoder::new(cities),
/// )
/// .build()?;
///
/// let text = "The Queensland government paid A$50,000 for a flag. An Australian firm asks $20 for a pole.";
/// let mut doc = Document::new(text);
/// analyzer.run(std::slice::from_mut(&mut doc)).remove(0)?;
/// assert_eq!(doc.get::<Regions>().unwrap().country[0].as_str(), "AU");
/// assert_eq!(doc.get::<Money>().unwrap().currency[1].as_str(), "AUD");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn document_region_steps<G>(steps: Builder, names: NameFinder<'static>, geocoder: G) -> Builder
where
    G: Geocoder + Send + Sync + 'static,
{
    document_region_steps_with(steps, names, geocoder, DocumentMoneyAnnotator::new())
}

/// [`document_region_steps`] with `money` as the step for the amounts, for a
/// caller who knows the home country of the text
/// ([`DocumentMoneyAnnotator::with_home`]) or wants a guess of it
/// ([`DocumentMoneyAnnotator::with_least_source`]).
pub fn document_region_steps_with<G>(
    steps: Builder,
    names: NameFinder<'static>,
    geocoder: G,
    money: DocumentMoneyAnnotator,
) -> Builder
where
    G: Geocoder + Send + Sync + 'static,
{
    /// A number from 0 to 1, so the steps take it.
    const OK: &str = "the score of a place is from 0 to 1";
    let places = NameAnnotator::new(names).with_policy(NamePolicy::Prose).with_both_readings();
    let vote = DocumentRegionAnnotator::new().with_min_score(PLACE_SCORE).expect(OK).with_country_names();
    steps
        .step(Bound::new(places).write(0, PLACES.name))
        .step(CountryAnnotator::new().after(PLACES.name))
        .add(GeocodeAnnotator::new(geocoder).with_min_score(PLACE_SCORE).expect(OK).with_country_names())
        .add(DocumentCountryAnnotator::new(vote))
        .add(money)
}
