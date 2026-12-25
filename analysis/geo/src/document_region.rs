//! The chain from the words of a document to its country and its money.

use turbo_analysis::analyzer::Builder;
use turbo_analysis::{Bound, Key};
use turbo_analysis_layers::{Entities, PLACE_SCORE};
use turbo_numeric::RegionAwareMoneyAnnotator;

use crate::{
    CountryAnnotator, DocumentRegionAnnotator, GeocodeAnnotator, Geocoder, NameAnnotator, NameFinder, NamePolicy,
};

/// The instance of `turbo:entities` with the names of the gazetteer alone.
/// The default instance has them too, with the names of countries.
pub const PLACES: Key<Entities> = Key::named("places");

/// How far the first country of the vote has to lead the second one for the
/// money to be read by it, as a part of all votes. Texts about two countries
/// that are named about as often have no such lead, and keep US dollars.
pub const REGION_MARGIN: f64 = 0.25;

/// Adds the steps that find the country a document is about and read its
/// money by it, so that `$50,000` in an article about Queensland is an
/// amount of Australian dollars:
///
/// 1. [`NameAnnotator`] writes the names of `names` that running text uses
///    as places, into [`PLACES`].
/// 2. [`CountryAnnotator`] adds the names of countries and regions and the
///    nationality words, and writes the default `turbo:entities`.
/// 3. [`GeocodeAnnotator`] gives the places coordinates with `geocoder`, and
///    none to the name of a country or a region that is a city elsewhere.
/// 4. [`DocumentRegionAnnotator`] votes for the country, with the country
///    names and nationality words.
/// 5. [`RegionAwareMoneyAnnotator`] reads the amounts by the country that
///    leads the vote by [`REGION_MARGIN`]. An amount that says its currency
///    (`US$50`, `A$50`, `50 euros`) keeps it, and with no such country a `$`
///    is a US dollar.
///
/// The steps need the tokens of the document, so a tokenizer comes before
/// them, and one that converts the amounts
/// (`turbo_numeric::DatedMoneyConverter`) can come behind. No other step may
/// write the default `turbo:entities`.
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
/// let mut doc = Document::new("The Queensland government paid $50,000 for a new Australian flag.");
/// analyzer.run(std::slice::from_mut(&mut doc)).remove(0)?;
/// assert_eq!(doc.get::<Regions>().unwrap().country[0].as_str(), "AU");
/// assert_eq!(doc.get::<Money>().unwrap().currency[0].as_str(), "AUD");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn document_region_steps<G>(steps: Builder, names: NameFinder<'static>, geocoder: G) -> Builder
where
    G: Geocoder + Send + Sync + 'static,
{
    let places = NameAnnotator::new(names).with_policy(NamePolicy::Prose);
    let money = RegionAwareMoneyAnnotator::with_minimum_margin(REGION_MARGIN);
    steps
        .step(Bound::new(places).write(0, PLACES.name))
        .step(CountryAnnotator::new().after(PLACES.name))
        .add(GeocodeAnnotator::new(geocoder).with_min_score(PLACE_SCORE).with_country_names())
        .add(DocumentRegionAnnotator::new().with_min_score(PLACE_SCORE).with_country_names())
        .add(money.expect("the margin is from 0 to 1"))
}
