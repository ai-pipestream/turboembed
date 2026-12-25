//! The vote for a document's country with what it counted, and the country
//! of its dateline.

use std::collections::{BTreeMap, HashSet};

use turbo_analysis::{Annotator, Error, Refs, View};
use turbo_analysis_layers::{CountryEvidence, CountryVote, Entities, RegionCode, Regions};

use crate::country::{OnSpan, Reading};
use crate::dateline::dateline;
use crate::geocode::Locations;
use crate::{BundledGazetteer, DocumentRegionAnnotator, Geocoder, PopulationPriorGeocoder};

/// Writes the ballot of a [`DocumentRegionAnnotator`] and, as
/// `turbo:country-evidence`, how many names spoke for each country, how many
/// of them are different, and the country of the dateline.
///
/// The countries a text names are not a sign of the country it comes from.
/// An American story of a plant in Mexico names Mexico five times and the
/// United States not once. So the ballot is what the text is about, and a
/// guess of where it is from.
///
/// The dateline is that of a news text (`SYDNEY, Jan 27 -`), and its country
/// that of the location or the country name on the place in it. It is where
/// the story was filed, and not whose money the story counts in: an American
/// agency files from Sydney and Toronto too. A dateline with the country in
/// it (`SYDNEY, Australia -`) is for readers elsewhere and is not used. A
/// place with the name of a larger one elsewhere has the country of that one:
/// `HAMILTON, Jan 27 -` is Canadian in a report from New Zealand too.
pub struct DocumentCountryAnnotator(DocumentRegionAnnotator);

impl DocumentCountryAnnotator {
    /// The vote as `vote` counts it.
    pub fn new(vote: DocumentRegionAnnotator) -> DocumentCountryAnnotator {
        DocumentCountryAnnotator(vote)
    }
}

/// The names that spoke for one country.
#[derive(Default)]
struct Names {
    mentions: u32,
    words: HashSet<String>,
}

impl Annotator for DocumentCountryAnnotator {
    const ID: &'static str = "turbo-geo:document-country";
    type Reads = (View, Entities, Locations);
    type Writes = (Regions, CountryEvidence);

    fn annotate(&self, (view, entities, locations): Refs<'_, Self>) -> Result<(Regions, CountryEvidence), Error> {
        let mut names: BTreeMap<RegionCode, Names> = BTreeMap::new();
        let ballot = self.0.vote(view, entities, locations, |country, name| {
            let names = names.entry(country).or_default();
            names.mentions += 1;
            // `Australian` and `Australians` are one.
            let name = name.to_lowercase();
            names.words.insert(name.strip_suffix('s').map_or(name.clone(), str::to_owned));
        })?;
        let mut evidence =
            CountryEvidence { dateline: country_of_dateline(view.text(), locations), ..Default::default() };
        for vote in ballot.iter() {
            let names = &names[&vote.country_code];
            evidence.push(CountryVote {
                country: vote.country_code,
                share: vote.share,
                mentions: names.mentions,
                words: names.words.len() as u32,
            });
        }
        Ok((ballot, evidence))
    }

    fn config_hash(&self) -> u64 {
        self.0.config_hash()
    }
}

fn country_of_dateline(text: &str, locations: &Locations) -> Option<RegionCode> {
    let found = dateline(text)?;
    if found.country.is_some() {
        return found.country;
    }
    let place = locations.spans.iter().find(|&(_, span)| span == found.place);
    if let Some((ix, _)) = place {
        return locations.entry[ix.get()].region_code();
    }
    match Reading::of(text).on(text, found.place) {
        OnSpan::Country(country) | OnSpan::Town(country) => Some(country),
        // The steps before doubt a name in capitals that is a word or a
        // person's too (`WELLINGTON`). Here its place in the text says what
        // it is.
        OnSpan::Doubt | OnSpan::None => {
            let geocoder = PopulationPriorGeocoder::new(BundledGazetteer::get());
            geocoder.resolve(text, &[found.place]).ok()?.first()?.entry().region_code()
        }
    }
}
