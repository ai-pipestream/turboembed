//! The vote for a document's country with what it counted, and the country
//! of its dateline.

use std::collections::{BTreeMap, HashSet};

use turbo_analysis::{Annotator, Error, Ix, Refs, Span, View};
use turbo_analysis_layers::{CountryEvidence, CountryNames, CountryVote, Entities, RegionCode, Regions};

use crate::country::{OnSpan, Reading, signs};
use crate::dateline::dateline;
use crate::geocode::{DEFAULT_LOCATION_TYPE, Locations};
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

/// All names and signs of each country in a text.
#[derive(Default)]
struct AllNames {
    of: BTreeMap<RegionCode, CountryNames>,
    /// Those with a vote, and the place of the dateline.
    voted: HashSet<Span>,
}

impl AllNames {
    fn row(&mut self, country: RegionCode) -> &mut CountryNames {
        self.of.entry(country).or_insert(CountryNames { country, sure: 0, doubtful: 0 })
    }

    fn doubt(&mut self, country: RegionCode) {
        self.row(country).doubtful += 1;
    }

    /// Adds a name with a vote. That of a currency says nothing of where the
    /// text is from.
    fn vote(&mut self, text: &str, country: RegionCode, span: Span) {
        self.voted.insert(span);
        if names_currency(&text[span.end as usize..]) {
            self.doubt(country);
        } else {
            self.row(country).sure += 1;
        }
    }
}

/// The words behind a country or its people that make a currency of the two
/// (`Canadian dollars`, `Hong Kong dollar`, `99 US cents`).
const CURRENCY_WORDS: [&str; 13] = [
    "cent", "cents", "currency", "dollar", "dollars", "peso", "pesos", "pound", "pounds", "rupee", "rupees", "yen",
    "yuan",
];

fn names_currency(after: &str) -> bool {
    let word = after.trim_start_matches([' ', '\u{A0}', '\n', '-']);
    let word = word.split(|c: char| !c.is_alphanumeric()).next().unwrap_or_default();
    CURRENCY_WORDS.iter().any(|of| word.eq_ignore_ascii_case(of))
}

/// The table of cities by the size of each.
fn cities() -> PopulationPriorGeocoder<&'static BundledGazetteer> {
    PopulationPriorGeocoder::new(BundledGazetteer::get())
}

impl Annotator for DocumentCountryAnnotator {
    const ID: &'static str = "turbo-geo:document-country";
    type Reads = (View, Entities, Locations);
    type Writes = (Regions, CountryEvidence);

    fn annotate(&self, (view, entities, locations): Refs<'_, Self>) -> Result<(Regions, CountryEvidence), Error> {
        let text = view.text();
        let reading = Reading::of(text);
        let mut names: BTreeMap<RegionCode, Names> = BTreeMap::new();
        let mut all = AllNames::default();
        let counted = self.0.counts_country_names().then_some(&reading);
        let ballot = self.0.vote(view, entities, locations, counted, |country, name, span| {
            all.vote(text, country, span);
            let names = names.entry(country).or_default();
            names.mentions += 1;
            // `Australian` and `Australians` are one.
            let name = name.to_lowercase();
            names.words.insert(name.strip_suffix('s').map_or(name.clone(), str::to_owned));
        })?;
        let dateline = country_of_dateline(text, locations, &reading);
        if let Some((place, country)) = dateline
            && all.voted.insert(place)
        {
            all.row(country).sure += 1;
        }
        doubtful(text, entities, &reading, &mut all);
        let mut evidence = CountryEvidence {
            dateline: dateline.map(|(_, country)| country),
            names: all.of.into_values().collect(),
            ..Default::default()
        };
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

/// Adds the names without a vote and the other signs of a country.
fn doubtful(text: &str, entities: &Entities, reading: &Reading, all: &mut AllNames) {
    let us = RegionCode::new(*b"US").expect("the code of a country");
    let mut read = HashSet::new();
    for (span, country) in reading.names() {
        read.insert(span);
        if !all.voted.contains(&span) {
            all.doubt(country);
            // `Georgia` is the state more often, and `Jersey` can be `New
            // Jersey`.
            if ["GE", "JE"].contains(&country.as_str()) {
                all.doubt(us);
            }
        }
    }
    let of_kind = |kind: &'static str| {
        let is = move |ix: Ix<Entities>| entities.kinds.label(entities.kind[ix.get()]).eq_ignore_ascii_case(kind);
        entities.spans.iter().filter(move |&(ix, _)| is(ix)).map(|(_, span)| span)
    };
    // `Windsor` in `Tony Windsor` is a name.
    let persons: Vec<Span> = of_kind(PERSON).collect();
    let in_a_person = |span: &Span| {
        let next = persons.partition_point(|person| person.start <= span.start);
        persons[..next].last().is_some_and(|person| span.end <= person.end)
    };
    let places = of_kind(DEFAULT_LOCATION_TYPE);
    let places = places.filter(|span| !all.voted.contains(span) && !read.contains(span) && !in_a_person(span));
    let places: Vec<Span> = places.collect();
    for place in cities().resolve(text, &places).into_iter().flatten() {
        if let Some(country) = place.entry().region_code() {
            all.doubt(country);
        }
    }
    signs(text).for_each(|country| all.doubt(country));
}

/// The kind of a person among the entities.
const PERSON: &str = "person";

/// The place of the dateline with its country.
fn country_of_dateline(text: &str, locations: &Locations, reading: &Reading) -> Option<(Span, RegionCode)> {
    let found = dateline(text)?;
    let country = || {
        if found.country.is_some() {
            return found.country;
        }
        let place = locations.spans.iter().find(|&(_, span)| span == found.place);
        if let Some((ix, _)) = place {
            return locations.entry[ix.get()].region_code();
        }
        match reading.on(text, found.place) {
            OnSpan::Country(country) | OnSpan::Town(country) => Some(country),
            // The steps before doubt a name in capitals that is a word or a
            // person's too (`WELLINGTON`). Here its place in the text says
            // what it is.
            OnSpan::Doubt | OnSpan::None => cities().resolve(text, &[found.place]).ok()?.first()?.entry().region_code(),
        }
    };
    Some((found.place, country()?))
}
