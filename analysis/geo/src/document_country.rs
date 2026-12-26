//! The vote for a document's country with what it counted, and the country
//! of its dateline.

use std::collections::{BTreeMap, HashSet};

use turbo_analysis::{Annotator, Error, Ix, Refs, Span, View};
use turbo_analysis_layers::{CountryEvidence, CountryNames, CountryVote, Entities, RegionCode, Regions};

use crate::agency::is_of_international_agency;
use crate::country::{OnSpan, Reading, Sign, is_behind_first_name, is_own_state, signs};
use crate::dateline::{dateline, is_for_readers_abroad};
use crate::geocode::{DEFAULT_LOCATION_TYPE, Locations};
use crate::one_place::{Kind, is_one};
use crate::{BundledGazetteer, DocumentRegionAnnotator, Gazetteer, GeoResolution, Geocoder, PopulationPriorGeocoder};

/// Writes the ballot of a [`DocumentRegionAnnotator`] and, as
/// `turbo:country-evidence`, how many names spoke for each country, how many
/// of them are different, and what the first and the last lines say of its
/// origin: the country of the dateline and the credit of an agency.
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
/// it (`SYDNEY, Australia -`) is for readers elsewhere, so it is only noted. A
/// place with the name of a larger one elsewhere has the country of that one:
/// `HAMILTON, Jan 27 -` is Canadian in a report from New Zealand too.
///
/// A credit of a news agency for papers of all countries (`PERTH, March 4
/// (Reuters) -`) says whose dollar a bare `$` is: that of the United States.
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
    /// The cities among the sure ones, without a state or a country behind
    /// them.
    cities: Vec<(Span, RegionCode)>,
}

impl AllNames {
    /// The names with a vote, which are in no order. `Perth, Australia` is
    /// one name, since it says one place.
    fn of_votes(text: &str, reading: &Reading, mut votes: Vec<(Span, RegionCode)>) -> AllNames {
        votes.sort_unstable();
        let mut all = AllNames::default();
        // The name before, its country and its kind.
        let mut last: Option<(Span, RegionCode, Kind)> = None;
        for (span, country) in votes {
            all.voted.insert(span);
            let what = reading.on(text, span);
            if what == OnSpan::None && is_family_name(text, span) {
                all.row(country).left_out += 1;
                continue;
            }
            let kind = Kind::of(text, span, what);
            let same = last.is_some_and(|(before, of, its_kind)| {
                let one =
                    |between: &str| is_one(its_kind, between, kind) && !(is_dash(between) && starts_line(text, before));
                of == country && (span.start < before.end || one(&text[before.end as usize..span.start as usize]))
            });
            let before = last.replace((span, country, kind));
            if same {
                all.cities.pop_if(|(city, _)| before.is_some_and(|(before, ..)| city.end == before.end));
                continue;
            }
            // That of a currency says nothing of where the text is from.
            if names_currency(&text[span.end as usize..]) {
                all.doubt(country);
            } else {
                all.row(country).sure += 1;
                if what == OnSpan::None {
                    all.cities.push((span, country));
                }
            }
        }
        all
    }

    /// Leaves out the cities that `first` has a place of the same name as:
    /// `Victoria` in a text about Australia is not the one in Canada.
    /// The place of the dateline stays, since the text is from there.
    fn without_places_of(&mut self, first: RegionCode, text: &str, dateline: Option<Span>) {
        for (span, country) in std::mem::take(&mut self.cities) {
            if Some(span) != dateline && country != first && has_place(first, &text[span.range()]) {
                let row = self.row(country);
                row.sure -= 1;
                row.left_out += 1;
            }
        }
    }

    fn row(&mut self, country: RegionCode) -> &mut CountryNames {
        self.of.entry(country).or_insert(CountryNames { country, sure: 0, doubtful: 0, left_out: 0 })
    }

    fn doubt(&mut self, country: RegionCode) {
        self.row(country).doubtful += 1;
    }

    /// The one country with the most sure names.
    fn first(&self) -> Option<RegionCode> {
        let most = self.of.values().map(|names| names.sure).max().filter(|&most| most > 0)?;
        let mut first = self.of.values().filter(|names| names.sure == most);
        first.next().filter(|_| first.next().is_none()).map(|names| names.country)
    }
}

/// Whether the city on `span` is rather the family name behind a first name
/// (`Treasurer Tony Windsor`).
fn is_family_name(text: &str, span: Span) -> bool {
    let is_large = || cities().resolve(text, &[span]).is_ok_and(|found| found.iter().any(is_large));
    is_behind_first_name(text, span.start as usize) && !is_large()
}

fn is_dash(between: &str) -> bool {
    ["-", "\u{2013}", "\u{2014}"].contains(&between.trim())
}

/// Whether the name on `span` starts its line, so that a dash behind it is that
/// of a dateline (`SYDNEY - Australia won.`).
fn starts_line(text: &str, span: Span) -> bool {
    let before = text[..span.start as usize].trim_end_matches([' ', '\t']);
    before.is_empty() || before.ends_with('\n')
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
        let mut votes = Vec::new();
        let counted = self.0.counts_country_names().then_some(&reading);
        let ballot = self.0.vote(view, entities, locations, counted, |country, name, span| {
            votes.push((span, country));
            let names = names.entry(country).or_default();
            names.mentions += 1;
            // `Australian` and `Australians` are one.
            let name = name.to_lowercase();
            names.words.insert(name.strip_suffix('s').map_or(name.clone(), str::to_owned));
        })?;
        let mut all = AllNames::of_votes(text, &reading, votes);
        let dateline = country_of_dateline(text, locations, &reading);
        if let Some((place, country)) = dateline
            && all.voted.insert(place)
        {
            all.row(country).sure += 1;
        }
        if let Some(first) = all.first() {
            all.without_places_of(first, text, dateline.map(|(place, _)| place));
        }
        doubtful(text, entities, &reading, &mut all);
        let mut evidence = CountryEvidence {
            dateline: dateline.map(|(_, country)| country),
            international_agency: is_of_international_agency(text),
            foreign_dateline: is_for_readers_abroad(text),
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

/// The least population of a city that is a sign of its country where the text
/// can mean another thing with the name. Most family names and first names that
/// are cities too are below it (`Treasurer Tony Windsor`, `Harper said`). Less
/// than 1 in 100 American texts has no other sign of the United States than
/// such a city.
const LARGE: i64 = 1_000_000;

fn is_large(city: &GeoResolution) -> bool {
    city.entry().population() >= LARGE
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
    let places = of_kind(DEFAULT_LOCATION_TYPE)
        .filter(|span| !all.voted.contains(span) && !read.contains(span) && !in_a_person(span));
    let places: Vec<Span> = places.collect();
    let first = all.first();
    for place in cities().resolve(text, &places).into_iter().flatten() {
        let name = &text[place.mention().range()];
        if is_large(&place)
            && let Some(country) = place.entry().region_code()
            && !first.is_some_and(|first| first != country && has_place(first, name))
        {
            all.doubt(country);
        }
    }
    for Sign { country, state } in signs(text) {
        // `Perth, WA`
        let is_own =
            |first| state.is_some_and(|state| is_own_state(first, state.form) && ends_with_place(state.before, first));
        if !first.is_some_and(is_own) {
            all.doubt(country);
        }
    }
}

/// Whether `before` ends with the name of a place of `country` (`in Port
/// Hedland`), and not with the family name of a person.
fn ends_with_place(before: &str, country: RegionCode) -> bool {
    // The last three words can be the name, or the last two or one.
    let starts = before.char_indices().rev().map(|(at, _)| at);
    let starts = starts.filter(|&at| at == 0 || before[..at].ends_with(|c: char| !c.is_alphanumeric()));
    starts.take(3).any(|at| {
        before[at..].starts_with(char::is_uppercase)
            && has_place(country, &before[at..])
            && !is_behind_first_name(before, at)
    })
}

/// Whether `country` has a place with this name that a text about it can mean:
/// a city that is not ten times smaller than the largest one, or a state. So
/// `Hamilton` is in New Zealand in a text about that country, and `Portland` is
/// not in Australia.
fn has_place(country: RegionCode, name: &str) -> bool {
    // The table of the regions has no `Victoria`, as it is a first name.
    if (country.as_str(), name) == ("AU", "Victoria") {
        return true;
    }
    let found = BundledGazetteer::get().lookup(name);
    let largest = found.iter().map(|city| city.population()).max().unwrap_or(0);
    let own = found.iter().filter(|city| city.country_code() == Some(country.as_str()));
    own.map(|city| city.population()).any(|people| people.saturating_mul(10) >= largest)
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
