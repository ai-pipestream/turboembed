//! Document-level region ballot annotator (`opennlp.tools.geo.DocumentRegionAnnotator`).
//!
//! Reads `(View, Entities, Locations)` and writes `(Regions,)`, combining:
//! 1. The first [`Locations`] resolution per location-typed entity mention,
//!    weighted by its resolution confidence when its entry carries a country
//!    code.
//! 2. English country display-name matching (`0.95` weight) for location-typed
//!    entity mentions that the geocoder left unresolved or resolved to a
//!    country-less entry.
//!    With [`DocumentRegionAnnotator::with_country_names`] a country's or a
//!    region's name comes before the resolution, and nationality entities
//!    vote too.
//! 3. Country flag emoji pairs (`U+1F1E6..=U+1F1FF` decoding to an assigned
//!    ISO 3166-1 alpha-2 country code, scanned left-to-right non-overlapping)
//!    across the document text (`0.95` weight).

pub(crate) mod tables;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap, HashSet};

use turbo_analysis::{Annotator, Error, Refs, Span, View};
use turbo_analysis_layers::{Entities, MarginError, RegionCode, RegionVote, Regions, ScoreError};
use turbo_unicode::GeneralCategory;
use turbo_unicode::category::general_category;
use turbo_unicode::java::to_lowercase;
use turbo_unicode::normalize::{Form, normalize};

use self::tables::{is_assigned_iso_country, lookup_english_country};
use crate::country::{NATIONALITY_TYPE, NATIONALITY_WEIGHT, OnSpan, Reading, country_of_nationality, state_after};
use crate::geocode::{
    DEFAULT_LOCATION_TYPE, GeocodeError, Locations, hash_location_types, hash_with_options, normalize_location_types,
};

const COUNTRY_NAME_CONFIDENCE: f64 = 0.95;
const FLAG_EMOJI_CONFIDENCE: f64 = 0.95;
const REGIONAL_INDICATOR_A: u32 = 0x1F1E6;
const REGIONAL_INDICATOR_Z: u32 = 0x1F1FF;

/// Reusable two-buffer scratch space for normalizing and accent-stripping
/// candidate country surface strings without per-entity heap allocations.
#[derive(Default)]
struct CountryNameScratch {
    buf_a: String,
    buf_b: String,
}

impl CountryNameScratch {
    fn country_code_for_name(&mut self, mention: &str) -> Option<RegionCode> {
        country_code_for_name(mention, &mut self.buf_a, &mut self.buf_b)
    }
}

/// Whether ISO 3166-1 gives `code` to a country. `UK` is reserved and not
/// given to one: the code of the United Kingdom is `GB`.
pub fn is_country_code(code: RegionCode) -> bool {
    is_assigned_iso_country(code.bytes())
}

/// The country an English country name names (`Kuwait`, `KUWAIT`,
/// `Côte d'Ivoire`), read as the region vote reads a country mention
/// (`country_code_for_name`): the PII city scanner uses it to leave
/// country names that a city shares (`Luxembourg`, `Djibouti`) out of
/// its bare reading.
pub fn english_country(name: &str) -> Option<RegionCode> {
    country_code_for_name(name, &mut String::new(), &mut String::new())
}

/// The one country-name normalization both region votes and
/// spatial scoring use: NFKC, curly apostrophes read as `'`,
/// whitespace collapsed to one space, lowercased, trimmed of
/// whitespace at the ends (table keys keep meaningful
/// punctuation, as in `myanmar (burma)`); when that names no country,
/// the same with non-spacing marks stripped.
pub(crate) fn country_code_for_name(raw: &str, buf_a: &mut String, buf_b: &mut String) -> Option<RegionCode> {
    buf_a.clear();
    normalize(Form::Nfkc, raw, buf_a);
    buf_b.clear();
    let mut prev_ws = false;
    for ch in buf_a.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                buf_b.push(' ');
                prev_ws = true;
            }
        } else {
            buf_b.push(if ch == '\u{2019}' { '\'' } else { ch });
            prev_ws = false;
        }
    }
    buf_a.clear();
    to_lowercase(buf_b, buf_a);
    let normalized = buf_a.trim_matches(|c: char| c.is_whitespace());
    if normalized.is_empty() {
        return None;
    }
    if let Some(code) = lookup_english_country(normalized) {
        return Some(code);
    }
    buf_b.clear();
    normalize(Form::Nfd, normalized, buf_b);
    buf_a.clear();
    buf_a.extend(buf_b.chars().filter(|&c| general_category(c) != GeneralCategory::Mn));
    lookup_english_country(buf_a)
}

fn is_regional_indicator(c: char) -> bool {
    let cp = c as u32;
    (REGIONAL_INDICATOR_A..=REGIONAL_INDICATOR_Z).contains(&cp)
}

/// The summed vote weight per country, in region code order, so the total
/// is summed in one fixed order.
type Weights = BTreeMap<RegionCode, f64>;

fn add_vote(weights: &mut Weights, country: RegionCode, weight: f64) {
    *weights.entry(country).or_insert(0.0) += weight;
}

fn add_flag_emoji_votes(text: &str, weights: &mut Weights, mut counted: impl FnMut(RegionCode, &str, Span)) {
    let mut chars = text.char_indices().peekable();
    while let Some((at, first)) = chars.next() {
        if !is_regional_indicator(first) {
            continue;
        }
        let Some(&(second_at, second)) = chars.peek() else {
            break;
        };
        if !is_regional_indicator(second) {
            continue;
        }
        let _ = chars.next();
        let bytes =
            [b'A' + (first as u32 - REGIONAL_INDICATOR_A) as u8, b'A' + (second as u32 - REGIONAL_INDICATOR_A) as u8];
        if is_assigned_iso_country(bytes)
            && let Some(code) = RegionCode::new(bytes)
        {
            add_vote(weights, code, FLAG_EMOJI_CONFIDENCE);
            let end = second_at + second.len_utf8();
            counted(code, code.as_str(), Span::new(at as u32, end as u32));
        }
    }
}

/// Aggregates resolved location mentions, English country-name mentions and
/// country flag emojis into the document-scoped `turbo:regions` ballot
/// (`opennlp.tools.geo.DocumentRegionAnnotator`).
///
/// Each location entity votes, whatever its own score unless
/// [`with_min_score`](DocumentRegionAnnotator::with_min_score) names the
/// least: a resolved one with the confidence of its [`Locations`] row, which
/// says how sure the geocoder is of the city and not whether the text means a
/// city at all. The entities must therefore be places already. Those of
/// [`NameAnnotator`](crate::NameAnnotator) are with a score of
/// [`PLACE_SCORE`](crate::PLACE_SCORE) or more; a doubtful one, such as a
/// person's family name, can give the vote to a country the text does not
/// name.
pub struct DocumentRegionAnnotator {
    location_types: HashSet<String>,
    min_score: f64,
    country_names: bool,
}

impl Default for DocumentRegionAnnotator {
    fn default() -> Self {
        Self::new()
    }
}

impl DocumentRegionAnnotator {
    /// Creates a region annotator that considers entities typed `"location"`
    /// (case-insensitively).
    pub fn new() -> DocumentRegionAnnotator {
        let mut location_types = HashSet::new();
        location_types.insert(DEFAULT_LOCATION_TYPE.to_string());
        DocumentRegionAnnotator { location_types, min_score: 0.0, country_names: false }
    }

    /// Creates a region annotator that considers entities whose type label
    /// matches any element of `location_types` case-insensitively (`Locale.ROOT`).
    pub fn with_location_types<'a>(
        location_types: impl IntoIterator<Item = &'a str>,
    ) -> Result<DocumentRegionAnnotator, GeocodeError> {
        Ok(DocumentRegionAnnotator {
            location_types: normalize_location_types(location_types)?,
            ..DocumentRegionAnnotator::new()
        })
    }

    /// Leaves out the location entities with a score less than `min_score`,
    /// a number from 0 to 1. An entity with a score of 0 has none and votes
    /// ([`Entities::is_below`]). The other votes are the same with it. For
    /// the names of [`NameAnnotator`](crate::NameAnnotator) and
    /// [`CountryAnnotator`](crate::CountryAnnotator) that is
    /// [`PLACE_SCORE`](crate::PLACE_SCORE).
    pub fn with_min_score(mut self, min_score: f64) -> Result<DocumentRegionAnnotator, ScoreError> {
        self.min_score = ScoreError::check(min_score)?;
        Ok(self)
    }

    /// Counts what [`CountryAnnotator`](crate::CountryAnnotator) writes. A
    /// location entity with the name of a country or a region votes for that
    /// country at 0.95, before any resolution of it: `Florida` is the United
    /// States and not the city in Uruguay. This knows more names than the
    /// vote does without it, `Turkey`, `England` and `Queensland` among them.
    /// A name that the text gives to a town (`Cuba, Mo.`) votes for the
    /// country of the town, and one that is a part of a longer name
    /// (`Singapore Airlines`), a word or a person's (`Emma Holland`) has no
    /// vote, whatever the geocoder made of it.
    /// An entity of the type [`NATIONALITY_TYPE`] votes for its country at
    /// [`NATIONALITY_WEIGHT`].
    pub fn with_country_names(mut self) -> DocumentRegionAnnotator {
        self.country_names = true;
        self
    }

    /// Returns the winning vote when the top row of `ballot` leads the runner-up
    /// (or `0.0` when `ballot` has one row) by at least `min_margin`
    /// (`DocumentRegionAnnotator.winner`).
    pub fn winner(ballot: &Regions, min_margin: f64) -> Result<Option<RegionVote>, MarginError> {
        ballot.winner(min_margin)
    }

    /// Whether the names of [`Reading`] count.
    pub(crate) fn counts_country_names(&self) -> bool {
        self.country_names
    }

    /// The vote on the entities and flags of `view`, with the names of its
    /// `reading` if these count. Calls `counted` with each name that spoke for
    /// a country, and where the text has it.
    pub(crate) fn vote(
        &self,
        view: &View,
        entities: &Entities,
        locations: &Locations,
        reading: Option<&Reading>,
        mut counted: impl FnMut(RegionCode, &str, Span),
    ) -> Result<Regions, Error> {
        let fail = |detail: String| Error::Annotator { annotator: Self::ID, detail };
        if entities.spans.view() != view.id() || locations.spans.view() != view.id() {
            return Err(fail("entities or locations are in a different view".into()));
        }

        let mut first_by_span: HashMap<Span, usize> = HashMap::new();
        for (ix, span) in locations.spans.iter() {
            first_by_span.entry(span).or_insert(ix.get());
        }

        let mut weights = Weights::new();
        let mut lower_buf = String::new();
        let mut name_scratch = CountryNameScratch::default();
        let text = view.text();

        for (ix, span) in entities.spans.iter() {
            lower_buf.clear();
            to_lowercase(entities.kinds.label(entities.kind[ix.get()]), &mut lower_buf);
            let location = self.location_types.contains(&lower_buf);
            let nationality = self.country_names && lower_buf == NATIONALITY_TYPE;
            if !nationality && (!location || entities.is_below(ix.get(), self.min_score)) {
                continue;
            }
            let surface = text
                .get(span.range())
                .ok_or_else(|| fail(format!("mention span {span:?} is outside the text or off a UTF-8 boundary")))?;
            if nationality {
                if let Some(country) = country_of_nationality(surface) {
                    add_vote(&mut weights, country, NATIONALITY_WEIGHT);
                    counted(country, surface, span);
                }
                continue;
            }
            match reading.map_or(OnSpan::None, |reading| reading.on(text, span)) {
                OnSpan::Country(country) => {
                    add_vote(&mut weights, country, COUNTRY_NAME_CONFIDENCE);
                    counted(country, surface, span);
                    continue;
                }
                OnSpan::Town(_) | OnSpan::Doubt => continue,
                OnSpan::None => {}
            }
            let resolved = first_by_span
                .get(&span)
                .and_then(|&at| Some((locations.entry[at].region_code()?, locations.confidence[at])));
            // The state behind a city is surer than the largest city with
            // its name (`Cambridge, Mass.`).
            let state =
                self.country_names.then(|| state_after(text, span, resolved.map(|(country, _)| country))).flatten();
            let resolved = state.map(|country| (country, COUNTRY_NAME_CONFIDENCE)).or(resolved);
            let named = || Some((name_scratch.country_code_for_name(surface)?, COUNTRY_NAME_CONFIDENCE));
            if let Some((country, weight)) = resolved.or_else(named) {
                add_vote(&mut weights, country, weight);
                counted(country, surface, span);
            }
        }
        for (span, country) in reading.into_iter().flat_map(Reading::towns) {
            add_vote(&mut weights, country, COUNTRY_NAME_CONFIDENCE);
            counted(country, &text[span.range()], span);
        }

        add_flag_emoji_votes(text, &mut weights, &mut counted);

        let mut total = 0.0;
        let mut positive: Vec<(RegionCode, f64)> = Vec::with_capacity(weights.len());
        for (&country, &w) in &weights {
            if w > 0.0 {
                total += w;
                positive.push((country, w));
            }
        }
        let mut ballot = Regions::new();
        if total <= 0.0 {
            return Ok(ballot);
        }

        let mut rows: Vec<RegionVote> =
            positive.into_iter().filter_map(|(country, w)| RegionVote::new(country, w / total).ok()).collect();
        rows.sort_by(|a, b| b.share.total_cmp(&a.share).then_with(|| a.country_code.cmp(&b.country_code)));
        for row in rows {
            ballot.push(row);
        }
        Ok(ballot)
    }
}

impl Annotator for DocumentRegionAnnotator {
    const ID: &'static str = "turbo-geo:document-region";
    type Reads = (View, Entities, Locations);
    type Writes = (Regions,);

    fn annotate(&self, (view, entities, locations): Refs<'_, Self>) -> Result<(Regions,), Error> {
        let reading = self.country_names.then(|| Reading::of(view.text()));
        self.vote(view, entities, locations, reading.as_ref(), |_, _, _| {}).map(|ballot| (ballot,))
    }

    fn config_hash(&self) -> u64 {
        let hash = hash_location_types(turbo_analysis::FNV1A_OFFSET_BASIS, &self.location_types);
        hash_with_options(hash, self.min_score, self.country_names)
    }
}

#[cfg(test)]
mod country_key_tests {
    #[test]
    fn whitespace_and_case_variants_resolve_the_same() {
        let (mut a, mut b) = (String::new(), String::new());
        let us = super::country_code_for_name("United States", &mut a, &mut b);
        assert!(us.is_some());
        assert_eq!(super::country_code_for_name("United\nStates", &mut a, &mut b), us);
        let ci = super::country_code_for_name("C\u{00F4}te d\u{2019}Ivoire", &mut a, &mut b);
        assert!(ci.is_some());
        assert_eq!(super::country_code_for_name("C\u{00D4}TE D'IVOIRE", &mut a, &mut b), ci);
    }

    #[test]
    fn parenthesized_country_names_keep_their_closing_paren() {
        let (mut a, mut b) = (String::new(), String::new());
        let mm = super::country_code_for_name("Myanmar (Burma)", &mut a, &mut b);
        assert_eq!(mm.map(|c| c.as_str().to_string()), Some("MM".to_string()));
    }
}
