//! The names of countries, of their regions and of their people in running
//! text, and the step that writes them as entities.
//!
//! The gazetteers have cities, so an article that says `Australia`,
//! `Queensland` and `Australian` has no place by their names. This finds
//! these three kinds of names ([`CountryWord`]) and tells a name that means
//! the country from one that does not:
//!
//! - A part of a longer name, by the word before it or after it: `Bank of
//!   England`, `Air France`, `Hong Kong Island`. `New South Wales` is a name
//!   of the list itself, and `New England`, `South America` and `Peru,
//!   Indiana` are no countries.
//! - `Turkey`, `Guinea` and `Réunion`, which are words, and `Chad`, `Jordan`
//!   and `Alberta`, which are names of people. Such a name needs a sign of
//!   the country: a word before it (`in Chad`), its state after it
//!   (`Turkey's parliament`), another country beside it in a list, or
//!   elsewhere in the text its nationality word. `Georgia` and `Jersey` are
//!   the state and New Jersey unless the text shows the others.
//! - A nationality word that names a thing (`French fries`, `Indian
//!   summer`), a language (`in English`, `the Dutch word`), a people of
//!   another country (`Native American`), or that is a word (`Polish the
//!   table`).
//!
//! A name counts with a capital, and in capitals. A text without capitals
//! has none of these names.

mod annotate;
mod context;
mod doubt;
mod elsewhere;
mod person;
mod reading;
mod scan;
mod score;
#[cfg(test)]
mod tests;
mod words;

use turbo_analysis::Span;
use turbo_analysis_layers::RegionCode;

pub use annotate::{CountryAnnotator, NATIONALITY_TYPE};
pub use score::NATIONALITY_WEIGHT;

use crate::DEFAULT_LOCATION_TYPE;
pub(crate) use doubt::{Sign, signs};
pub(crate) use elsewhere::{country_with_state, is_short_state};
pub(crate) use person::is_behind_first_name;
pub(crate) use reading::{OnSpan, Reading, state_after};
use scan::Found;
use score::Use;

/// Which kind of name says a country.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CountryWord {
    /// Its name, a short one too (`Australia`, `U.S.`).
    Country,
    /// The name of one of its first-level regions (`Queensland`).
    Region,
    /// The word for its people and things (`Australian`, `Danes`).
    Nationality,
}

/// One name that says a country.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CountryMention {
    pub span: Span,
    pub country: RegionCode,
    pub word: CountryWord,
    /// How sure it is. A name that the text uses as a country's or a
    /// region's has [`PLACE_SCORE`](crate::PLACE_SCORE) or more, and one that
    /// is a part of a longer name, a word or a person's has less. Each
    /// nationality word has the same score, below that too.
    pub score: f64,
}

/// The names of countries, their regions and their people in `text`, in text
/// order and without overlaps. The time grows with the length of the text.
pub fn find_countries(text: &str) -> Vec<CountryMention> {
    let mention = |(f, used): (Found, Use)| CountryMention {
        span: f.span,
        country: f.country,
        word: f.word,
        score: used.score(),
    };
    Reading::of(text).mentions().map(mention).collect()
}

/// The country of a location entity on `span` when its text is a country's
/// or a region's name: that of `Florida` is the United States, where the
/// gazetteer has a city in Uruguay. `None` for a city before a region of
/// another country (`Ontario, California`).
pub(crate) fn country_of(text: &str, span: Span) -> Option<RegionCode> {
    let found = scan::whole(&text[span.range()]).filter(|f| f.word != CountryWord::Nationality)?;
    elsewhere::town(&text[span.end as usize..], Some(found.country)).is_none().then_some(found.country)
}

/// Whether `name` is that of a country, and not of a region.
pub(crate) fn is_country(name: &str) -> bool {
    scan::whole(name).is_some_and(|f| f.word == CountryWord::Country)
}

/// The country of a nationality word.
pub(crate) fn country_of_nationality(word: &str) -> Option<RegionCode> {
    scan::whole(word).filter(|f| f.word == CountryWord::Nationality).map(|f| f.country)
}

/// The country an entity of [`CountryAnnotator`] on `span` of `text` names,
/// by its type `kind`: that of a country, a region or a nationality word.
/// `None` for an entity that names none, such as a city.
///
/// ```
/// use turbo_analysis::Span;
/// use turbo_geo::{NATIONALITY_TYPE, country_of_entity};
///
/// let text = "Queensland police met French officers in Cairns";
/// let country = |start, end, kind| country_of_entity(text, Span::new(start, end), kind);
/// assert_eq!(country(0, 10, "location").unwrap().as_str(), "AU");
/// assert_eq!(country(22, 28, NATIONALITY_TYPE).unwrap().as_str(), "FR");
/// assert_eq!(country(41, 47, "location"), None);
/// ```
pub fn country_of_entity(text: &str, span: Span, kind: &str) -> Option<RegionCode> {
    let surface = text.get(span.range())?;
    if kind.eq_ignore_ascii_case(NATIONALITY_TYPE) {
        return country_of_nationality(surface);
    }
    if kind.eq_ignore_ascii_case(DEFAULT_LOCATION_TYPE) { country_of(text, span) } else { None }
}

/// Decides the names that are words or a person's too by the rest of the
/// text. One is a country next to another country in a list, and everywhere
/// in a text that has a sure name or a nationality word of the same country.
/// In any other text one that is [`Use::Likely`] is a country when all the
/// others are, too.
fn settle(text: &str, found: &mut [(Found, Use)]) {
    let open = |used: Use| matches!(used, Use::Bare | Use::Likely);
    if !found.iter().any(|f| open(f.1)) {
        return;
    }
    let next_to = |a: &(Found, Use), b: &(Found, Use), country: &(Found, Use)| {
        let gap = text.get(a.0.span.end as usize..b.0.span.start as usize);
        country.1 == Use::Place
            && country.0.word == CountryWord::Country
            && gap.is_some_and(|gap| elsewhere::LIST_GAPS.contains(&gap))
    };
    for i in 1..found.len() {
        if open(found[i].1) && next_to(&found[i - 1], &found[i], &found[i - 1]) {
            found[i].1 = Use::Place;
        }
    }
    for i in (1..found.len()).rev() {
        if open(found[i - 1].1) && next_to(&found[i - 1], &found[i], &found[i]) {
            found[i - 1].1 = Use::Place;
        }
    }
    let countries = |uses: &[Use]| {
        let mut countries: Vec<RegionCode> =
            found.iter().filter(|f| uses.contains(&f.1)).map(|f| f.0.country).collect();
        countries.sort_unstable();
        countries
    };
    let (shown, bare) = (countries(&[Use::Place, Use::Nationality]), countries(&[Use::Bare]));
    for f in found.iter_mut().filter(|f| open(f.1)) {
        let has = |countries: &[RegionCode]| countries.binary_search(&f.0.country).is_ok();
        f.1 = if has(&shown) || !has(&bare) { Use::Place } else { Use::Bare };
    }
}
