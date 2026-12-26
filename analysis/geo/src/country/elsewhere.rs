//! The names of a country that are another place's in a text: a town in
//! another country (`Peru, Indiana`, `Cuba, Mo.`), and the state of Georgia.

use std::collections::HashMap;

use turbo_analysis_layers::RegionCode;

use super::CountryWord;
use super::scan::{Found, whole, word_end};
use super::score::Use;
use crate::us_states::US_STATES;

/// The states as a newspaper shortens them, `Alaska`, `Hawaii`, `Idaho`,
/// `Iowa`, `Maine`, `Ohio`, `Texas` and `Utah` aside, which it does not.
const SHORT_STATES: [&str; 45] = [
    "Ala.", "Ariz.", "Ark.", "Calif.", "Colo.", "Conn.", "Del.", "Fla.", "Ga.", "Ill.", "Ind.", "Kan.", "Kans.", "Ky.",
    "La.", "Mass.", "Md.", "Mich.", "Minn.", "Miss.", "Mo.", "Mont.", "N.C.", "N.D.", "N.H.", "N.J.", "N.M.", "N.Y.",
    "Neb.", "Nev.", "Okla.", "Ore.", "Pa.", "Penn.", "R.I.", "S.C.", "S.D.", "Tenn.", "Tex.", "Va.", "Vt.", "W.Va.",
    "Wash.", "Wis.", "Wyo.",
];
/// Other American places that a comma and a town come before.
const AMERICAN: [&str; 4] = ["Brooklyn", "New York", "Queens", "Virginia"];
/// The cities of the country Georgia that a text names it after.
const GEORGIAN: [&str; 7] = ["Batumi", "Gori", "Kutaisi", "Poti", "Rustavi", "Tbilisi", "Zugdidi"];

/// Whether `name` is a state as a newspaper shortens it.
pub(crate) fn is_short_state(name: &str) -> bool {
    SHORT_STATES.contains(&name)
}

/// The short forms of the states of a country that are those of American
/// states, too.
const OWN_STATES: [(&str, &str); 1] = [("AU", "WA")];

/// Whether the short form `state` is one of a state of `country`.
pub(crate) fn is_own_state(country: RegionCode, state: &str) -> bool {
    OWN_STATES.contains(&(country.as_str(), state))
}

/// What stands between two names of a list.
pub(super) const LIST_GAPS: [&str; 4] = [", ", " and ", ", and ", " or "];

/// The country of the town that a name of `country` is by the state or the
/// region after a comma: the United States in `Peru, Indiana` and `Lebanon,
/// Pa.` In `Canada, Georgia and Texas` a list goes on, and there is none.
pub(super) fn town(after: &str, country: Option<RegionCode>) -> Option<RegionCode> {
    let rest = after.strip_prefix(", ")?;
    let us = RegionCode::new(*b"US").filter(|&us| Some(us) != country);
    if SHORT_STATES.iter().any(|s| rest.starts_with(s) && !rest[s.len()..].starts_with(char::is_alphanumeric)) {
        return us;
    }
    let end = word_end(rest, 0);
    let word = &rest[..end];
    if word.len() == 2 && US_STATES.iter().any(|s| s.1 == word) {
        // `Perth, WA` is in Western Australia.
        return us.filter(|_| country.is_none_or(|country| !is_own_state(country, word)));
    }
    let american = |name: &&&str| rest.starts_with(**name) && word_end(rest, name.len()) == name.len();
    let american = AMERICAN.iter().find(american).map(|name| (us, name.len()));
    // A region has one word or two (`New Mexico`).
    let two = end + 1 + rest.get(end + 1..).map_or(0, |next| word_end(next, 0));
    let region = || {
        let found = [two, end].into_iter().filter_map(|end| whole(rest.get(..end)?));
        found.into_iter().find(|f| f.word == CountryWord::Region).map(|f| (Some(f.country), f.span.end as usize))
    };
    let georgia = || (word == "Georgia").then_some((us, end));
    let (place, end) = american.or_else(region).or_else(georgia)?;
    place.filter(|&place| Some(place) != country && !in_list(&rest[end..]))
}

/// Whether the text after a name goes on with another one as a list does.
fn in_list(after: &str) -> bool {
    let next = |gap: &str| {
        let rest = after.strip_prefix(gap)?;
        let end = word_end(rest, 0);
        let two = end + 1 + rest.get(end + 1..).map_or(0, |next| word_end(next, 0));
        let ends = [two, end].into_iter().filter_map(|end| Some((whole(rest.get(..end)?)?, end)));
        ends.into_iter().find(|(f, _)| f.word != CountryWord::Nationality).map(|(_, end)| &rest[end..])
    };
    let last = [" and ", ", and ", " or ", " & "].iter().any(|gap| next(gap).is_some());
    // `Mexico, Texas, Arizona and Utah`, and not `Lebanon, Ohio, Texas said`
    last || next(", ").is_some_and(|rest| LIST_GAPS.iter().any(|gap| rest.starts_with(gap)))
}

/// Reads the names of a text that has decided what one of them is: a town
/// is one everywhere in the text, and so is the state of Georgia.
pub(super) fn carry(text: &str, found: &mut [(Found, Use)]) {
    let name = |f: &Found| text[f.span.range()].to_ascii_lowercase();
    let mut towns: HashMap<String, RegionCode> = HashMap::new();
    for (f, used) in found.iter() {
        if let Use::Town(country) = used {
            towns.insert(name(f), *country);
        }
    }
    if !towns.is_empty() {
        for (f, used) in found.iter_mut() {
            if let Some(&country) = towns.get(&name(f)) {
                *used = Use::Town(country);
            }
        }
    }
    if let Some(us) = american_georgia(text, found) {
        for (f, used) in found.iter_mut().filter(|(f, _)| f.country.as_str() == "GE") {
            // The people of the state, and the style of a house.
            *used = if f.word == CountryWord::Nationality { Use::Thing } else { Use::Town(us) };
        }
    }
}

/// The United States when `Georgia` is the state in `text`: after a city and
/// a comma, or beside another state in a list.
fn american_georgia(text: &str, found: &[(Found, Use)]) -> Option<RegionCode> {
    let us = RegionCode::new(*b"US")?;
    let is_georgia = |f: &Found| text[f.span.range()].eq_ignore_ascii_case("georgia");
    if GEORGIAN.iter().any(|city| text.contains(city)) || !found.iter().any(|f| is_georgia(&f.0)) {
        return None;
    }
    let is_state = |f: &Found| f.word == CountryWord::Region && f.country == us;
    let beside = found.windows(2).any(|pair| {
        let (a, b) = (&pair[0].0, &pair[1].0);
        let gap = text.get(a.span.end as usize..b.span.start as usize);
        (is_georgia(a) && is_state(b) || is_state(a) && is_georgia(b)) && gap.is_some_and(|g| LIST_GAPS.contains(&g))
    });
    let after_city = |at: usize| {
        let f = &found[at].0;
        let Some(before) = text[..f.span.start as usize].strip_suffix(", ") else { return false };
        // `Canada, Georgia and Peru`: a country is no city, but a town with
        // the name of one is (`Peru, Georgia`).
        let country =
            at > 0 && found[at - 1].0.span.end as usize == before.len() && !matches!(found[at - 1].1, Use::Town(_));
        let word = before.rsplit(|c: char| !c.is_alphanumeric()).next().unwrap_or("");
        !country && word.starts_with(char::is_uppercase)
    };
    (beside || (0..found.len()).any(|i| is_georgia(&found[i].0) && after_city(i))).then_some(us)
}
