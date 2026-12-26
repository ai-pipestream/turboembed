//! The dateline a news text starts with: `SYDNEY, Jan 27 (Agency) -`.

use turbo_analysis::Span;
use turbo_analysis_layers::RegionCode;

use crate::us_states::US_STATES;

/// How many lines from the first are looked at, since a headline and a
/// byline come before it.
const LINES: usize = 4;
/// The most bytes of a dateline.
const LONGEST: usize = 100;
/// The months, as a dateline shortens them too.
const MONTHS: [&str; 12] = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
const WEEKDAYS: [&str; 7] = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"];
/// The Canadian provinces, each as a newspaper shortens it too.
const PROVINCES: [(&str, &str); 10] = [
    ("Alberta", "Alta."),
    ("British Columbia", "B.C."),
    ("Manitoba", "Man."),
    ("New Brunswick", "N.B."),
    ("Newfoundland", "N.L."),
    ("Nova Scotia", "N.S."),
    ("Ontario", "Ont."),
    ("Prince Edward Island", "P.E.I."),
    ("Quebec", "Que."),
    ("Saskatchewan", "Sask."),
];

/// The news agencies that write for papers of all countries, so that `$` is the
/// US dollar in their stories from everywhere and another dollar has its
/// letters (`A$14.20`). An agency of one country, such as AAP in Australia,
/// writes `$` for the dollar of its own and is not here.
const INTERNATIONAL: [&str; 8] = [
    "AFP",
    "AP",
    "Agence France-Presse",
    "Associated Press",
    "Bloomberg",
    "Dow Jones",
    "Reuters",
    "The Associated Press",
];

/// The place of a dateline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Dateline {
    pub(crate) place: Span,
    /// The country of the state or the province behind it (`MOLINE, Ill. -`,
    /// `VICTORIA, B.C. -`).
    pub(crate) country: Option<RegionCode>,
}

/// The dateline of `text`: a place, a date or an agency behind it, and then
/// a dash or a colon. Without either of the two the place has to be in
/// capitals and of more than one word, or with a state behind it, since one
/// word can be any (`SALE - all shoes $20`). `WASHINGTON -` is American as
/// the city, as the state and as a heading, so it needs neither. One with
/// another name behind the place is none here: a paper adds the country where
/// its readers are abroad (`SYDNEY, Australia -`), so the place says little of
/// its money.
pub(crate) fn dateline(text: &str) -> Option<Dateline> {
    first_lines(text).find_map(|(start, line)| read(line, start))
}

/// Whether the dateline of `text` names one of the [`INTERNATIONAL`]
/// agencies. The dateline can be one that [`dateline`] does not take the
/// place of (`PERTH, Australia (AP) -`), or have no place (`(Bloomberg) --`).
pub(crate) fn is_of_international_agency(text: &str) -> bool {
    first_lines(text).any(|(_, line)| {
        line.match_indices(')').any(|(end, _)| {
            let behind = line[end + 1..].trim_start();
            let dash = behind.starts_with(['-', '\u{2013}', '\u{2014}', ':']);
            let agency = line[..end].rsplit_once('(').map_or("", |(_, agency)| agency);
            dash && agency.split([',', '/']).any(|name| is_international(name.trim()))
        })
    })
}

/// Whether `name` starts with that of such an agency (`Dow Jones Newswires`).
fn is_international(name: &str) -> bool {
    INTERNATIONAL.iter().any(|agency| {
        let same = name.get(..agency.len()).is_some_and(|start| start.eq_ignore_ascii_case(agency));
        same && name.starts_with(char::is_uppercase) && !name[agency.len()..].starts_with(char::is_alphanumeric)
    })
}

/// The first lines of `text` that are not blank, without the space before
/// each and cut to the length of a dateline, with the place each starts at.
fn first_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    let mut at = 0;
    let lines = text.split_inclusive('\n').map(move |line| {
        let start = at + (line.len() - line.trim_start().len());
        at += line.len();
        (start, line.trim_start())
    });
    let lines = lines.filter(|(_, line)| !line.is_empty()).take(LINES);
    lines.map(|(start, line)| (start, &line[..line.floor_char_boundary(LONGEST)]))
}

fn read(line: &str, start: usize) -> Option<Dateline> {
    let ends = [" - ", " -- ", "--", " \u{2013} ", " \u{2014} ", "\u{2014}", ": "];
    let end = ends.iter().filter_map(|end| line.find(end)).min()?;
    let mut head = line[..end].trim_end();
    let mut sign = false;
    if let Some((rest, agency)) = head.strip_suffix(')').and_then(|h| h.rsplit_once('(')) {
        if !agency.starts_with(char::is_uppercase) {
            return None;
        }
        (head, sign) = (rest.trim_end(), true);
    }
    let mut parts = head.split(',').map(str::trim);
    let mut place = parts.next()?;
    // `SYDNEY Jan 27 -`
    if let Some((name, _)) = place.split_once(' ').filter(|(_, rest)| is_date(rest)) {
        (place, sign) = (name, true);
    }
    let mut country = None;
    for (i, part) in parts.enumerate() {
        if is_date(part) || is_year(part) {
            sign = true;
        } else if i == 0
            && let Some(of) = country_of_state(part)
        {
            country = Some(of);
        } else {
            return None;
        }
    }
    let of_name = |c: char| c.is_alphabetic() || matches!(c, ' ' | '.' | '\'' | '\u{2019}' | '-');
    let words = place.split(' ').all(|word| word.starts_with(char::is_uppercase));
    let capitals = place.chars().filter(|c| c.is_alphabetic()).count() > 2 && !place.contains(char::is_lowercase);
    let is_place = !place.is_empty() && place.chars().all(of_name) && words;
    // It stands alone, as the city or the state, and the table of cities has
    // it under a longer name.
    let country = country.or_else(|| RegionCode::new(*b"US").filter(|_| place.eq_ignore_ascii_case("washington")));
    let shown = sign || capitals && (place.contains(' ') || country.is_some());
    (is_place && shown).then(|| Dateline { place: Span::new(start as u32, (start + place.len()) as u32), country })
}

/// `Jan 27`, `Jan. 27`, `27 January`, `27 January 2011`, `Thursday`
fn is_date(part: &str) -> bool {
    let month = |word: &str| {
        let word = word.trim_end_matches('.').to_ascii_lowercase();
        word.len() > 2 && word.len() < 10 && MONTHS.iter().any(|m| word.starts_with(m))
    };
    let day = |word: &str| (1..=2).contains(&word.len()) && word.bytes().all(|b| b.is_ascii_digit());
    let of_year = |a: &str, b: &str| month(a) && day(b) || day(a) && month(b);
    match part.split(' ').collect::<Vec<_>>()[..] {
        [a] => WEEKDAYS.iter().any(|name| a.eq_ignore_ascii_case(name)),
        [a, b] => of_year(a, b),
        [a, b, year] => of_year(a, b) && is_year(year),
        _ => false,
    }
}

fn is_year(part: &str) -> bool {
    part.len() == 4 && part.bytes().all(|b| b.is_ascii_digit())
}

/// The country of a state or a province, by its name or a short form of it.
pub(crate) fn country_of_state(part: &str) -> Option<RegionCode> {
    let is = |(name, short): &(&str, &str)| [*name, *short].contains(&part);
    if part == "D.C." || US_STATES.iter().any(is) || crate::country::is_short_state(part) {
        return RegionCode::new(*b"US");
    }
    PROVINCES.iter().any(is).then(|| RegionCode::new(*b"CA")).flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn place(text: &str) -> Option<&str> {
        dateline(text).map(|d| &text[d.place.range()])
    }

    /// The place with the country of the state behind it.
    fn with_state(text: &str) -> Option<(&str, String)> {
        dateline(text).map(|d| (&text[d.place.range()], d.country.map_or(String::new(), |c| c.to_string())))
    }

    #[test]
    fn a_dateline_starts_the_text() {
        for (text, want) in [
            ("SYDNEY (Agency) - Shares fell.", "SYDNEY"),
            ("SYDNEY, Jan 27 (Agency) - Shares fell.", "SYDNEY"),
            ("Sydney, January 27, 2011 \u{2014} Shares fell.", "Sydney"),
            ("Sydney (Agency) -- Shares fell.", "Sydney"),
            ("SYDNEY Jan. 27 - Shares fell.", "SYDNEY"),
            ("SYDNEY, Thursday - Shares fell.", "SYDNEY"),
            ("SYDNEY, Thursday, January 27 - Shares fell.", "SYDNEY"),
            ("SYDNEY, 27 January 2011 - Shares fell.", "SYDNEY"),
            ("SYDNEY, 27 January: Shares fell.", "SYDNEY"),
            ("LOS ANGELES, 27 Jan \u{2013} Shares fell.", "LOS ANGELES"),
            ("LOS ANGELES - Shares fell.", "LOS ANGELES"),
            ("LOS ANGELES: Shares fell.", "LOS ANGELES"),
            ("Shares Fall\nBy A. Reporter\n\n  LOS ANGELES\u{2014}Shares fell.", "LOS ANGELES"),
            ("ST. JOHN'S - Shares fell.", "ST. JOHN'S"),
            ("one\ntwo\nthree\nLOS ANGELES - Shares fell.", "LOS ANGELES"),
        ] {
            assert_eq!(with_state(text), Some((want, String::new())), "{text}");
        }
        for (text, place, country) in [
            ("WASHINGTON, Jan 27 - The Senate voted.", "WASHINGTON", "US"),
            ("WASHINGTON - The Senate voted.", "WASHINGTON", "US"),
            ("WASHINGTON, D.C. - The Senate voted.", "WASHINGTON", "US"),
            ("MOLINE, Ill. - Shares fell.", "MOLINE", "US"),
            ("MOLINE, Ohio (Agency) - Shares fell.", "MOLINE", "US"),
            ("MOLINE, NY - Shares fell.", "MOLINE", "US"),
            ("ULM, NY - Shares fell.", "ULM", "US"),
            ("VICTORIA, B.C. - Shares fell.", "VICTORIA", "CA"),
            ("LONDON, Ontario, Jan 27 - Shares fell.", "LONDON", "CA"),
        ] {
            assert_eq!(with_state(text), Some((place, country.into())), "{text}");
        }
    }

    #[test]
    fn an_international_agency_is_in_the_dateline() {
        for text in [
            "SYDNEY, March 4 (Reuters) - Shares fell.",
            "SYDNEY (REUTERS) - Shares fell.",
            "SYDNEY (AP) \u{2014} Shares fell.",
            "SYDNEY (AFP) \u{2013} Shares fell.",
            "SYDNEY, Australia (The Associated Press) -- Shares fell.",
            "SYDNEY (Associated Press): Shares fell.",
            "SYDNEY (Agence France-Presse) - Shares fell.",
            "(Bloomberg) -- Shares fell.",
            "SYDNEY -(Dow Jones)- Shares fell.",
            "SYDNEY (Dow Jones Newswires) - Shares fell.",
            "SYDNEY (AAP/Reuters) - Shares fell.",
            "SYDNEY (AAP, AFP) - Shares fell.",
            "Shares Fall\nBy A. Reporter\n\nSYDNEY (Reuters) - Shares fell.",
        ] {
            assert!(is_of_international_agency(text), "{text}");
        }
        for text in [
            "",
            "SYDNEY, Jan 27 (AAP) - Shares fell.",
            "WELLINGTON (NZPA) - Shares fell.",
            "TORONTO (CP) - Shares fell.",
            "SYDNEY, Jan 27 - Shares fell.",
            "SYDNEY (APN) - Shares fell.",
            "Shares of Reuters (Reuters) fell.",
            "Reuters) - Shares fell.",
            "The app (ap) - a review",
            "one\ntwo\nthree\nfour\nSYDNEY (Reuters) - Shares fell.",
        ] {
            assert!(!is_of_international_agency(text), "{text}");
        }
        // The bracket is in the first hundred bytes.
        let long = |letters: usize| format!("{} (Reuters) -", "A".repeat(letters));
        assert!(is_of_international_agency(&long(88)) && !is_of_international_agency(&long(90)));
    }

    /// One word in capitals can be any word.
    #[test]
    fn a_place_of_one_word_needs_a_date_or_an_agency() {
        for word in ["SALE", "ORANGE", "SYDNEY"] {
            assert_eq!(place(&format!("{word} - It cost $5.")), None, "{word}");
            assert_eq!(place(&format!("{word}: It cost $5.")), None, "{word}");
            assert_eq!(place(&format!("{word}, May 5 - It cost $5.")), Some(word));
        }
    }

    #[test]
    fn another_start_is_none() {
        for text in [
            "",
            "-",
            " - ",
            "Sydney - a city by the sea",
            "SYDNEY, Australia - Shares fell.",
            "SYDNEY Shares fell - a lot.",
            "Sydney (the city) - Shares fell.",
            "A - B",
            "1. - B",
            "Tom, 45 - Shares fell.",
            "SYDNEY",
            "Los Angeles - a city by the sea",
            "Washington - a city by the river",
            "A B - Shares fell.",
            "Sydney, Ohio - Shares fell.",
            "SYDNEY, Thursdays - Shares fell.",
            "SYDNEY, Marketplace 5 - Shares fell.",
            "Sydney by night, May 5 - Shares fell.",
            "SYDNEY, 27 January 11 - Shares fell.",
            "SYDNEY, May 5, Ohio - Shares fell.",
            "one\ntwo\nthree\nfour\nLOS ANGELES - Shares fell.",
            "SYDNEY, Jan 27, Shares () - fell",
        ] {
            assert_eq!(place(text), None, "{text}");
        }
        // The dash is in the first hundred bytes.
        let long = |letters: usize| format!("B{} C - Shares", "A".repeat(letters));
        assert_eq!(place(&long(94)), Some(&long(94)[..97]));
        assert_eq!(place(&long(95)), None);
        assert_eq!(place(&format!("{}\u{e9} - Shares", "A".repeat(99))), None);
    }
}
