//! The dateline a news text starts with: `SYDNEY, Jan 27 (Agency) -`.

use turbo_analysis::Span;
use turbo_analysis_layers::RegionCode;

use crate::country::is_country;
use crate::us_states::US_STATES;

/// How many lines from the first are looked at, since a headline and a
/// byline come before it.
const LINES: usize = 4;
/// How many lines are looked at for a credit of an agency and for a dateline
/// with a country, which leave a sign open and decide none. Some lines of
/// a summary can come before these.
pub(crate) const CREDIT_LINES: usize = 12;
/// The most bytes of a dateline.
pub(crate) const LONGEST: usize = 100;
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
    first_lines(text, LINES).find_map(|(start, line)| read(line, start))
}

/// Whether `text` starts with a dateline that says the country, too (`PERTH,
/// Australia (CNN) --`). A paper adds it for readers abroad. The place is in
/// capitals, or a date or a bracket stands behind the two.
pub(crate) fn is_for_readers_abroad(text: &str) -> bool {
    first_lines(text, CREDIT_LINES).any(|(_, line)| {
        let head = end_of_head(line).and_then(|end| Head::of(&line[..end]));
        head.is_some_and(|head| head.abroad && (head.sign || is_in_capitals(head.place)))
    })
}

/// The first `most` lines of `text` that are not blank, without the space
/// before each and cut to the length of a dateline, with the place each starts
/// at.
fn first_lines(text: &str, most: usize) -> impl Iterator<Item = (usize, &str)> {
    let mut at = 0;
    let lines = text.split_inclusive('\n').map(move |line| {
        let start = at + (line.len() - line.trim_start().len());
        at += line.len();
        (start, line.trim_start())
    });
    let lines = lines.filter(|(_, line)| !line.is_empty()).take(most);
    lines.map(|(start, line)| (start, &line[..line.floor_char_boundary(LONGEST)]))
}

/// Where the dash or the colon behind a dateline starts.
fn end_of_head(line: &str) -> Option<usize> {
    let ends = [" - ", " -- ", "--", " \u{2013} ", " \u{2014} ", "\u{2014}", ": "];
    ends.iter().filter_map(|end| line.find(end)).min()
}

fn is_in_capitals(place: &str) -> bool {
    place.chars().filter(|c| c.is_alphabetic()).count() > 2 && !place.contains(char::is_lowercase)
}

/// The parts of a dateline before its dash.
pub(crate) struct Head<'a> {
    /// It starts the text of the head.
    place: &'a str,
    /// That of the state or the province behind the place.
    country: Option<RegionCode>,
    /// Whether the name of a country is behind it.
    abroad: bool,
    /// Whether a date or an agency is.
    sign: bool,
}

impl<'a> Head<'a> {
    pub(crate) fn of(head: &'a str) -> Option<Head<'a>> {
        let mut head = head.trim_end();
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
        let (mut country, mut abroad) = (None, false);
        for (i, part) in parts.enumerate() {
            if is_date(part) || is_year(part) {
                sign = true;
            } else if i == 0
                && let Some(of) = country_of_state(part)
            {
                country = Some(of);
            } else if !abroad && is_country(part) {
                abroad = true;
            } else {
                return None;
            }
        }
        let of_name = |c: char| c.is_alphabetic() || matches!(c, ' ' | '.' | '\'' | '\u{2019}' | '-');
        let words = place.split(' ').all(|word| word.starts_with(char::is_uppercase));
        let is_place = !place.is_empty() && place.chars().all(of_name) && words;
        is_place.then_some(Head { place, country, abroad, sign })
    }

    /// Whether the place is in capitals or has a date behind it, so that it is
    /// not the first words of a sentence or a heading.
    pub(crate) fn is_shown(&self) -> bool {
        self.sign || is_in_capitals(self.place)
    }
}

fn read(line: &str, start: usize) -> Option<Dateline> {
    let Head { place, country, abroad, sign } = Head::of(&line[..end_of_head(line)?])?;
    // It stands alone, as the city or the state, and the table of cities has
    // it under a longer name.
    let country = country.or_else(|| RegionCode::new(*b"US").filter(|_| place.eq_ignore_ascii_case("washington")));
    let shown = sign || is_in_capitals(place) && (place.contains(' ') || country.is_some());
    (!abroad && shown).then(|| Dateline { place: Span::new(start as u32, (start + place.len()) as u32), country })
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
    fn a_country_behind_the_place_is_for_readers_abroad() {
        for text in [
            "PERTH, Australia - Shares fell.",
            "PERTH, Australia (CNN) -- Shares fell.",
            "Perth, Australia (CNN) -- Shares fell.",
            "WELLINGTON, New Zealand, Jan 27 - Shares fell.",
            "1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\nPERTH, Australia \u{2014} Shares fell.",
        ] {
            assert!(is_for_readers_abroad(text), "{text}");
            assert_eq!(place(text), None, "{text}");
        }
        for text in [
            "PERTH, March 4 - Shares fell.",
            "PERTH, Western Australia - Shares fell.",
            "Perth, Australia - a city by the sea",
            "PERTH, Australia",
            "PERTH, Australian - Shares fell.",
            "PERTH, Australia, Fiji - Shares fell.",
            "The town of PERTH, Australia - Shares fell.",
            "1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12\nPERTH, Australia \u{2014} Shares fell.",
        ] {
            assert!(!is_for_readers_abroad(text), "{text}");
        }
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
