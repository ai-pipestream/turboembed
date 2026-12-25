//! The dateline a news text starts with: `SYDNEY, Jan 27 (Agency) -`.

use turbo_analysis::Span;

use crate::us_states::US_STATES;

/// How many lines from the first are looked at, since a headline and a
/// byline come before it.
const LINES: usize = 4;
/// The most bytes of a dateline.
const LONGEST: usize = 100;
/// The months, as a dateline shortens them too.
const MONTHS: [&str; 12] = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];

/// The place of a dateline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Dateline {
    pub(crate) place: Span,
    /// Whether an American state follows it (`MOLINE, Ill. -`).
    pub(crate) state: bool,
}

/// The dateline of `text`. It has the place in capitals, or a date or an
/// agency behind the place, and then a dash. One with another name behind
/// the place is none here: a paper adds the country where its readers are
/// abroad (`SYDNEY, Australia -`), so the place says little of its money.
pub(crate) fn dateline(text: &str) -> Option<Dateline> {
    let mut at = 0;
    let mut lines = 0;
    for line in text.split_inclusive('\n') {
        let start = at + (line.len() - line.trim_start().len());
        at += line.len();
        if line.trim().is_empty() {
            continue;
        }
        if let Some(found) = read(line.trim_start(), start) {
            return Some(found);
        }
        lines += 1;
        if lines == LINES {
            break;
        }
    }
    None
}

fn read(line: &str, start: usize) -> Option<Dateline> {
    let mut most = line.len().min(LONGEST);
    while !line.is_char_boundary(most) {
        most -= 1;
    }
    let line = &line[..most];
    let dash = [" - ", " -- ", "--", " \u{2013} ", " \u{2014} ", "\u{2014}"];
    let end = dash.iter().filter_map(|dash| line.find(dash)).min()?;
    let mut head = line[..end].trim_end();
    let mut sign = false;
    if let Some((rest, agency)) = head.strip_suffix(')').and_then(|h| h.rsplit_once('(')) {
        if agency.is_empty() || !agency.starts_with(char::is_uppercase) {
            return None;
        }
        (head, sign) = (rest.trim_end(), true);
    }
    let mut parts = head.split(',').map(str::trim);
    let mut place = parts.next()?;
    // `SYDNEY Jan 27 -`
    if let Some((name, date)) = place.split_once(' ').filter(|(_, rest)| is_date(rest)) {
        (place, sign) = (name, sign || !date.is_empty());
    }
    // It stands alone, and the table of cities has it under a longer name.
    let mut state = place.eq_ignore_ascii_case("washington");
    for (i, part) in parts.enumerate() {
        if is_date(part) || part.len() == 4 && part.bytes().all(|b| b.is_ascii_digit()) {
            sign = true;
        } else if i == 0 && is_state(part) {
            state = true;
        } else {
            return None;
        }
    }
    let of_name = |c: char| c.is_alphabetic() || matches!(c, ' ' | '.' | '\'' | '\u{2019}' | '-');
    let words = place.split(' ').all(|word| word.starts_with(char::is_uppercase));
    let capitals = place.chars().filter(|c| c.is_alphabetic()).count() > 2 && !place.contains(char::is_lowercase);
    let is_place = !place.is_empty() && place.chars().all(of_name) && words;
    (is_place && (sign || capitals))
        .then(|| Dateline { place: Span::new(start as u32, (start + place.len()) as u32), state })
}

/// `Jan 27`, `January 27`, `Jan. 27`, `27 January`
fn is_date(part: &str) -> bool {
    let words: Vec<&str> = part.split(' ').collect();
    let [a, b] = words[..] else { return false };
    let month = |word: &str| {
        let word = word.trim_end_matches('.').to_ascii_lowercase();
        word.len() > 2 && word.len() < 10 && MONTHS.iter().any(|m| word.starts_with(m))
    };
    let day = |word: &str| (1..=2).contains(&word.len()) && word.bytes().all(|b| b.is_ascii_digit());
    month(a) && day(b) || day(a) && month(b)
}

fn is_state(part: &str) -> bool {
    US_STATES.iter().any(|(name, code)| *name == part || *code == part) || crate::country::is_short_state(part)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn place(text: &str) -> Option<(&str, bool)> {
        dateline(text).map(|d| (&text[d.place.range()], d.state))
    }

    #[test]
    fn a_dateline_starts_the_text() {
        for (text, want) in [
            ("SYDNEY - Shares fell.", "SYDNEY"),
            ("SYDNEY, Jan 27 (Agency) - Shares fell.", "SYDNEY"),
            ("Sydney, January 27, 2011 \u{2014} Shares fell.", "Sydney"),
            ("Sydney (Agency) -- Shares fell.", "Sydney"),
            ("SYDNEY Jan. 27 - Shares fell.", "SYDNEY"),
            ("LOS ANGELES, 27 Jan \u{2013} Shares fell.", "LOS ANGELES"),
            ("Shares Fall\nBy A. Reporter\n\n  SYDNEY\u{2014}Shares fell.", "SYDNEY"),
            ("ST. JOHN'S - Shares fell.", "ST. JOHN'S"),
        ] {
            assert_eq!(place(text), Some((want, false)), "{text}");
        }
        assert_eq!(place("WASHINGTON - The Senate voted."), Some(("WASHINGTON", true)));
        for text in ["MOLINE, Ill. - Shares fell.", "MOLINE, Ohio (Agency) - Shares fell.", "MOLINE, NY - Shares fell."]
        {
            assert_eq!(place(text), Some(("MOLINE", true)), "{text}");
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
            "one\ntwo\nthree\nfour\nSYDNEY - Shares fell.",
            "SYDNEY, Jan 27, Shares () - fell",
        ] {
            assert_eq!(place(text), None, "{text}");
        }
        let long = format!("{}\u{e9} - Shares", "A".repeat(99));
        assert_eq!(place(&long), None);
    }
}
