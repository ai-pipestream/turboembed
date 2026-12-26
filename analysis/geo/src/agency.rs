//! The credit of an international news agency in a text: `PERTH, March 4
//! (Reuters) -`, a byline, and a copyright line.

use crate::dateline::{CREDIT_LINES, Head, LONGEST};

/// The news agencies that write for papers of all countries, so that `$` is the
/// US dollar in their stories from everywhere and another dollar has its
/// letters (`A$14.20`). An agency of one country, such as AAP in Australia,
/// writes `$` for the dollar of its own and is not here.
const INTERNATIONAL: [&str; 9] = [
    "AFP",
    "AP",
    "Agence France-Presse",
    "Associated Press",
    "Bloomberg",
    "Dow Jones",
    "Reuters",
    "The Associated Press",
    "Thomson Reuters",
];

/// The last words of a byline or of a line with nothing but an agency, behind
/// its name (`AP Business Writer`).
const ROLES: [&str; 6] = ["Correspondent", "News", "Newswires", "Reporter", "Staff", "Writer"];

const DASHES: [&str; 4] = [" - ", " -- ", " \u{2013} ", " \u{2014} "];

/// Whether one of the first or last lines of `text` is a credit of one of the
/// [`INTERNATIONAL`] agencies: its name in brackets before a dash or alone
/// behind a dateline, a byline, a line with nothing else, or a line of
/// copyright. The dateline can be one that gives no country (`PERTH, Australia
/// (AP) -`), or have no place (`(Bloomberg) --`). A name in a sentence is no
/// credit.
pub(crate) fn is_of_international_agency(text: &str) -> bool {
    let lines = || text.split('\n').map(str::trim).filter(|line| !line.is_empty());
    let at_the_start = |line: &str| has_bracket(line) || is_between_dashes(line) || is_line_of_credit(line);
    lines().take(CREDIT_LINES).any(at_the_start) || lines().rev().take(CREDIT_LINES).any(is_line_of_credit)
}

/// `line` up to the most bytes of a dateline.
fn cut(line: &str) -> &str {
    &line[..line.floor_char_boundary(LONGEST)]
}

/// Whether an agency is in brackets behind the dateline of `line`.
fn has_bracket(line: &str) -> bool {
    cut(line).match_indices([')', ']']).any(|(end, close)| {
        let open = if close == ")" { '(' } else { '[' };
        let Some((before, name)) = line[..end].rsplit_once(open) else { return false };
        let behind = line[end + 1..].trim_start();
        let is_head = || before.is_empty() || Head::of(before).is_some_and(|head| head.is_shown());
        (behind.starts_with(['-', '\u{2013}', '\u{2014}', ':']) || behind.is_empty() && is_head())
            && !spell(before, name)
            && name.split([',', '/']).any(|name| is_international(name.trim()))
    })
}

/// Whether the words that end `before` are what the letters `name` stand for
/// here (`Australian Federal Police (AFP)`, `Accounts payable (AP)`). The last
/// two of the letters are enough (`Federal police (AFP)`). In `ATHENS, Pa. (AP)`
/// a comma is between the words.
fn spell(before: &str, name: &str) -> bool {
    let words = before.trim_end().rsplit([',', '.', ';', ':']).next().unwrap_or_default();
    let mut words = words.split_whitespace().rev();
    let mut last_two = name.bytes().rev().take(2);
    name.len() < 4
        && last_two.all(|letter| words.next().is_some_and(|word| word.as_bytes()[0].eq_ignore_ascii_case(&letter)))
}

/// `PERTH, March 4 - Reuters - Shares fell.`
fn is_between_dashes(line: &str) -> bool {
    let line = cut(line);
    let dash = |from: usize| {
        let found = DASHES.iter().filter_map(|dash| Some((from + line[from..].find(dash)?, dash.len())));
        found.min().map(|(at, len)| (at, at + len))
    };
    let Some((head, start)) = dash(0) else { return false };
    let Some((end, _)) = dash(start) else { return false };
    Head::of(&line[..head]).is_some_and(|head| head.is_shown()) && is_name(&line[start..end])
}

/// Whether `line` is nothing but a credit.
fn is_line_of_credit(line: &str) -> bool {
    let line = line.trim_start_matches(['-', '\u{2013}', '\u{2014}', ' ']);
    if line.len() > LONGEST {
        return is_copyright(cut(line));
    }
    let brackets = |open, close| line.strip_prefix(open).and_then(|line: &str| line.strip_suffix(close));
    let alone = brackets('(', ')').or_else(|| brackets('[', ']')).unwrap_or(line);
    is_name(alone) || is_byline(line) || is_copyright(line)
}

/// Whether `text` is the name of an agency, with a role behind it or none.
fn is_name(text: &str) -> bool {
    let text = text.trim();
    let role = |text: &str| ROLES.iter().any(|role| text.ends_with(role));
    INTERNATIONAL.iter().any(|name| name.eq_ignore_ascii_case(text) && text.starts_with(char::is_uppercase))
        || is_international(text) && role(text) && in_title_case(text)
}

/// `By Jane Doe, AP Business Writer`
fn is_byline(line: &str) -> bool {
    let by = line.get(..3).filter(|by| by.eq_ignore_ascii_case("by "));
    let Some(names) = by.map(|by| &line[by.len()..]) else { return false };
    let names = names.rsplit([',', '|', '/']).next().unwrap_or_default();
    let agency = [" of ", " for "].iter().find_map(|of| names.rsplit_once(of)).map_or(names, |(_, agency)| agency);
    is_international(agency.trim()) && in_title_case(agency) && !agency.ends_with('.')
}

fn in_title_case(text: &str) -> bool {
    text.split_whitespace().all(|word| word.starts_with(char::is_uppercase))
}

/// `Copyright 2011 The Associated Press. All rights reserved.`
fn is_copyright(line: &str) -> bool {
    let starts = |sign: &str| line.get(..sign.len()).is_some_and(|start| start.eq_ignore_ascii_case(sign));
    let mut words = line.split(|c: char| !c.is_alphanumeric());
    let year = words.any(|word| word.len() == 4 && word.bytes().all(|b| b.is_ascii_digit()));
    let names = || {
        let starts = line.char_indices().map(|(at, _)| at);
        let mut starts = starts.filter(|&at| !line[..at].ends_with(char::is_alphanumeric));
        starts.any(|at| is_international(&line[at..]))
    };
    ["copyright", "\u{a9}", "(c)"].into_iter().any(starts) && year && names()
}

/// Whether `text` starts with the name of an agency (`Dow Jones Newswires`).
/// `Reuters: ORX.AX` is the code of a share.
fn is_international(text: &str) -> bool {
    INTERNATIONAL.iter().any(|agency| {
        let same = text.get(..agency.len()).is_some_and(|start| start.eq_ignore_ascii_case(agency));
        let ends = |next: &str| !next.starts_with(|c: char| c.is_alphanumeric() || c == ':');
        same && text.starts_with(char::is_uppercase) && ends(&text[agency.len()..])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
            "SYDNEY (Thomson Reuters Foundation) - Shares fell.",
            "SYDNEY (AAP/Reuters) - Shares fell.",
            "SYDNEY (AAP, AFP) - Shares fell.",
            // The agency is in the last bracket.
            "SYDNEY (NSW), March 4 (Reuters) - Shares fell.",
            "ATHENS, Pa. (AP) - Shares fell.",
            // Two words with the last letters of a long name.
            "RED SANDS (Reuters) - Shares fell.",
            "SYDNEY [Reuters] - Shares fell.",
            "SYDNEY, March 4 - Reuters - Shares fell.",
            "SYDNEY, March 4 (Reuters)\nShares fell.",
            "SYDNEY (Reuters)\nShares fell.",
            "Shares Fall\nBy A. Reporter\n\nSYDNEY (Reuters) - Shares fell.",
            "1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n\n11\nSYDNEY (Reuters) - Shares fell.",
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
            "Reuters] - Shares fell.",
            "SYDNEY (Reuters] - Shares fell.",
            "The app (ap) - a review",
            "Shares of the firm fell (Reuters)\nThey rose again.",
            "SYDNEY, March 4 - Reuters rose - Shares fell.",
            "The firm said - Reuters - Shares fell.",
            "1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12\nSYDNEY (Reuters) - Shares fell.",
            // The letters are those of another name, or of a share.
            "Australian Federal Police (AFP) - Two were held.",
            "Federal police (AFP): Two were held.",
            "Accounts payable (AP) - The bills.",
            "(ASX: ORX, Reuters: ORX.AX) - Shares fell.",
        ] {
            assert!(!is_of_international_agency(text), "{text}");
        }
        // The bracket is in the first hundred bytes.
        let long = |letters: usize| format!("{} (Reuters) -", "A".repeat(letters));
        assert!(is_of_international_agency(&long(90)) && !is_of_international_agency(&long(91)));
    }

    #[test]
    fn a_line_with_nothing_else_is_a_credit() {
        let story = "The first line.\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12\n13\nThe last line.";
        for line in [
            "Reuters",
            "(Reuters)",
            "[AP]",
            "- AFP",
            "Dow Jones Newswires",
            "AP Business Writer",
            "By Reuters",
            "By Jane Doe, Associated Press",
            "BY JANE DOE, AP BUSINESS WRITER",
            "By Jane Doe | Bloomberg News",
            "By Jane Doe of The Associated Press",
            "Copyright 2011 The Associated Press.",
            "Copyright (c) 2011 Thomson Reuters. All rights reserved. No part of this story may be printed again without a word from us.",
            "\u{a9} 2011 AFP",
            "(C) 2011 by Bloomberg",
        ] {
            for text in [format!("{line}\n{story}"), format!("{story}\n\n{line}\n")] {
                assert!(is_of_international_agency(&text), "{text}");
            }
            let middle = story.replace("\n7\n", &format!("\n{line}\n"));
            let middle = format!("a\nb\nc\nd\ne\nf\ng\nh\n{middle}\ni\nj\nk\nl\nm\nn");
            assert!(!is_of_international_agency(&middle), "{middle}");
        }
        // Some lines can follow it.
        let last = format!("a\nb\nc\nd\n{story}\n(Reuters)\n1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11");
        assert!(is_of_international_agency(&last) && !is_of_international_agency(&format!("{last}\n12")));
        for line in [
            "Reuters rose.",
            "reuters",
            "Reuters Building",
            "By Jane Doe, AAP",
            "By Monday, Reuters had its office in the city",
            "By Monday, Reuters.",
            "Bylaws of Reuters",
            "Copyright The Associated Press",
            "Copyright 2011 The Orex Press",
            "Shares of 2011 at Reuters",
            "Reuters: ORX.AX",
        ] {
            for text in [format!("{line}\n{story}"), format!("{story}\n{line}")] {
                assert!(!is_of_international_agency(&text), "{text}");
            }
        }
    }
}
