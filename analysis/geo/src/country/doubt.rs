//! Signs of a country that are no names of the table: institutions, short
//! forms, and a state behind a comma. A text can mean another thing with each
//! of them, so they have no vote. They say only that a text may be about
//! money of another country.

use turbo_analysis_layers::RegionCode;

use crate::dateline::country_of_state;

/// Each as a text writes it, in the order of its bytes. `States` is `the
/// States`. The table of cities has `Washington` under a longer name, and the
/// rest of `New York` is that of a newspaper or an exchange.
const SIGNS: [(&str, [u8; 2]); 39] = [
    ("B.C.", *b"CA"),
    ("Brooklyn", *b"US"),
    ("Calif.", *b"US"),
    ("Capitol Hill", *b"US"),
    ("Congress", *b"US"),
    ("Dow Jones", *b"US"),
    ("Fed", *b"US"),
    ("Federal Reserve", *b"US"),
    ("H.K.", *b"HK"),
    ("HK", *b"HK"),
    ("Hollywood", *b"US"),
    ("Justice Department", *b"US"),
    ("Kiwi", *b"NZ"),
    ("Kiwis", *b"NZ"),
    ("L.A.", *b"US"),
    ("Midwest", *b"US"),
    ("N.Z.", *b"NZ"),
    ("NASDAQ", *b"US"),
    ("NYC", *b"US"),
    ("NYSE", *b"US"),
    ("NZ", *b"NZ"),
    ("Nasdaq", *b"US"),
    ("New England", *b"US"),
    ("New York", *b"US"),
    ("New Yorker", *b"US"),
    ("New Yorkers", *b"US"),
    ("Nymex", *b"US"),
    ("Pentagon", *b"US"),
    ("Silicon Valley", *b"US"),
    ("States", *b"US"),
    ("Stateside", *b"US"),
    ("Texan", *b"US"),
    ("Texans", *b"US"),
    ("Uncle Sam", *b"US"),
    ("WALL STREET", *b"US"),
    ("WASHINGTON", *b"US"),
    ("Wall Street", *b"US"),
    ("Washington", *b"US"),
    ("White House", *b"US"),
];

/// A sign of `country`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct Sign<'a> {
    pub(crate) country: RegionCode,
    pub(crate) state: Option<State<'a>>,
}

/// The short form of a state behind a name.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct State<'a> {
    pub(crate) form: &'a str,
    /// The text of the line that ends with the name.
    pub(crate) before: &'a str,
}

/// The signs in `text`.
pub(crate) fn signs(text: &str) -> impl Iterator<Item = Sign<'_>> {
    let bytes = text.as_bytes();
    let starts = (0..bytes.len()).filter(|&at| {
        bytes[at].is_ascii_uppercase() && !text[..at].ends_with(|c: char| c.is_alphanumeric() || c == '_')
    });
    let sign = |at| sign_at(text, at).map(|country| Sign { country, state: None });
    starts.filter_map(move |at| sign(at).or_else(|| state_at(text, at)))
}

fn sign_at(text: &str, at: usize) -> Option<RegionCode> {
    let rest = &text[at..];
    let first = SIGNS.partition_point(|(sign, _)| sign.as_bytes()[0] < rest.as_bytes()[0]);
    let same = SIGNS[first..].iter().take_while(|(sign, _)| sign.as_bytes()[0] == rest.as_bytes()[0]);
    let ends = |sign: &str| {
        // `NZ$5` is an amount.
        rest.strip_prefix(sign).is_some_and(|next| !next.starts_with(|c: char| c.is_alphanumeric() || c == '$'))
    };
    let &(sign, code) = same.into_iter().find(|(sign, _)| ends(sign))?;
    // `300 B.C.` is a year.
    let year = sign == "B.C." && text[..at].trim_end().ends_with(|c: char| c.is_ascii_digit());
    RegionCode::new(code).filter(|_| !year)
}

/// The short states that stand behind the name of a person too: a doctor, a
/// member of parliament, and a word (`Anna Doyle, MP, said`). They are
/// states before a ZIP code (`Bethesda, MD 20814`) and behind a name with `in`.
/// Behind a city of the table they say nothing new.
const TITLES: [&str; 3] = ["MD", "MP", "OK"];

/// The short state at `at` behind a comma (`Moline, Ill.`) or in brackets
/// (`Moline (IL)`), with a dot that ends its sentence or none (`Moline, IL.`).
fn state_at(text: &str, at: usize) -> Option<Sign<'_>> {
    let comma = text[..at].ends_with(", ");
    let before = text[..at].strip_suffix(if comma { ", " } else { " (" })?;
    let word = text[at..].split(|c: char| !(c.is_ascii_alphabetic() || c == '.')).next()?;
    let behind = &text[at + word.len()..];
    if !comma && !behind.starts_with(')') {
        return None;
    }
    let state = |state: &str| {
        // `Ann Lee, PA to the minister`
        let to = |rest: &str| rest.starts_with(|c: char| c.is_ascii_lowercase());
        let assistant = state == "PA" && behind.strip_prefix(" to ").is_some_and(to);
        if assistant { None } else { country_of_state(state) }
    };
    let forms = [Some(word), word.strip_suffix('.')].into_iter().flatten();
    let (country, form) = forms.filter_map(|form| Some((state(form)?, form))).next()?;
    // No name of a city is longer.
    let before = &before[before.ceil_char_boundary(before.len().saturating_sub(64))..];
    let before = before.rsplit('\n').next().unwrap_or_default();
    let is_title = TITLES.contains(&form) && !is_zip_code(behind) && !is_in(before);
    (!is_title).then_some(Sign { country, state: Some(State { form, before }) })
}

/// Whether the name that ends `text` has `in` or `near` before it.
fn is_in(text: &str) -> bool {
    let mut words = text.rsplit(' ').skip_while(|word| word.starts_with(char::is_uppercase));
    words.next().is_some_and(|word| ["in", "near"].contains(&word))
}

/// Whether ` 20814` starts `text`.
fn is_zip_code(text: &str) -> bool {
    let digits = |text: &str| text.bytes().take_while(u8::is_ascii_digit).count();
    text.strip_prefix(' ').is_some_and(|text| digits(text) == 5 && !text[5..].starts_with(char::is_alphanumeric))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(text: &str) -> Vec<String> {
        signs(text).map(|sign| sign.country.to_string()).collect()
    }

    #[test]
    fn the_signs_are_in_order_and_each_is_of_its_country() {
        assert!(SIGNS.windows(2).all(|two| two[0].0 < two[1].0));
        let expected = [
            ("CA", &["B.C."][..]),
            ("HK", &["H.K.", "HK"]),
            ("NZ", &["Kiwi", "Kiwis", "N.Z.", "NZ"]),
            ("US", &["Brooklyn", "Calif.", "Capitol Hill", "Congress", "Dow Jones", "Fed", "Federal Reserve"]),
            ("US", &["Hollywood", "Justice Department", "L.A.", "Midwest", "NASDAQ", "NYC", "NYSE", "Nasdaq"]),
            ("US", &["New England", "New York", "New Yorker", "New Yorkers", "Nymex", "Pentagon"]),
            ("US", &["Silicon Valley", "States", "Stateside", "Texan", "Texans", "Uncle Sam", "WALL STREET"]),
            ("US", &["WASHINGTON", "Wall Street", "Washington", "White House"]),
        ];
        assert_eq!(expected.iter().map(|(_, signs)| signs.len()).sum::<usize>(), SIGNS.len());
        for (country, signs) in expected {
            for sign in signs {
                for text in [sign.to_string(), format!("The {sign}, too"), format!("({sign}'s")] {
                    assert_eq!(found(&text), [country], "{text}");
                }
                for text in [format!("X{sign}"), format!("{sign}x"), format!("\u{E9}{sign}"), format!("_{sign}")] {
                    assert!(!found(&text).iter().any(|of| of == country), "{text}");
                }
            }
        }
    }

    #[test]
    fn a_state_stands_behind_a_comma() {
        for (text, country) in [
            ("Moline, Ill.", "US"),
            ("Moline, IL", "US"),
            ("Rush, Sask.,", "CA"),
            ("Rush, Ont.", "CA"),
            ("Moline, IL.", "US"),
            ("Rush, MD 20814", "US"),
            ("Rush, OK 73034-12.", "US"),
            ("Rush, PA to Moline", "US"),
            ("Rush, PA told", "US"),
            ("Rush (IL) asks", "US"),
            ("It is in Rush, MD.", "US"),
            ("It is near Port Rush, OK", "US"),
        ] {
            assert_eq!(found(text), [country], "{text}");
        }
        for text in [
            "Ill. Moline",
            "Moline Ill.",
            "Moline, ill.",
            "Moline,",
            "Moline, ",
            "a, \u{C9}ire",
            "Moline,Ill.",
            "Moline,  Ill.",
            "Moline,\nIll.",
            // A member of parliament, a doctor, and a word.
            "Anna Doyle, MP, said",
            "Anna Doyle, MD, said",
            "Anna Doyle, MD 5 and 6",
            "It rains, OK?",
        ] {
            assert_eq!(found(text), [""; 0], "{text}");
        }
    }

    #[test]
    fn a_long_line_is_read_quickly() {
        let start = std::time::Instant::now();
        assert_eq!(found(&"A.".repeat(500_000)), [""; 0]);
        assert_eq!(found(&"Moline, IL and ".repeat(50_000)).len(), 50_000);
        assert!(start.elapsed().as_secs() < 20, "{:?}", start.elapsed());
    }

    #[test]
    fn an_amount_and_a_year_are_no_sign() {
        assert_eq!(found("NZ$5, HK$5 and 300 B.C."), [""; 0]);
        assert_eq!(found("Rush in B.C. is wet."), ["CA"]);
    }
}
