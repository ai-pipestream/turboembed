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

/// The countries of the signs in `text`, one for each sign.
pub(crate) fn signs(text: &str) -> impl Iterator<Item = RegionCode> + '_ {
    let bytes = text.as_bytes();
    let starts = (0..bytes.len()).filter(|&at| {
        bytes[at].is_ascii_uppercase() && !text[..at].ends_with(|c: char| c.is_alphanumeric() || c == '_')
    });
    starts.filter_map(|at| sign_at(text, at).or_else(|| state_at(text, at)))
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

/// The short states that stand behind the name of a person too: a member of
/// parliament, a doctor, and a word (`Anna Doyle, MP, said`).
const NO_STATES: [&str; 3] = ["MD", "MP", "OK"];

/// The country of a short state at `at` behind a comma (`Moline, Ill.`).
fn state_at(text: &str, at: usize) -> Option<RegionCode> {
    text[..at].strip_suffix(", ")?;
    let word = text[at..].split(|c: char| !(c.is_ascii_alphabetic() || c == '.')).next()?;
    if NO_STATES.contains(&word) { None } else { country_of_state(word) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(text: &str) -> Vec<String> {
        signs(text).map(|country| country.to_string()).collect()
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
        for (text, country) in
            [("Moline, Ill.", "US"), ("Moline, IL", "US"), ("Rush, Sask.,", "CA"), ("Rush, Ont.", "CA")]
        {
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
            "It rains, OK?",
        ] {
            assert_eq!(found(text), [""; 0], "{text}");
        }
    }

    #[test]
    fn an_amount_and_a_year_are_no_sign() {
        assert_eq!(found("NZ$5, HK$5 and 300 B.C."), [""; 0]);
        assert_eq!(found("Rush in B.C. is wet."), ["CA"]);
    }
}
