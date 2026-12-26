//! Which names next to each other say one place: `Perth, Australia`, `Sydney,
//! NSW, Australia` and `the Australian city of Perth`.

use turbo_analysis::Span;

use crate::country::{OnSpan, country_of_nationality, is_country};

/// What a name is the name of, the smaller first.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Kind {
    City,
    /// A first-level region of a country.
    Region,
    Country,
    /// The word for the people and the things of a country.
    Nationality,
}

impl Kind {
    /// That of the name on `span` of `text`, which its reading says is `what`.
    pub(crate) fn of(text: &str, span: Span, what: OnSpan) -> Kind {
        let name = &text[span.range()];
        match what {
            OnSpan::Country(_) if is_country(name) => Kind::Country,
            OnSpan::Country(_) => Kind::Region,
            _ if country_of_nationality(name).is_some() => Kind::Nationality,
            _ => Kind::City,
        }
    }
}

/// Whether two names of one country with `between` them say one place. A
/// place goes on with a larger one it is in, so `Queensland, Tasmania` are two.
pub(crate) fn is_one(before: Kind, between: &str, after: Kind) -> bool {
    // The last word of a heading and the first one below it.
    if between.contains('\n') && between.trim().is_empty() {
        return false;
    }
    let between = between.trim();
    if matches!(between, "(" | "[") {
        return before != after && after != Kind::Nationality;
    }
    if ["'s", "\u{2019}s"].contains(&between) {
        return before > after;
    }
    // `Perth, a city in Australia`, and not `Perth, a city Australians like`
    says_what_it_is(between) && after != Kind::Nationality
        || before < after && after != Kind::Nationality && goes_on(between)
}

/// Whether nothing but the way to write it is between a place and a larger one.
fn goes_on(between: &str) -> bool {
    if between.is_empty() {
        return true;
    }
    let rest = between.strip_prefix(',').unwrap_or(between).trim_start();
    if matches!(rest, "" | "in" | "in the" | "-" | "\u{2013}" | "\u{2014}" | "/") {
        return true;
    }
    // `NSW,` and `WA 6000,`
    let mut words = rest.strip_suffix(',').unwrap_or(rest).split(' ');
    let state = words.next().is_some_and(is_short);
    let code = words.next().is_none_or(|word| word.bytes().all(|b| b.is_ascii_digit()));
    state && code && words.next().is_none()
}

/// Whether `word` has the length and the letters of a state's short form.
fn is_short(word: &str) -> bool {
    let letters = word.chars().all(|c| c.is_ascii_alphabetic() || c == '.');
    (2..=5).contains(&word.len()) && letters && word.starts_with(|c: char| c.is_ascii_uppercase())
}

const KINDS: [&str; 10] =
    ["capital", "city", "island", "port", "province", "region", "state", "suburb", "territory", "town"];
/// The words of a sentence that goes on with another thing.
const OTHERS: [&str; 8] = ["and", "at", "from", "in", "near", "of", "or", "to"];

/// `'s largest city,`, `mining town of` and `, the capital of`
fn says_what_it_is(between: &str) -> bool {
    let rest = ["'s", "\u{2019}s", ","].iter().find_map(|start| between.strip_prefix(start)).unwrap_or(between);
    let rest = rest.trim_start();
    let rest = rest.strip_suffix(',').unwrap_or(rest);
    let rest = [" of the", " in the", " of", " in"].iter().find_map(|end| rest.strip_suffix(end)).unwrap_or(rest);
    let rest = ["is ", "was "].iter().find_map(|is| rest.strip_prefix(is)).unwrap_or(rest);
    let rest = ["the ", "a ", "an "].iter().find_map(|the| rest.strip_prefix(the)).unwrap_or(rest);
    let mut words = rest.split_whitespace().rev();
    let kind = words.next().is_some_and(|word| KINDS.contains(&word));
    // Two words can say more of it.
    let plain = |word: &str| word.bytes().all(|b| b.is_ascii_lowercase() || b == b'-') && !OTHERS.contains(&word);
    kind && words.next().is_none_or(plain) && words.next().is_none_or(plain) && words.next().is_none()
}

#[cfg(test)]
mod tests {
    use super::Kind::{City, Country, Nationality, Region};
    use super::*;

    #[test]
    fn a_place_goes_on_with_the_larger_one_it_is_in() {
        for between in [
            ", ",
            ",\n",
            " (",
            " [",
            " in ",
            ", in ",
            " in the ",
            " - ",
            " \u{2013} ",
            "/",
            " ",
            ", NSW, ",
            " NSW, ",
            ", W.A., ",
            ", Ont., ",
            ", WA 6000, ",
            ", NSW ",
        ] {
            assert!(is_one(City, between, Country), "{between:?}");
            assert!(is_one(City, between, Region) && is_one(Region, between, Country), "{between:?}");
            assert!(!is_one(City, between, Nationality), "{between:?}");
            assert!(!is_one(City, between, City) && !is_one(Region, between, Region), "{between:?}");
        }
        assert!(is_one(Country, " (", City) && !is_one(Country, ", ", City));
        assert!(is_one(Country, "'s ", City) && is_one(Region, "\u{2019}s ", City) && !is_one(City, "'s ", Country));
        for between in [
            "\n\n",
            ". ",
            " and ",
            ", and ",
            ", Sydney, ",
            ", nsw, ",
            ", NSW and ",
            ", NSW 2000 AD, ",
            " banks in ",
            "; ",
        ] {
            assert!(!is_one(City, between, Country), "{between:?}");
        }
    }

    #[test]
    fn a_word_between_two_names_says_what_one_of_them_is() {
        for between in [
            " city of ",
            " state of ",
            " capital, ",
            " capital ",
            " port city of ",
            " suburb of ",
            " old mining town of ",
            "'s largest city, ",
            "\u{2019}s capital, ",
        ] {
            assert!(is_one(Nationality, between, City), "{between:?}");
            assert!(is_one(Country, between, City), "{between:?}");
        }
        for between in [", the capital of ", " is a city in ", ", a town in the ", ", a large port in "] {
            assert!(is_one(City, between, Region), "{between:?}");
            assert!(!is_one(City, between, Nationality), "{between:?}");
        }
        for between in [
            " ",
            " cities of ",
            " and the city of ",
            " in the city of ",
            " firm in the city of ",
            " miners near the town of ",
            " bank of ",
            " state bank in ",
            " City of ",
            " very old mining town of ",
            " miners from the town of ",
        ] {
            assert!(!is_one(Nationality, between, City), "{between:?}");
        }
    }
}
