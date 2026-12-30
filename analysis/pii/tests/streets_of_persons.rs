//! Streets named after a person in one word with its ending, which start at the
//! first name (`Birger Jarlsgatan`), and other words before such a street. The
//! streets are named after well-known persons; the house numbers are made up.

mod support;

use support::*;
use turbo_pii::{Extractor, PiiKind};

/// Every person of `PERSONS` in `scan/street_north/words.rs`, with each first
/// name.
const STREETS: [&str; 28] = [
    "Birger Jarlsgatan",
    "Karl Johansgate",
    "Carl Johansgatan",
    "Karl Gustavsgatan",
    "Carl Gustavsgatan",
    "Karl Gustafsgatan",
    "Carl Gustafsgatan",
    "Erik Dahlbergsgatan",
    "Carl Gustaf Ekmansgatan",
    "Magnus Ladul\u{e5}sgatan",
    "Gustav Adolfsgatan",
    "Gustaf Adolfsgatan",
    "John Ericssonsgatan",
    "Nils Ericssonsgatan",
    "John Ericsonsgatan",
    "Nils Ericsonsgatan",
    "Carl Grimbergsgatan",
    "Hans Michelsensgatan",
    "Olav Kyrresgate",
    "Olav Tryggvasonsgate",
    "Henrik Ibsensgate",
    "Christian Krohgsgate",
    "Kristian Augustsgate",
    "Christian Augustsgate",
    "Peter Bangsvej",
    "Niels Juelsgade",
    "Peder Skramsgade",
    "Herluf Trollesgade",
];

#[test]
fn a_street_of_a_person_starts_at_the_first_name() {
    let d = only(Extractor::UsAddress, &[PiiKind::StreetAddress]);
    for street in STREETS {
        for before in ["", "Kontoret p\u{e5} ", "Anna "] {
            let text = format!("{before}{street} 5, 5015 Bergen");
            assert_eq!(covered(&d, &text), [format!("{street} 5")], "{text}");
        }
        // Another first name is a person's, or a city's name.
        let (_, owner) = street.rsplit_once(' ').unwrap();
        let text = format!("Stockholm {owner} 5, 5015 Bergen");
        assert_eq!(covered(&d, &text), [format!("{owner} 5")], "{text}");
    }
}
