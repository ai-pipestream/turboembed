//! The names of more words than one that are made of ordinary English words
//! (`little rock`, `port said`). In lower case they are as often those
//! words (`the little rock near the shore`), so a line without capitals
//! has to show that they are places, as it has to for `reading`.

use super::no_capitals::Name;

/// The match keys of the bundled table with more words than one, each word
/// of which is in the American or British list of SCOWL (as in
/// `names/common_words.rs`, under the permissive notice in
/// docs/licences.md). The keys are this repository's own, the lists are
/// not copied. Sorted by bytes.
const ORDINARY: [&str; 169] = [
    "arctic bay",
    "as salt",
    "baker lake",
    "bar harbor",
    "baton rouge",
    "battle creek",
    "bay city",
    "beaver falls",
    "big beaver house",
    "big delta",
    "big spring",
    "black river",
    "boa vista",
    "boulder city",
    "bowling green",
    "broken hill",
    "bur said",
    "burns lake",
    "can tho",
    "cap chat",
    "cape coast",
    "cape coral",
    "cape town",
    "capitol hill",
    "cat lake",
    "cedar city",
    "cedar rapids",
    "central coast",
    "charters towers",
    "cold bay",
    "coos bay",
    "coral gables",
    "coral harbour",
    "coral springs",
    "corner brook",
    "council bluffs",
    "crescent city",
    "deer lake",
    "devils lake",
    "dodge city",
    "eagle pass",
    "elephant island",
    "f s",
    "false pass",
    "formerly proven",
    "fort dodge",
    "fort good hope",
    "fort pierce",
    "fort portal",
    "fort resolution",
    "fort smith",
    "fort worth",
    "fox bay",
    "fox bay west",
    "garden city",
    "gold coast",
    "grand canyon",
    "grand forks",
    "grand island",
    "grand junction",
    "grand prairie",
    "grand rapids",
    "grants pass",
    "great falls",
    "great wall station",
    "green bay",
    "green river",
    "half way tree",
    "halfway tree",
    "hall beach",
    "halls creek",
    "happy valley goose bay",
    "hay river",
    "hot springs",
    "international falls",
    "iron mountain",
    "island lake",
    "john day",
    "key west",
    "king salmon",
    "kitty hawk",
    "la grange",
    "la union",
    "lake city",
    "little current",
    "little rock",
    "long beach",
    "mason city",
    "may pen",
    "meadow lake",
    "meander river",
    "medicine hat",
    "miles city",
    "moose jaw",
    "mount barker",
    "mount magnet",
    "mountain village",
    "my tho",
    "myrtle beach",
    "national city",
    "new haven",
    "north bay",
    "north shore",
    "oak ridge",
    "orange walk",
    "oxford house",
    "pa an",
    "palm coast",
    "palm springs",
    "parry sound",
    "peace river",
    "peter i island",
    "phoenix mesa",
    "pilot point",
    "pine bluff",
    "pine creek",
    "play cu",
    "point hope",
    "pond inlet",
    "poplar bluff",
    "port hardy",
    "port maria",
    "port said",
    "rapid city",
    "red deer",
    "red devil",
    "red lake",
    "repulse bay",
    "rock hill",
    "rock island",
    "rocky mount",
    "saint john",
    "saint john's",
    "salt lake city",
    "sand point",
    "savanna la mar",
    "son la",
    "south bend",
    "southern cross",
    "spring hill",
    "state college",
    "stony rapids",
    "streaky bay",
    "sunshine coast",
    "swan hill",
    "swift current",
    "tall afar",
    "tan an",
    "tan tan",
    "the pas",
    "three springs",
    "thunder bay",
    "tom price",
    "traverse city",
    "troll station",
    "trout river",
    "truth or consequences",
    "tweed heads",
    "twin falls",
    "uranium city",
    "van horn",
    "victor harbor",
    "villa maria",
    "villa martin",
    "villa union",
    "west bend",
    "west palm beach",
    "white sulphur springs",
    "winter haven",
];

/// Those of [`ORDINARY`] that follow `in`, `from` or `to` as ordinary words
/// too (`the captain in port said`, `to point hope at`), or that are two
/// short parts of words: a region or `the city of` has to show the place.
/// Sorted by bytes.
const NEVER_BY_A_PREPOSITION: [&str; 8] =
    ["f s", "hot springs", "king salmon", "little current", "my tho", "point hope", "port said", "swift current"];

/// Those of [`ORDINARY`] that need no evidence, since nobody writes them
/// for anything but the place: no lake has the city of `salt lake city`,
/// `baton rouge` is French, and no English sentence has `repulse` before
/// `bay`.
const ONLY_A_PLACE: [&str; 3] = ["baton rouge", "repulse bay", "salt lake city"];

/// What a name of ordinary words is in a line without capitals: `None` for
/// a key with another word in it, or one of [`ONLY_A_PLACE`].
pub(super) fn ordinary(key: &str) -> Option<Name> {
    if ORDINARY.binary_search(&key).is_err() || ONLY_A_PLACE.contains(&key) {
        None
    } else if NEVER_BY_A_PREPOSITION.contains(&key) {
        Some(Name::CommonWord)
    } else {
        Some(Name::Word)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BUNDLED_TABLE, Folder};

    #[test]
    fn the_names_of_ordinary_words_are_sorted_keys_of_the_bundled_table() {
        let mut folder = Folder::new();
        let mut keys = std::collections::HashSet::new();
        for line in BUNDLED_TABLE.lines().filter(|l| !l.starts_with('#')) {
            let f: Vec<&str> = line.split(';').collect();
            keys.extend(std::iter::once(f[2]).chain(f[3].split('|')).map(|n| folder.fold(n)));
        }
        assert!(ORDINARY.windows(2).all(|w| w[0] < w[1]), "sorted and unique");
        for name in ORDINARY {
            assert!(name.contains(' ') && keys.contains(name), "{name:?} is no key of more words");
        }
        for name in NEVER_BY_A_PREPOSITION.iter().chain(&ONLY_A_PLACE) {
            assert!(ORDINARY.binary_search(name).is_ok(), "{name:?} is not in the list");
        }
    }

    #[test]
    fn a_name_of_ordinary_words_needs_evidence() {
        assert!(ordinary("little rock") == Some(Name::Word));
        assert!(ordinary("port said") == Some(Name::CommonWord));
        for key in ["salt lake city", "new york", "", "little"] {
            assert!(ordinary(key).is_none(), "{key:?}");
        }
    }
}
