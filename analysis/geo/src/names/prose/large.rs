//! The large cities of the bundled table. A title before the name of one
//! (`Miss London`) does not make the rest of the text's `London` a person.

use std::sync::OnceLock;

use crate::{BUNDLED_TABLE, Folder};

/// The fewest people of a large city, its suburbs counted as the bundled
/// table counts them. In texts with labelled names the names given to
/// people are those of smaller places (Warwick, Lawton, Pendleton), but for
/// Hanover, Hamburg, Constantine and Concepcion.
const PEOPLE: u32 = 500_000;

/// Whether `key` is the match key of a large city.
pub(super) fn is_large(key: &str) -> bool {
    static KEYS: OnceLock<Vec<String>> = OnceLock::new();
    let keys = KEYS.get_or_init(|| {
        let mut folder = Folder::new();
        let mut keys = Vec::new();
        for line in BUNDLED_TABLE.lines().filter(|l| !l.starts_with('#')) {
            let fields: Vec<&str> = line.split(';').collect();
            let &[_, _, name, others, _, _, _, _, people, ..] = fields.as_slice() else { continue };
            if people.parse().is_ok_and(|n: u32| n >= PEOPLE) {
                let names = std::iter::once(name).chain(others.split('|')).filter(|n| !n.is_empty());
                keys.extend(names.map(|n| folder.fold(n)));
            }
        }
        keys.sort_unstable();
        keys.dedup();
        keys
    });
    keys.binary_search_by(|k| k.as_str().cmp(key)).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_cities_are_read_from_the_bundled_table() {
        for key in ["london", "new york", "sao paulo", "oslo", "dublin", "liverpool", "wien", "glendale", "bari"] {
            assert!(is_large(key), "{key}");
        }
        for key in ["", "warwick", "lawton", "berkeley", "everett", "mataram", "London", "londo", "londona"] {
            assert!(!is_large(key), "{key}");
        }
    }
}
