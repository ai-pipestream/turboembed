//! The names that say a country: those of the countries, of their regions
//! and of their people, looked up by their words.

use std::collections::HashMap;
use std::sync::OnceLock;

use turbo_analysis_layers::RegionCode;

use super::CountryWord;
use crate::region::tables::COUNTRY_BY_ENGLISH_NAME;

/// The names of a country beside those of the table of the region vote
/// ([`COUNTRY_BY_ENGLISH_NAME`]), which has one for each: older names,
/// longer and shorter ones, and the countries of the United Kingdom. In
/// words of lower case without accents.
const OTHER_NAMES: [(&str, [u8; 2]); 50] = [
    ("america", *b"US"),
    ("antigua", *b"AG"),
    ("bosnia", *b"BA"),
    ("britain", *b"GB"),
    ("brunei darussalam", *b"BN"),
    ("burma", *b"MM"),
    ("cabo verde", *b"CV"),
    ("czech republic", *b"CZ"),
    ("democratic republic of congo", *b"CD"),
    ("democratic republic of the congo", *b"CD"),
    ("east timor", *b"TL"),
    ("england", *b"GB"),
    ("great britain", *b"GB"),
    ("holland", *b"NL"),
    ("hong kong", *b"HK"),
    ("ivory coast", *b"CI"),
    ("korea", *b"KR"),
    ("macao", *b"MO"),
    ("macau", *b"MO"),
    ("macedonia", *b"MK"),
    ("myanmar", *b"MM"),
    ("northern ireland", *b"GB"),
    ("palestine", *b"PS"),
    ("people s republic of china", *b"CN"),
    ("republic of china", *b"TW"),
    ("republic of georgia", *b"GE"),
    ("republic of ireland", *b"IE"),
    ("republic of korea", *b"KR"),
    ("republic of the congo", *b"CG"),
    ("russian federation", *b"RU"),
    ("saint barthelemy", *b"BL"),
    ("saint helena", *b"SH"),
    ("saint kitts", *b"KN"),
    ("saint kitts and nevis", *b"KN"),
    ("saint lucia", *b"LC"),
    ("saint martin", *b"MF"),
    ("saint pierre and miquelon", *b"PM"),
    ("saint vincent and the grenadines", *b"VC"),
    ("scotland", *b"GB"),
    ("st kitts", *b"KN"),
    ("st vincent and the grenadines", *b"VC"),
    ("swaziland", *b"SZ"),
    ("trinidad", *b"TT"),
    ("turkey", *b"TR"),
    ("turks and caicos", *b"TC"),
    ("united states of america", *b"US"),
    ("us virgin islands", *b"VI"),
    ("vatican", *b"VA"),
    ("viet nam", *b"VN"),
    ("wales", *b"GB"),
];

/// A nationality word and its country a line, sorted: the adjective and the
/// word for a person where that is another one (`Danish`, `Dane`). A plural
/// that only adds an `s` is not listed. Written for the countries of the
/// table of the region vote. Left out are the words of more than one
/// country (`Congolese`, `Macedonian`), of none of today's (`Persian`), and
/// `Pole`, which is a word.
static NATIONALITIES: &str = include_str!("nationalities.txt");

/// A first-level region and its country a line, sorted: `Queensland`,
/// `Bayern`. Picked by hand out of the region field of the
/// bundled table (Natural Earth, public domain), which writes them without
/// accents and mostly in the language of the country; [`ENGLISH_REGIONS`]
/// has some of the English names. Left out are those
/// that are words or the names of people (`Central`, `Virginia`), that are the
/// names of regions of two countries (`Punjab`), and that are a city's name
/// first (`New York`, `Washington`). `Georgia` is a country above.
static REGIONS: &str = include_str!("regions.txt");

/// The English names of regions that the table has in the language of the
/// country. Not `Brittany` and `Victoria`, which are first names too.
const ENGLISH_REGIONS: [(&str, [u8; 2]); 10] = [
    ("andalusia", *b"ES"),
    ("bavaria", *b"DE"),
    ("catalonia", *b"ES"),
    ("flanders", *b"BE"),
    ("lombardy", *b"IT"),
    ("normandy", *b"FR"),
    ("sardinia", *b"IT"),
    ("saxony", *b"DE"),
    ("tuscany", *b"IT"),
    ("wallonia", *b"BE"),
];

/// One name after its first word.
pub(super) struct Name {
    /// The words after the first.
    pub(super) rest: Box<[Box<str>]>,
    pub(super) country: RegionCode,
    pub(super) word: CountryWord,
}

/// The names by their first word, the longest first.
pub(super) struct Names(HashMap<Box<str>, Vec<Name>>);

impl Names {
    pub(super) fn get() -> &'static Names {
        static NAMES: OnceLock<Names> = OnceLock::new();
        NAMES.get_or_init(Names::build)
    }

    fn build() -> Names {
        let mut names = Names(HashMap::new());
        for (name, code) in OTHER_NAMES.iter().chain(&COUNTRY_BY_ENGLISH_NAME) {
            names.add(name, *code, CountryWord::Country);
        }
        for (list, word) in [(REGIONS, CountryWord::Region), (NATIONALITIES, CountryWord::Nationality)] {
            for (name, code) in lines(list) {
                names.add(name, code, word);
            }
        }
        for (name, code) in ENGLISH_REGIONS {
            names.add(name, code, CountryWord::Region);
        }
        for of_word in names.0.values_mut() {
            of_word.sort_by_key(|n| std::cmp::Reverse(n.rest.len()));
        }
        names
    }

    fn add(&mut self, name: &str, code: [u8; 2], word: CountryWord) {
        let name = name.to_lowercase().replace('&', "and");
        // The table has a second line for each name with accents, without them.
        if !name.is_ascii() {
            return;
        }
        let mut words = name.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(Box::from);
        let (Some(first), Some(country)) = (words.next(), RegionCode::new(code)) else { return };
        self.0.entry(first).or_default().push(Name { rest: words.collect(), country, word });
    }

    /// The names that start with `word`, a word in lower case without
    /// accents.
    pub(super) fn starting(&self, word: &str) -> &[Name] {
        self.0.get(word).map_or(&[], Vec::as_slice)
    }
}

/// The `name;code` lines of a list.
fn lines(list: &str) -> impl Iterator<Item = (&str, [u8; 2])> {
    list.lines().filter_map(|line| {
        let (name, code) = line.split_once(';')?;
        Some((name, code.as_bytes().try_into().ok()?))
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::BUNDLED_TABLE;
    use crate::region::tables::is_assigned_iso_country;

    #[test]
    fn the_lists_are_sorted_and_name_countries() {
        assert!(OTHER_NAMES.windows(2).all(|w| w[0].0 < w[1].0));
        for (list, count) in [(NATIONALITIES, 277), (REGIONS, 284)] {
            let all: Vec<_> = lines(list).collect();
            assert_eq!((all.len(), list.lines().count()), (count, count));
            assert!(all.windows(2).all(|w| w[0].0 < w[1].0), "sorted and unique");
            for (name, code) in all {
                assert!(is_assigned_iso_country(code), "{name}");
                assert!(name.is_ascii() && name == name.trim() && !name.contains("  "), "{name}");
            }
        }
        assert!(OTHER_NAMES.iter().chain(&ENGLISH_REGIONS).all(|&(_, code)| is_assigned_iso_country(code)));
        assert!(ENGLISH_REGIONS.iter().all(|(name, _)| lines(REGIONS).all(|(r, _)| !r.eq_ignore_ascii_case(name))));
    }

    #[test]
    fn the_regions_are_those_of_the_bundled_table() {
        let table: HashSet<(&str, &str)> = BUNDLED_TABLE
            .lines()
            .filter(|l| !l.starts_with('#'))
            .map(|l| {
                let fields: Vec<&str> = l.split(';').collect();
                (fields[7], fields[6])
            })
            .collect();
        for (name, code) in lines(REGIONS) {
            assert!(table.contains(&(name, std::str::from_utf8(&code).unwrap())), "{name}");
        }
    }

    #[test]
    fn no_name_is_in_two_lists() {
        let mut seen = HashSet::new();
        for (first, names) in &Names::get().0 {
            assert!(names.windows(2).all(|w| w[0].rest.len() >= w[1].rest.len()));
            for name in names {
                assert!(seen.insert((first, &name.rest)), "{first} {:?}", name.rest);
            }
        }
    }
}
