//! What `is_word` relies on in every bundle's penultimates: each is a
//! word of at most eight lower case ASCII letters, with no full stop,
//! and the list is sorted with no repeats, as a binary search needs.

use super::{english, languages};

fn bundles() -> Vec<&'static super::Bundle> {
    let mut all = vec![&english::ENGLISH];
    all.extend(languages::codes().map(|code| languages::bundle(code).expect("bundled language")));
    all
}

#[test]
fn every_penultimate_is_a_short_lower_case_word_without_a_full_stop() {
    let bundles = bundles();
    assert_eq!(bundles.len(), 14);
    for bundle in bundles {
        for word in bundle.penultimates {
            assert!(!word.contains('.'), "{}: {word}", bundle.code);
            assert!(!word.is_empty() && word.len() <= 8, "{}: {word}", bundle.code);
            assert!(word.bytes().all(|b| b.is_ascii_lowercase()), "{}: {word}", bundle.code);
        }
        assert!(bundle.penultimates.windows(2).all(|w| w[0] < w[1]), "{}", bundle.code);
    }
}
