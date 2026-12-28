//! Which default labels the scans of the first pass read, and which came with
//! the second.

use turbo_analysis_layers::PiiKind;

use super::labels::{default_label_phrases, default_labels};

/// How many labels of a kind stand first in its list: those in English,
/// German, French, Spanish, Italian, Portuguese and Dutch. The scans of the
/// first pass read these alone. The others, in Polish, Czech, Swedish, Danish,
/// Norwegian and Finnish, come after them and only add hits.
const fn first_count(kind: PiiKind) -> usize {
    match kind {
        PiiKind::Phone => 32,
        PiiKind::Card => 17,
        PiiKind::PassportNumber => 13,
        PiiKind::StreetAddress => 4,
        _ => usize::MAX,
    }
}

/// The labels of `kind` that the scans of the first pass read.
pub(crate) const fn first_labels(kind: PiiKind) -> &'static [&'static str] {
    let all = default_labels(kind);
    if first_count(kind) < all.len() { all.split_at(first_count(kind)).0 } else { all }
}

/// The labels of `kind` split into words: those, and the others.
pub(super) const fn split_label_phrases(kind: PiiKind) -> [&'static [&'static [&'static str]]; 2] {
    let all = default_label_phrases(kind);
    if first_count(kind) < all.len() {
        let (first, more) = all.split_at(first_count(kind));
        [first, more]
    } else {
        [all, &[]]
    }
}

/// The first of those.
pub(super) const fn first_label_phrases(kind: PiiKind) -> &'static [&'static [&'static str]] {
    split_label_phrases(kind)[0]
}

/// Whether the default label `phrase` of `kind` is one that the scans of the
/// first pass do not read.
pub(crate) const fn is_added_label(kind: PiiKind, phrase: u32) -> bool {
    first_count(kind) <= phrase as usize && (phrase as usize) < default_labels(kind).len()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A label put into the wrong half of a list moves the count from its word.
    #[test]
    fn the_second_half_of_each_list_starts_at_its_word() {
        let mut parted = Vec::new();
        for kind in PiiKind::builtins() {
            let (all, first) = (default_labels(kind), first_labels(kind));
            assert!(all.starts_with(first), "{kind:?}");
            for i in 0..=all.len() {
                assert_eq!(is_added_label(kind, i as u32), (first.len()..all.len()).contains(&i), "{kind:?} {i}");
            }
            if let Some(word) = all.get(first.len()) {
                // The number of a phrase is that of its label.
                let [of_first, others] = split_label_phrases(kind);
                assert_eq!((of_first.len(), of_first.len() + others.len()), (first.len(), all.len()), "{kind:?}");
                parted.push((kind, *word));
            }
        }
        parted.sort_by_key(|(_, word)| *word);
        assert_eq!(
            parted,
            [
                (PiiKind::StreetAddress, "adres"),
                (PiiKind::Card, "karty"),
                (PiiKind::PassportNumber, "paszport"),
                (PiiKind::Phone, "telefonu"),
            ]
        );
    }
}
