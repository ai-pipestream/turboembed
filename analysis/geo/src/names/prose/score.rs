//! What the text around a name makes of it, how sure that is, and which
//! names are left when some of them overlap.
//!
//! The scores are measured, not learned: how often a name of each verdict is
//! a place by the labels of three sets of English texts, the novels of
//! LitBank, the news, letters and speech of MASC and the messages of
//! WNUT 2017. Treebanks label a proper noun and not of what, so they are no
//! part of the counts.

use std::cmp::Reverse;

use turbo_glossary::Candidate;

use crate::names::NameMatch;

/// The least score of a name that [`NamePolicy::Prose`](super::NamePolicy::Prose)
/// reads as a place. A name below it starts the name of an organisation, is
/// a person's or has nothing that shows a place.
pub const PLACE_SCORE: f64 = WRITTEN;

/// A name of one word with a capital and nothing else: 631 of 792 names.
const WRITTEN: f64 = 0.80;
/// A name of more words: 439 of 487.
const WORDS: f64 = 0.90;
/// A name that the text shows as a place: 503 of 534. A word such as `in`
/// (327 of 348), a state or a country after the name (124 of 131) and a
/// verb such as `visited` (38 of 41) have about the same share.
const SHOWN: f64 = 0.94;
/// A word or a family name with no evidence: 109 of 492.
const DOUBTFUL: f64 = 0.22;
/// The start of an organisation's name: 23 of 124.
const ORGANISATION: f64 = 0.19;
/// A first name with no evidence: 73 of 478.
const FIRST_NAME: f64 = 0.15;
/// A name after a title or a first name (0 of 154), or one that the text
/// gives to a person elsewhere (1 of 21): 1 of 175.
const PERSON: f64 = 0.01;

/// What the text around a candidate says of it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::names) enum Verdict {
    /// A word, a letter or a first name with nothing that shows a place,
    /// which a document is full of. It has no score.
    No,
    /// The start of an organisation's name, and so are the names in it.
    Organisation,
    /// A name after a title or a first name.
    Person,
    /// A large city after a title, a person's name there and nowhere else.
    LargePerson,
    /// A name that is also a word or a family name, with no evidence.
    Doubtful,
    /// A name that is also a first name, with no evidence.
    DoubtfulPerson,
    /// A name of one word that the text gives to a person elsewhere.
    ElsewherePerson,
    /// A name of one word with a capital and nothing else, a place unless
    /// the text gives it to a person elsewhere.
    Written,
    /// A name of more words.
    Words,
    /// A name with evidence that it is a place, or in a list of places.
    Shown,
}

impl Verdict {
    /// Whether the name is read as a place.
    pub(super) fn is_place(self) -> bool {
        matches!(self, Verdict::Written | Verdict::Words | Verdict::Shown)
    }

    /// How often a name of this verdict is a place, `None` for one that is
    /// not reported.
    pub(super) fn score(self) -> Option<f64> {
        match self {
            Verdict::No => None,
            Verdict::Organisation => Some(ORGANISATION),
            Verdict::Person | Verdict::LargePerson | Verdict::ElsewherePerson => Some(PERSON),
            Verdict::Doubtful => Some(DOUBTFUL),
            Verdict::DoubtfulPerson => Some(FIRST_NAME),
            Verdict::Written => Some(WRITTEN),
            Verdict::Words => Some(WORDS),
            Verdict::Shown => Some(SHOWN),
        }
    }
}

/// Appends to `out` the names that have a score, in text order and without
/// overlaps. The names read as places come first, leftmost and then longest
/// as [`turbo_glossary::select`] takes them, and the others only where they
/// touch none of those, so a caller that asks for the places alone gets the
/// same ones as with the others beside them. `candidates` are in the order
/// of `verdicts`; `left` is a buffer.
pub(in crate::names) fn select(
    candidates: &[Candidate],
    verdicts: &[Verdict],
    left: &mut Vec<NameMatch>,
    out: &mut Vec<NameMatch>,
) {
    let first = out.len();
    for places in [true, false] {
        left.clear();
        let these = candidates.iter().zip(verdicts).filter(|(_, v)| v.is_place() == places);
        left.extend(these.filter_map(|(c, v)| Some(NameMatch { span: c.span, key: c.entry, score: v.score()? })));
        left.sort_unstable_by_key(|m| (m.span.start, Reverse(m.span.end), m.key));
        let taken = out.len();
        let (mut at, mut end) = (first, 0);
        for m in left.iter() {
            while at < taken && out[at].span.end <= m.span.start {
                at += 1;
            }
            if m.span.start >= end && !(at < taken && out[at].span.start < m.span.end) {
                end = m.span.end;
                out.push(*m);
            }
        }
    }
    out[first..].sort_unstable_by_key(|m| m.span);
}

#[cfg(test)]
mod tests {
    use turbo_analysis::Span;
    use turbo_glossary_layers::EntryIx;

    use super::*;

    fn chosen(names: &[(u32, u32, Verdict)]) -> Vec<(u32, u32)> {
        let candidates: Vec<Candidate> = (0..)
            .zip(names)
            .map(|(k, n)| Candidate { span: Span::new(n.0, n.1), tokens: 0, entry: EntryIx(k) })
            .collect();
        let verdicts: Vec<Verdict> = names.iter().map(|n| n.2).collect();
        let before = NameMatch { span: Span::new(90, 99), key: EntryIx(9), score: 0.5 };
        let (mut left, mut out) = (vec![before], vec![before]);
        select(&candidates, &verdicts, &mut left, &mut out);
        assert_eq!(out[0], before, "what the caller has stays in front");
        for m in &out[1..] {
            assert_eq!(Some(m.score), verdicts[m.key.0 as usize].score());
        }
        out[1..].iter().map(|m| (m.span.start, m.span.end)).collect()
    }

    #[test]
    fn a_place_wins_and_then_the_first_and_the_longest() {
        use Verdict::*;
        // A place inside a longer doubtful name, across its end and its start.
        assert_eq!(chosen(&[(0, 9, Doubtful), (4, 9, Written)]), [(4, 9)]);
        assert_eq!(chosen(&[(0, 9, Doubtful), (4, 12, Shown)]), [(4, 12)]);
        assert_eq!(chosen(&[(0, 9, Words), (4, 12, Person)]), [(0, 9)]);
        // The names beside it stay, one that touches it too.
        assert_eq!(chosen(&[(0, 4, Person), (4, 9, Shown), (9, 12, Doubtful)]), [(0, 4), (4, 9), (9, 12)]);
        // A doubtful name that lost to a place hides no other.
        assert_eq!(chosen(&[(0, 5, Doubtful), (0, 9, Doubtful), (6, 9, Shown)]), [(0, 5), (6, 9)]);
        // The first, then the longest, among names of one kind.
        assert_eq!(chosen(&[(0, 5, Doubtful), (0, 9, Person), (3, 12, Organisation)]), [(0, 9)]);
        assert_eq!(chosen(&[(0, 5, Shown), (0, 9, Words), (3, 12, Written)]), [(0, 9)]);
        // One with no score is no name, and hides none.
        assert_eq!(chosen(&[(0, 9, No), (4, 9, Doubtful)]), [(4, 9)]);
        assert_eq!(chosen(&[]), []);
    }

    #[test]
    fn a_verdict_is_a_place_from_the_least_score_of_one_up() {
        use Verdict::*;
        let all = [Organisation, Person, LargePerson, Doubtful, DoubtfulPerson, ElsewherePerson, Written, Words, Shown];
        for verdict in all {
            let score = verdict.score().unwrap();
            assert!(score > 0.0 && score < 1.0, "{verdict:?}");
            assert_eq!(verdict.is_place(), score >= PLACE_SCORE, "{verdict:?}");
        }
        assert!(No.score().is_none() && !No.is_place());
    }
}
