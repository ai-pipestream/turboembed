//! What the text around a name makes of it, how sure that is, and which
//! names are left when some of them overlap.
//!
//! The scores are measured, not learned: how often a name of each verdict is
//! a place by the labels of three sets of English texts, the novels of
//! LitBank, the news, letters and speech of MASC and the messages of
//! WNUT 2017. Treebanks label a proper noun and not of what, so they are no
//! part of the counts.
//!
//! `analysis/query/examples/place_name_scores.rs` counts them again from the
//! folders of the three sets, and names their revisions:
//!
//! - LitBank at commit `3e50db0f`, all 100 texts: a place is a `GPE`, `LOC`
//!   or `FAC`, a person a `PER`, an organisation an `ORG`;
//! - MASC 3.0.0, the 390 documents with a named entity layer that are not of
//!   Twitter: `location`, `person` and `org`;
//! - WNUT 2017 at commit `e52a2d2a`, all 5,690 messages: `location`,
//!   `person`, and `group` or `corporation`.
//!
//! A place is right when one label of a place has all of its words inside.
//! An organisation or a person has the same words when a label of its kind
//! has the same span, and shares words with one that has a character of it.
//! The rules were written with these texts in sight. The tool prints a row
//! for each score. The parts of a class that the comments below give (`in`
//! by itself, a title by itself) were counted once with the verdicts at
//! hand, and it does not print them.

use std::cmp::Reverse;

use turbo_analysis::Span;
use turbo_analysis_layers::PLACE_SCORE;
use turbo_glossary::Candidate;

use super::whole::{organisation_around, person_around};
use crate::names::{NameKind, NameMatch};

/// A name of one word with a capital and nothing else: 631 of 792 names:
/// 0.84 in LitBank, 0.85 in MASC and 0.52 in WNUT 2017 (62 of
/// 120). The least sure of the places, so it is [`PLACE_SCORE`].
const WRITTEN: f64 = PLACE_SCORE;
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

/// The name of an organisation around a place: 109 of 142 are the same words
/// as a label's, and 136 share some with one.
const ORGANISATION_NAME: f64 = 0.77;
/// The name of a person around a place: 99 of 175 are the same words as a
/// label's, and 174 share some with one. MASC leaves the title out of its
/// labels (`Gore` in `Vice President Gore`), LitBank does not.
const PERSON_NAME: f64 = 0.57;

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
    /// A large city after a title, a person's name there and nowhere else
    /// but for a text that has it after a first name too.
    LargeTitled,
    /// A large city after a first name, a person's name there and nowhere
    /// else but for a text that has it after a title too.
    LargeNamed,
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
            Verdict::Person | Verdict::LargeTitled | Verdict::LargeNamed | Verdict::ElsewherePerson => Some(PERSON),
            Verdict::Doubtful => Some(DOUBTFUL),
            Verdict::DoubtfulPerson => Some(FIRST_NAME),
            Verdict::Written => Some(WRITTEN),
            Verdict::Words => Some(WORDS),
            Verdict::Shown => Some(SHOWN),
        }
    }
}

/// The buffers of [`select`].
#[derive(Default)]
pub(in crate::names) struct Chosen {
    /// The candidates left to choose from.
    left: Vec<u32>,
    /// Those that are chosen.
    names: Vec<u32>,
    /// The organisations and persons around them.
    around: Vec<NameMatch>,
}

/// Appends to `out` the names that have a score, in text order: the places
/// without overlaps, and around one of them the name of an organisation or
/// a person that it is a part of. The names read as places come first,
/// leftmost and then longest as [`turbo_glossary::select`] takes them, and
/// the others only where they touch none of those, so a caller that asks for
/// the places alone gets the same ones as with the others beside them.
/// `candidates` are in the order of `verdicts`.
pub(in crate::names) fn select(
    text: &str,
    candidates: &[Candidate],
    verdicts: &[Verdict],
    Chosen { left, names, around }: &mut Chosen,
    out: &mut Vec<NameMatch>,
) {
    let span = |i: u32| candidates[i as usize].span;
    names.clear();
    for places in [true, false] {
        left.clear();
        let these = (0..).zip(verdicts).filter(|(_, v)| v.is_place() == places && v.score().is_some());
        left.extend(these.map(|(i, _)| i));
        left.sort_unstable_by_key(|&i| (span(i).start, Reverse(span(i).end), candidates[i as usize].entry));
        let taken = names.len();
        let (mut at, mut end) = (0, 0);
        for &i in left.iter() {
            let s = span(i);
            while at < taken && span(names[at]).end <= s.start {
                at += 1;
            }
            if s.start >= end && !(at < taken && span(names[at]).start < s.end) {
                end = s.end;
                names.push(i);
            }
        }
    }
    names.sort_unstable_by_key(|&i| span(i));
    around.clear();
    for &i in names.iter() {
        let (c, verdict) = (&candidates[i as usize], verdicts[i as usize]);
        if let Some((kind, span, score)) = name_around(text, c.span, verdict) {
            around.push(NameMatch { span, key: c.entry, kind, score });
        }
    }
    around.sort_by_key(|m| (m.span.start, Reverse(m.span.end)));
    let first = out.len();
    out.extend(names.iter().map(|&i| {
        let c = &candidates[i as usize];
        let score = verdicts[i as usize].score().unwrap_or_default();
        NameMatch { span: c.span, key: c.entry, kind: NameKind::Location, score }
    }));
    let mut end = 0;
    for m in around.iter() {
        // A place lies inside the longer name or outside, not across an end
        // of it (`Dover College Council Bluffs`).
        let holds = |at: u32| {
            let i = names.partition_point(|&i| span(i).start < at);
            i > 0 && span(names[i - 1]).end > at
        };
        if m.span.start >= end && !holds(m.span.start) && !holds(m.span.end) {
            end = m.span.end;
            out.push(*m);
        }
    }
    out[first..].sort_by_key(|m| m.span);
}

/// The organisation or the person whose name the place at `name` is a part
/// of, by its verdict and the words before it, and the score of that.
fn name_around(text: &str, name: Span, verdict: Verdict) -> Option<(NameKind, Span, f64)> {
    match verdict {
        Verdict::Person | Verdict::LargeTitled | Verdict::LargeNamed => {
            Some((NameKind::Person, person_around(text, name), PERSON_NAME))
        }
        Verdict::ElsewherePerson => Some((NameKind::Person, name, PERSON_NAME)),
        _ => organisation_around(text, name).map(|span| (NameKind::Organization, span, ORGANISATION_NAME)),
    }
}

#[cfg(test)]
mod tests {
    use turbo_analysis::Span;
    use turbo_glossary_layers::EntryIx;

    use super::*;

    /// The spans that are left of `names`, over a text without a word.
    fn chosen(names: &[(u32, u32, Verdict)]) -> Vec<(u32, u32)> {
        let candidates: Vec<Candidate> = (0..)
            .zip(names)
            .map(|(k, n)| Candidate { span: Span::new(n.0, n.1), tokens: 0, entry: EntryIx(k) })
            .collect();
        let verdicts: Vec<Verdict> = names.iter().map(|n| n.2).collect();
        let before = NameMatch { span: Span::new(90, 99), key: EntryIx(9), kind: NameKind::Location, score: 0.5 };
        let mut out = vec![before];
        let text = ".".repeat(20);
        let mut buffers = Chosen { left: vec![7], names: vec![7], around: vec![before] };
        select(&text, &candidates, &verdicts, &mut buffers, &mut out);
        assert_eq!(out[0], before, "what the caller has stays in front");
        out.retain(|m| m.kind == NameKind::Location);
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
        let all = [
            Organisation,
            Person,
            LargeTitled,
            LargeNamed,
            Doubtful,
            DoubtfulPerson,
            ElsewherePerson,
            Written,
            Words,
            Shown,
        ];
        for verdict in all {
            let score = verdict.score().unwrap();
            assert!(score > 0.0 && score < 1.0, "{verdict:?}");
            assert_eq!(verdict.is_place(), score >= PLACE_SCORE, "{verdict:?}");
        }
        assert!(No.score().is_none() && !No.is_place());
        // The readers that take an entity for sure go by this score too.
        assert!([ORGANISATION_NAME, PERSON_NAME].iter().all(|&score| score > 0.0 && score < PLACE_SCORE));
    }
}
