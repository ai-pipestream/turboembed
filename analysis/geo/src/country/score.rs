//! What the text around a name makes of it, and how sure that is.
//!
//! The scores are measured, not learned, as those of the place names are:
//! how often a name of each use is a place by the labels of the novels of
//! LitBank, the news, letters and speech of MASC and the messages of WNUT
//! 2017. The labels of a nationality word are of no help, see
//! [`NATIONALITY`].

/// A country or a region with nothing against it: 1887 of 1992 names. Of
/// the 105 others 64 have no label at all (`the U.S. response`), 33 are in
/// the name of an organisation and 8 are a person. The countries alone have
/// 1368 of 1419, the short names (`U.S.`, `UK`) 116 of 139 and the regions
/// 403 of 434.
const PLACE: f64 = 0.95;
/// A part of a longer name (`Bank of England`, `Hong Kong Island`): 194 of
/// 311. The labels give 87 of the others to an organisation.
const INSIDE: f64 = 0.62;
/// A name that is a word or a person's too, with nothing that shows the
/// country: 6 of 61.
const BARE: f64 = 0.10;
/// A nationality word. The labels call 55 of 1281 a place, and 126 a group
/// of people, since no set has a label for these. So this is another count:
/// in the texts with a country or a region beside the word, its country is
/// one of those in 705 of 1122. For a country's own name that is 1227 of
/// 1424, which gives the word 0.73 of the say of a name
/// ([`NATIONALITY_WEIGHT`]).
const NATIONALITY: f64 = 0.63;

/// The weight of a nationality word in the region vote
/// ([`DocumentRegionAnnotator::with_country_names`](crate::DocumentRegionAnnotator::with_country_names)),
/// where a country's name has 0.95: 0.73 of it.
pub const NATIONALITY_WEIGHT: f64 = 0.70;

/// What a text makes of a name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Use {
    /// A country or a region: a name that is no word and no person's, or one
    /// that is and that the text shows as a place.
    Place,
    /// A name that is a word too after a word that a person stands after as
    /// well (`from Turkey`), which the rest of the text decides.
    Likely,
    /// A name that is a word or a person's too, and nothing else.
    Bare,
    /// A part of a longer name.
    Inside,
    /// A nationality word.
    Nationality,
}

impl Use {
    pub(super) fn score(self) -> f64 {
        match self {
            Use::Place => PLACE,
            Use::Inside => INSIDE,
            Use::Likely | Use::Bare => BARE,
            Use::Nationality => NATIONALITY,
        }
    }
}

#[cfg(test)]
mod tests {
    use turbo_analysis_layers::PLACE_SCORE;

    use super::*;

    #[test]
    fn only_a_place_has_the_score_of_one() {
        assert!(Use::Place.score() >= PLACE_SCORE);
        for other in [Use::Inside, Use::Likely, Use::Bare, Use::Nationality] {
            assert!(other.score() > 0.0 && other.score() < PLACE_SCORE, "{other:?}");
        }
    }
}
