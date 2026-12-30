//! What a text says about its country: the names that speak for each, and
//! the dateline.

use turbo_analysis::{Anchor, Layer};

use crate::RegionCode;

/// The names that speak for a country in a text, and the country of its
/// dateline: what the region vote ([`Regions`](crate::Regions)) counted.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CountryEvidence {
    /// The countries of the vote, in its order.
    pub country: Vec<RegionCode>,
    /// The share of each in the vote.
    pub share: Vec<f64>,
    /// How many names in the text spoke for each.
    pub mentions: Vec<u32>,
    /// How many of them are different: `Australia` and `Sydney` are two.
    pub words: Vec<u32>,
    /// The country of the place in the dateline the text starts with.
    pub dateline: Option<RegionCode>,
    /// Whether the text has the credit of a news agency that writes for papers
    /// of all countries (`PERTH, March 4 (Reuters) -`), in whose stories `$` is
    /// the US dollar.
    pub international_agency: bool,
    /// Whether the dateline gives the country with the place (`PERTH,
    /// Australia -`), which a paper does for readers in another country.
    pub foreign_dateline: bool,
    /// The countries the text names in any way, each once: all of the vote and
    /// all with another sign.
    pub names: Vec<CountryNames>,
}

/// How often a text names one country.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CountryNames {
    pub country: RegionCode,
    /// The names that say the text is about the country: those of the vote and
    /// the place of the dateline.
    pub sure: u32,
    /// How many sentences have one of these. A dateline is a sentence, and so is
    /// a headline with an empty line behind it. `Canberra, the Australian
    /// capital` is one place with two names.
    pub sentences: u32,
    /// The other signs of it: the name of a currency, a part of a longer name
    /// (`U.S. Treasury`), a name that can be a person's, a short form (`NZ`).
    pub doubtful: u32,
    /// The names of the vote that mean something else here and are no sign of
    /// it: a family name behind a first name (`Tony Windsor`), and a city that
    /// the country with the most names has too (`Victoria` in a text about
    /// Australia, for Canada).
    pub left_out: u32,
}

impl CountryNames {
    /// Whether a name or a sign speaks for the country, sure or doubtful.
    pub fn is_shown(&self) -> bool {
        self.sure > 0 || self.doubtful > 0
    }
}

/// One country of [`CountryEvidence`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CountryVote {
    pub country: RegionCode,
    pub share: f64,
    pub mentions: u32,
    pub words: u32,
}

impl CountryEvidence {
    /// How many names say that the text is about `country`.
    pub fn sure_names(&self, country: RegionCode) -> u32 {
        self.names.iter().find(|n| n.country == country).map_or(0, |n| n.sure)
    }

    pub fn push(&mut self, vote: CountryVote) {
        self.country.push(vote.country);
        self.share.push(vote.share);
        self.mentions.push(vote.mentions);
        self.words.push(vote.words);
    }

    /// The countries with their votes, the first one first.
    pub fn votes(&self) -> impl ExactSizeIterator<Item = CountryVote> + '_ {
        (0..self.country.len()).map(|i| CountryVote {
            country: self.country[i],
            share: self.share[i],
            mentions: self.mentions[i],
            words: self.words[i],
        })
    }
}

impl Layer for CountryEvidence {
    const ID: &'static str = "turbo:country-evidence";

    fn anchor() -> Anchor {
        Anchor::Document
    }

    fn len(&self) -> usize {
        1
    }

    fn check(&self) -> Result<(), String> {
        let n = self.country.len();
        if [self.share.len(), self.mentions.len(), self.words.len()].iter().any(|&len| len != n) {
            return Err("a share and the counts for every country".into());
        }
        for (i, vote) in self.votes().enumerate() {
            if !(vote.share > 0.0 && vote.share <= 1.0) {
                return Err(format!("country {i} ({}) has the share {} outside (0, 1]", vote.country, vote.share));
            }
            if vote.words == 0 || vote.words > vote.mentions {
                return Err(format!("country {i} has {} mentions of {} words", vote.mentions, vote.words));
            }
        }
        for (i, names) in self.names.iter().enumerate() {
            if !names.is_shown() && names.left_out == 0 || self.names[..i].iter().any(|n| n.country == names.country) {
                return Err(format!("the names of {} are none or in two rows", names.country));
            }
            if names.sentences > names.sure || (names.sentences == 0) != (names.sure == 0) {
                let (country, sure, sentences) = (names.country, names.sure, names.sentences);
                return Err(format!("{country} has {sure} names in {sentences} sentences"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled() -> CountryEvidence {
        let mut evidence = CountryEvidence::default();
        for (country, share, mentions, words) in [("AU", 0.75, 3, 2), ("CA", 0.25, 1, 1)] {
            let country = RegionCode::parse(country).unwrap();
            evidence.push(CountryVote { country, share, mentions, words });
            evidence.names.push(CountryNames { country, sure: mentions, sentences: 1, doubtful: 1, left_out: 0 });
        }
        evidence
    }

    #[test]
    fn a_text_without_a_country_has_evidence_too() {
        assert_eq!((CountryEvidence::default().check(), CountryEvidence::default().len()), (Ok(()), 1));
        assert_eq!(filled().check(), Ok(()));
        assert_eq!(filled().votes().map(|v| v.mentions).collect::<Vec<_>>(), [3, 1]);
        let sure = |code| filled().sure_names(RegionCode::parse(code).unwrap());
        assert_eq!([sure("AU"), sure("CA"), sure("US")], [3, 1, 0]);
    }

    #[test]
    fn check_refuses_counts_that_do_not_hold_together() {
        let refused = |change: fn(&mut CountryEvidence)| {
            let mut evidence = filled();
            change(&mut evidence);
            evidence.check().unwrap_err()
        };
        assert!(refused(|e| e.words.truncate(1)).contains("every country"));
        assert!(refused(|e| e.share[0] = 0.0).contains("outside (0, 1]"));
        assert!(refused(|e| e.share[1] = f64::NAN).contains("outside (0, 1]"));
        assert!(refused(|e| e.words[0] = 4).contains("3 mentions of 4 words"));
        assert!(refused(|e| e.words[0] = 0).contains("0 words"));
        assert!(
            refused(|e| (e.names[0].sure, e.names[0].sentences, e.names[0].doubtful) = (0, 0, 0))
                .contains("names of AU")
        );
        let mut other = filled();
        other.names[0] = CountryNames { sure: 0, sentences: 0, doubtful: 0, left_out: 1, ..other.names[0] };
        assert_eq!((other.check(), other.names[0].is_shown(), other.names[1].is_shown()), (Ok(()), false, true));
        assert!(refused(|e| e.names[0].sentences = 0).contains("AU has 3 names in 0 sentences"));
        assert!(refused(|e| e.names[0].sentences = 4).contains("AU has 3 names in 4 sentences"));
        assert!(refused(|e| e.names[1].country = e.names[0].country).contains("in two rows"));
    }
}
