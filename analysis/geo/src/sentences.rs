//! The sentences of a text, as far as it takes to say whether two names are
//! in one. The chain of the document's country has no step for sentences, and
//! a currency must not change because a request asks for one.

use turbo_numeric::sentence::{ends_sentence, last_word};

use crate::dateline::country_of_state;

/// Where each sentence of a text but the first one starts.
pub(crate) struct Sentences(Vec<usize>);

impl Sentences {
    /// Those of `text`, whose dateline, if any, ends at `dateline` and is one.
    pub(crate) fn of(text: &str, dateline: Option<usize>) -> Sentences {
        let marks = text.match_indices(['.', '!', '?', '\n']);
        // `Moline, Ill. Mayor Doe`
        let state = |at: usize| country_of_state(last_word(&text[..at])).is_some();
        let ends = marks.map(|(at, _)| at + 1).filter(|&at| ends_sentence(text, at) && !state(at));
        let mut starts: Vec<usize> = ends.collect();
        starts.extend(dateline);
        starts.sort_unstable();
        Sentences(starts)
    }

    /// The number of the one with the byte `at`.
    pub(crate) fn at(&self, at: u32) -> usize {
        self.0.partition_point(|&start| start <= at as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_byte_is_in_one_and_a_dateline_is_one() {
        let text = "PERTH, May 5 - It rained. It did.";
        let sentences = Sentences::of(text, Some(13));
        let of = |word: &str| sentences.at(text.find(word).unwrap() as u32);
        assert_eq!([of("PERTH"), of("5"), of("It rained"), of("rained"), of("It did")], [0, 0, 1, 1, 2]);
        assert_eq!(Sentences::of(text, None).at(30), 1);
        // The first byte of a sentence is in it.
        assert_eq!([12, 13].map(|at| sentences.at(at)), [0, 1]);
        assert_eq!(Sentences::of("Rain\n\nPerth had it all", None).at(6), 1);
    }

    #[test]
    fn a_short_state_ends_no_sentence() {
        for (text, ends) in [
            ("It rained in Moline, Ill. Mayor Doe said so.", 0),
            ("It rained in Rush, Ont. Mayor Doe said so.", 0),
            ("It rained in Perth, W.A. Mayor Doe said so.", 0),
            ("It rained in Rush. Mayor Doe said so.", 1),
            ("It rained in Moline, Ill! Mayor Doe said so.", 1),
        ] {
            assert_eq!(Sentences::of(text, None).0.len(), ends, "{text}");
        }
    }
}
