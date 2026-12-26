//! The sentences of a text, as far as it takes to say whether two names are
//! in one. The chain of the document's country has no step for sentences, and
//! a currency must not change because a request asks for one.

use crate::dateline::country_of_state;

/// The words that a dot shortens and a name follows (`Mt. Isa`, `Sen. Doe`).
const SHORTENED: [&str; 28] = [
    "Adm", "Aust", "Capt", "Col", "Dr", "Ft", "Gen", "Gov", "Lt", "Messrs", "Mr", "Mrs", "Ms", "Mt", "No", "Pres",
    "Prof", "Pt", "Qld", "Rep", "Rev", "Sen", "Sgt", "St", "Ste", "Tas", "Vic", "vs",
];

/// The most bytes of a line that was not cut to a width. A headline is
/// shorter.
const WIDTH: usize = 60;
/// The fewest words of a line that is a sentence of its own. An address has
/// lines with fewer (`Perth`, `Australia`).
const WORDS: usize = 3;

/// Where each sentence of a text but the first one starts.
pub(crate) struct Sentences(Vec<usize>);

impl Sentences {
    /// Those of `text`, whose dateline, if any, ends at `dateline` and is one.
    /// Where a mark can be another thing than the end of one, it is none.
    pub(crate) fn of(text: &str, dateline: Option<usize>) -> Sentences {
        let marks = text.match_indices(['.', '!', '?', '\n']);
        let mut starts: Vec<usize> = marks.map(|(at, _)| at + 1).filter(|&at| is_end(text, at)).collect();
        starts.extend(dateline);
        starts.sort_unstable();
        Sentences(starts)
    }

    /// The number of the one with the byte `at`.
    pub(crate) fn at(&self, at: u32) -> usize {
        self.0.partition_point(|&start| start <= at as usize)
    }
}

/// Whether a sentence of `text` ends before `at`, with a mark or a line break.
fn is_end(text: &str, at: usize) -> bool {
    let (before, behind) = (&text[..at - 1], &text[at..]);
    if text[at - 1..].starts_with('\n') {
        let next = behind.split('\n').next().unwrap_or_default();
        let line = before.rsplit('\n').next().unwrap_or_default();
        let has_words = |line: &str| line.split_whitespace().nth(WORDS - 1).is_some();
        return next.trim().is_empty()
            || line.len() < WIDTH
                && has_words(line)
                && has_words(next)
                && !next.trim_start().starts_with(char::is_lowercase);
    }
    let rest = behind.trim_start_matches(['"', '\'', ')', ']', '\u{201D}', '\u{2019}']);
    let next = rest.trim_start();
    let next = next.trim_start_matches(['"', '\'', '(', '[', '\u{201C}', '\u{2018}']);
    let starts = rest.starts_with(char::is_whitespace) && !next.starts_with(char::is_lowercase);
    starts && !(text[at - 1..].starts_with('.') && is_shortened(before))
}

/// Whether a dot behind `before` is a part of its last word (`N.S`, `Sen`). A
/// number ends a sentence (`A$14.20`).
fn is_shortened(before: &str) -> bool {
    let word = before.rsplit(|c: char| !c.is_alphanumeric() && c != '.').next().unwrap_or_default();
    !word.starts_with(|c: char| c.is_ascii_digit())
        && (word.contains('.')
            || word.chars().count() < 2
            || SHORTENED.contains(&word)
            || country_of_state(&format!("{word}.")).is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sentences of `text`, cut where each starts.
    fn cut(text: &str) -> Vec<&str> {
        let mut starts = Sentences::of(text, None).0;
        starts.push(text.len());
        let mut from = 0;
        let parts = starts.into_iter().map(|to| text[std::mem::replace(&mut from, to)..to].trim());
        parts.filter(|part| !part.is_empty()).collect()
    }

    #[test]
    fn a_mark_and_space_end_a_sentence() {
        for (text, count) in [
            ("It rained. It snowed! Did it? It did.", 4),
            ("It cost A$5. It rained in 2011. It cost A$14.20. It did.", 4),
            ("\u{201C}It rained.\u{201D} (It snowed.) \"It did.\" 'Yes.' [Fine.] 5 did.", 6),
            ("It rained.\nIt snowed.", 2),
            ("No! It rained.", 2),
            ("It rained.  It snowed.", 2),
            // The dot is a part of a word or a number, or ends a short form.
            ("In Perth, W.A., it rained by 5.2 percent at www.example.org.", 1),
            ("Mr. Doe and Sen. Roe of St. Albans, Ill. Doe and Perth, W.A. Roe met J. Doe.", 1),
            ("It rained in the U.S. Senate, No. 5, at Mt. Isa vs. Perth, Ont. Doe said.", 1),
            // A small letter goes on with it.
            ("It rained etc. and it snowed. (and so on) \u{201C}No!\u{201D} he said.", 1),
            ("It rained.It snowed", 1),
            ("", 0),
            ("...", 1),
        ] {
            assert_eq!(cut(text).len(), count, "{text} {:?}", cut(text));
        }
    }

    #[test]
    fn a_line_of_words_is_a_sentence_and_a_part_of_one_is_none() {
        for (text, count) in [
            ("Rain in Perth\n\nIt rained", 2),
            ("Rain in Perth\r\n\r\nIt rained", 2),
            ("Rain in\n \nPerth", 2),
            ("Rain falls in Perth\nIt rained all day", 2),
            // An address, a table, and a line that goes on.
            ("Jane Doe\n5 Main Street\nPerth\nAustralia", 1),
            ("Rain falls in Perth\nIt rained", 1),
            ("Rain falls in Perth\nand it rained all day", 1),
        ] {
            assert_eq!(cut(text).len(), count, "{text:?} {:?}", cut(text));
        }
        // One cut to a width.
        let line = |letters: usize| format!("It rained {}\nPerth had it all", "a".repeat(letters));
        assert_eq!((cut(&line(49)).len(), cut(&line(50)).len()), (2, 1));
    }

    #[test]
    fn each_byte_is_in_one_and_a_dateline_is_one() {
        let text = "PERTH, May 5 - It rained. It did.";
        let sentences = Sentences::of(text, Some(13));
        let of = |word: &str| sentences.at(text.find(word).unwrap() as u32);
        assert_eq!([of("PERTH"), of("5"), of("It rained"), of("rained"), of("It did")], [0, 0, 1, 1, 2]);
        assert_eq!(Sentences::of(text, None).at(30), 1);
        // The first byte of a line is in its sentence.
        assert_eq!(Sentences::of("It rained all day\nPerth had it all", None).at(18), 1);
    }

    /// Each mark is looked at with the words around it, and not with the line.
    #[test]
    fn a_long_line_is_read_quickly() {
        let start = std::time::Instant::now();
        for part in ["A.", ".", "! ", "?\"", "\n", "\n\n", "a b c\n", "A. ", ". \n", "!)", "Ab.\u{201D}"] {
            Sentences::of(&part.repeat(2_000_000 / part.len()), None);
        }
        assert!(start.elapsed().as_secs() < 20, "{:?}", start.elapsed());
    }
}
