//! A few rules for where a sentence ends, for the steps of the country and the
//! money of a document, which have to know whether two things are in one. This
//! is not the sentence step of the pipeline (`turbo:sentences`): it misses 6
//! ends in 100, and what those steps find must not change because a request
//! asks for sentences.

/// The words that a dot shortens and a name or a number follows (`Mt. Isa`,
/// `Sen. Doe`, `Jan. 27`, `Orex Corp. Chairman Doe`).
const SHORTENED: [&str; 48] = [
    "Adm", "Apr", "Aug", "Aust", "Bros", "Capt", "Co", "Col", "Corp", "Cos", "Dec", "Dr", "Feb", "Ft", "Gen", "Gov",
    "Inc", "Jan", "Jul", "Jun", "Lt", "Ltd", "Mar", "Messrs", "Mr", "Mrs", "Ms", "Mt", "No", "Nov", "Oct", "Plc",
    "Pres", "Prof", "Pt", "Pty", "Qld", "Rep", "Rev", "Sen", "Sep", "Sept", "Sgt", "St", "Ste", "Tas", "Vic", "vs",
];

/// Whether a sentence of `text` ends right before `at`, where a dot, a question
/// mark, an exclamation mark or a line break is. A line break ends one only
/// with an empty line behind it.
///
/// Where a mark can be another thing than the end of one, it is none: the dot
/// of a short form, a mark that a small letter follows, and a dot behind a
/// closing bracket. None ends at 0.
pub fn ends_sentence(text: &str, at: usize) -> bool {
    if at == 0 {
        return false;
    }
    let (before, behind) = (&text[..at - 1], &text[at..]);
    if text[at - 1..].starts_with('\n') {
        return behind.split('\n').next().unwrap_or_default().trim().is_empty();
    }
    let rest = behind.trim_start_matches(['"', '\'', ')', ']', '\u{201D}', '\u{2019}']);
    let next = rest.trim_start();
    let next = next.trim_start_matches(['"', '\'', '(', '[', '\u{201C}', '\u{2018}']);
    let starts = rest.starts_with(char::is_whitespace) && !next.starts_with(char::is_lowercase);
    starts && !(text[at - 1..].starts_with('.') && is_shortened(last_word(before)))
}

/// The word that ends `text`, with the dots in it (`N.S`), or nothing.
pub fn last_word(text: &str) -> &str {
    text.rsplit(|c: char| !c.is_alphanumeric() && c != '.').next().unwrap_or_default()
}

/// Whether a dot behind `word` is a part of it. A number ends a sentence
/// (`A$14.20`).
fn is_shortened(word: &str) -> bool {
    !word.starts_with(|c: char| c.is_ascii_digit())
        && (word.contains('.') || word.chars().count() < 2 || SHORTENED.contains(&word))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The parts of `text`, cut where a sentence ends.
    fn cut(text: &str) -> Vec<&str> {
        let marks = text.match_indices(['.', '!', '?', '\n']).map(|(at, _)| at + 1);
        let mut from = 0;
        let ends: Vec<usize> = marks.filter(|&at| ends_sentence(text, at)).chain([text.len()]).collect();
        let parts = ends.into_iter().map(|to| text[std::mem::replace(&mut from, to)..to].trim());
        parts.filter(|part| !part.is_empty()).collect()
    }

    #[test]
    fn a_mark_and_space_end_a_sentence() {
        for (text, count) in [
            ("It rained. It snowed! Did it? It did.", 4),
            ("It cost A$5. It rained in 2011. It cost A$14.20. It did.", 4),
            ("\u{201C}It rained.\u{201D} (It snowed.) \"It did.\" 'Yes.' [Fine.] 5 did.", 6),
            ("It rained.\nIt snowed.", 2),
            ("It rained.\r\nIt snowed.", 2),
            ("No! It rained.", 2),
            ("It rained.  It snowed.", 2),
            // The dot is a part of a word or a number, or ends a short form.
            ("In Perth, W.A., it rained by 5.2 percent at www.example.org.", 1),
            ("Mr. Doe and J. Doe met in the U.S. Senate.", 1),
            // A small letter goes on with it.
            ("It rained etc. and it snowed. (and so on) \u{201C}No!\u{201D} he said.", 1),
            ("It rained.It snowed", 1),
            // One in quotation marks is cut, and one that ends behind a
            // closing bracket or quote is not.
            ("The \u{201C}Oh!\u{201D} Doe heard was hers.", 2),
            ("It rained (a lot). It snowed.", 1),
            ("It was \u{201C}wet\u{201D}. It snowed.", 1),
            ("", 0),
            ("...", 1),
        ] {
            assert_eq!(cut(text).len(), count, "{text} {:?}", cut(text));
        }
    }

    #[test]
    fn no_sentence_ends_at_the_start() {
        assert!(!ends_sentence("", 0) && !ends_sentence("! It rained.", 0));
        assert!(ends_sentence("! It rained.", 1));
    }

    /// The short forms are written here again, as in ordinary text.
    #[test]
    fn a_short_form_goes_on_with_a_name() {
        let forms = "Adm Capt Col Dr Gen Gov Lt Messrs Mr Mrs Ms Pres Prof Rep Rev Sen Sgt \
                     Ft Mt Pt St Ste Aust Qld Tas Vic No vs \
                     Jan Feb Mar Apr Jun Jul Aug Sep Sept Oct Nov Dec Bros Co Corp Cos Inc Ltd Plc Pty";
        assert_eq!(forms.split_whitespace().count(), SHORTENED.len());
        for form in forms.split_whitespace() {
            assert_eq!(cut(&format!("It was with {form}. Doe on it.")).len(), 1, "{form}");
            assert_eq!(cut(&format!("It was with x{form}. Doe was on it.")).len(), 2, "{form}");
        }
        assert_eq!(cut("The firm said on Jan. 27 that it rained in May. It did.").len(), 2);
    }

    #[test]
    fn an_empty_line_ends_a_sentence_and_a_line_break_is_a_space() {
        for (text, count) in [
            ("Rain in Perth\n\nIt rained", 2),
            ("Rain in Perth\r\n\r\nIt rained", 2),
            ("Rain in\n \nPerth", 2),
            ("Rain falls in Perth\nIt rained all day", 1),
            ("Rain falls in Perth\r\nIt rained all day", 1),
            ("The Orex Mint\n310 Main Street East\nPerth WA 6004\nAustralia", 1),
        ] {
            assert_eq!(cut(text).len(), count, "{text:?} {:?}", cut(text));
        }
    }

    /// Each mark is looked at with the words around it, and not with the line.
    #[test]
    fn a_long_line_is_read_quickly() {
        let start = std::time::Instant::now();
        for part in ["A.", ".", "! ", "?\"", "\n", "\n\n", "a b c\n", "A. ", ". \n", "!)", "Ab.\u{201D}"] {
            cut(&part.repeat(2_000_000 / part.len()));
        }
        assert!(start.elapsed().as_secs() < 20, "{:?}", start.elapsed());
    }
}
