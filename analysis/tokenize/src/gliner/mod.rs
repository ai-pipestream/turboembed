//! Source word spans for GLiNER checkpoints configured with the Python
//! whitespace splitter: matches of `\w+(?:[-_]\w+)*|\S` in CPython 3.12.

mod class;

use class::is_word;
use turbo_analysis::{Annotator, Error, Key, Locality, Refs, Span, View};
use turbo_analysis_layers::{Sentences, Tokens};
use turbo_unicode::whitespace::is_python_space;

/// Tokenizes the source with the GLiNER whitespace splitter, preserving punctuation.
#[derive(Clone, Copy, Default)]
pub struct GlinerWordTokenizer;

impl Annotator for GlinerWordTokenizer {
    const ID: &'static str = "turbo-tokenize:gliner-words";
    type Reads = (View, Option<Sentences>);
    type Writes = (Tokens,);

    fn annotate(&self, (view, sentences): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        Ok((crate::tokenize_units(Self::ID, view, sentences, |text, _, out| word_spans(text, out))?,))
    }

    fn locality(&self) -> Locality {
        Locality::Partition(Key::<Sentences>::DEFAULT.id())
    }
}

/// Appends UTF-8 byte spans relative to the unchanged text.
pub fn word_spans(text: &str, out: &mut Vec<Span>) {
    let mut chars = text.char_indices().peekable();
    while let Some((start, c)) = chars.next() {
        if is_python_space(c) {
            continue;
        }
        if is_word(c) {
            while let Some(&(at, next)) = chars.peek() {
                // A hyphen belongs to the word only when another word character follows.
                if !is_word(next) && !(next == '-' && text[at + 1..].chars().next().is_some_and(is_word)) {
                    break;
                }
                chars.next();
            }
        }
        let end = chars.peek().map_or(text.len(), |&(at, _)| at);
        out.push(Span::new(start as u32, end as u32));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_word_and_whitespace_classes() {
        // FNV-1a over CPython 3.12 / UCD 15.0 re.fullmatch decisions, in scalar order.
        // Each byte is word + 2 * space. Surrogates cannot occur in UTF-8.
        let mut hash = turbo_analysis::Fnv1a::new();
        for c in (0..=0x10ffff).filter_map(char::from_u32) {
            hash.u8(u8::from(is_word(c)) | (u8::from(is_python_space(c)) << 1));
        }
        assert_eq!(hash.finish(), 0x678e_7c07_1c77_9e07);
    }

    #[test]
    fn checkpoint_word_boundaries() {
        for (text, expected) in [
            ("Gardena / Compton", &["Gardena", "/", "Compton"][..]),
            ("Don't re-label x--y, a_b.", &["Don", "'", "t", "re-label", "x", "-", "-", "y", ",", "a_b", "."]),
            (
                "café/東京 🧬 cafe\u{301} a\u{200d}b",
                &["café", "/", "東京", "🧬", "cafe", "\u{301}", "a", "\u{200d}", "b"],
            ),
            ("x\u{1c89}y\u{1c}z", &["x", "\u{1c89}", "y", "z"]),
            ("A simple sentence", &["A", "simple", "sentence"]),
            (" \r\n\t", &[]),
        ] {
            let mut spans = Vec::new();
            word_spans(text, &mut spans);
            assert_eq!(spans.iter().map(|s| &text[s.range()]).collect::<Vec<_>>(), expected);
        }
    }
}
