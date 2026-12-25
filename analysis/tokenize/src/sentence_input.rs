//! Source sentence-boundary input V1, separate from lexical/search tokens.
//! Unicode 18 word boundaries intersected with extended grapheme boundaries;
//! only entirely whitespace segments are omitted. No normalization or joining.

use turbo_analysis::{Span, Spans, View};
use turbo_analysis_layers::Tokens;

// Updating Unicode tables must not silently revise an already trained head's input.
const _: () = assert!(matches!(turbo_unicode::UNICODE_VERSION, (18, 0, 0)));

/// The source byte spans of the V1 head, including punctuation and symbols.
/// Word breaks inside an extended grapheme are not cuts.
pub fn source_boundary_spans(text: &str) -> Vec<Span> {
    let mut spans = Vec::new();
    let mut graphemes = turbo_unicode::grapheme_boundaries(text).peekable();
    let mut start = 0;
    crate::uax29::for_each_segment(text, |_, end| {
        while graphemes.peek().is_some_and(|&g| g < end as usize) {
            graphemes.next();
        }
        if graphemes.peek() != Some(&(end as usize)) {
            return;
        }
        let piece = &text[start as usize..end as usize];
        if !turbo_unicode::whitespace::is_blank(piece) {
            spans.push(Span::new(start, end));
        }
        start = end;
    });
    spans
}

/// The unexported input tokens of the V1 sentence head. The caller's
/// lexical Tokens and Subwords remain unchanged.
pub fn source_boundary_tokens(view: &View) -> Tokens {
    let mut spans = Spans::new(view.id());
    for span in source_boundary_spans(view.text()) {
        spans.push(span);
    }
    Tokens { spans, sentence: None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marks_contractions_indic_and_emoji_are_source_aligned() {
        let text = "She didn't answer, “Really?”\u{00a0}फिर मैंने पूछा। 東京。👩‍🔬";
        let spans = source_boundary_spans(text);
        let forms: Vec<_> = spans.iter().map(|s| &text[s.range()]).collect();
        assert_eq!(
            forms,
            ["She", "didn't", "answer", ",", "“", "Really", "?", "”", "फिर", "मैंने", "पूछा", "।", "東", "京", "。", "👩‍🔬"]
        );
        let cuts: Vec<_> = turbo_unicode::grapheme_boundaries(text).collect();
        assert!(spans.iter().all(|s| cuts.contains(&(s.start as usize)) && cuts.contains(&(s.end as usize))));
        assert!(source_boundary_spans(" \r\n").is_empty());
    }
}
