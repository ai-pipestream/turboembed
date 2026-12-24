//! Opt-in contextual veto for a narrow class of CJK rule boundaries.

use std::path::Path;

use turbo::status::{Error as CoreError, INVALID_ARGUMENT, Result as CoreResult};
use turbo_analysis::{Annotator, Error, Execution, Fnv1a, ModelRef, Refs, Span, Spans, View};
use turbo_analysis_layers::Sentences;
use turbo_sentdetect::RuleSentenceDetector;
use turbo_unicode::{Script, script::script};

use crate::{SatAnnotator, SatOptions};

/// Writes rule-based sentence spans, using an explicitly loaded SaT model
/// to check ambiguous question/exclamation boundaries immediately after
/// a matched quote in Japanese or Chinese. No model cuts are added, and
/// the rules detector and its existing fallback routes are unchanged.
pub struct QuoteContextDetector {
    rules: RuleSentenceDetector,
    sat: SatAnnotator,
}

impl QuoteContextDetector {
    /// Explicitly selects a model and a Japanese or Chinese language tag.
    /// Model load or inference errors are returned, not silently replaced
    /// with a rules-only result.
    pub fn open(tag: &str, bundle: &Path, options: &SatOptions) -> CoreResult<Self> {
        let rules = RuleSentenceDetector::new(tag);
        match rules.splitter.language().language.map(|language| language.code) {
            Some("ja" | "zh") => Ok(Self { rules, sat: SatAnnotator::open(bundle, options)? }),
            _ => Err(CoreError::new(INVALID_ARGUMENT, "quote context requires a Japanese or Chinese language tag")),
        }
    }
}

/// The opener of a closing quote this mode reads: corner brackets and
/// curly quotes, for both languages. Title marks and fullwidth straight
/// quotes are left to the rules.
fn opener(c: char) -> Option<char> {
    match c {
        '」' => Some('「'),
        '』' => Some('『'),
        '”' => Some('“'),
        '’' => Some('‘'),
        _ => None,
    }
}

/// Is this sentence's trailing mark paired with an opener in the span?
/// Count same-kind nested pairs so an unmatched extra closer does not pass.
fn matched_close(text: &str, open: char, close: char) -> bool {
    let mut depth = 0;
    for ch in text.chars().rev() {
        if ch == close {
            depth += 1;
        } else if ch == open {
            depth -= 1;
            if depth == 0 {
                return true;
            }
        }
    }
    false
}

fn candidate(text: &str, left: Span, right: Span) -> Option<u32> {
    if left.end != right.start
        || !text[right.range()]
            .chars()
            .next()
            .is_some_and(|c| matches!(script(c), Script::Han | Script::Hiragana | Script::Katakana))
    {
        return None;
    }
    let quote = &text[left.range()];
    let close = quote.chars().next_back()?;
    let open = opener(close)?;
    let (term, ch) = quote.char_indices().rev().find(|&(_, c)| opener(c).is_none())?;
    (matches!(ch, '?' | '？' | '!' | '！') && matched_close(quote, open, close)).then_some(left.start + term as u32)
}

/// Retain a cut if SaT also placed one there, or could not score its
/// exact source endpoint. Leave all non-candidate rule cuts untouched.
fn revise(text: &str, rules: Vec<Span>, scored: &[u32], sat: &[Span]) -> Vec<Span> {
    let mut out: Vec<Span> = Vec::with_capacity(rules.len());
    let mut previous = None;
    for span in rules {
        let join = previous.and_then(|left| candidate(text, left, span)).is_some_and(|term| {
            if scored.binary_search(&span.start).is_err() {
                return false;
            }
            // Require that the terminal mark, closer, and following text
            // are in one SaT span. Abstain when it cut inside the closer.
            let index = sat.partition_point(|s| s.end <= span.start);
            sat.get(index).is_some_and(|s| s.start <= term && s.end > span.start)
        });
        if join {
            out.last_mut().expect("previous span was emitted").end = span.end;
        } else {
            out.push(span);
        }
        previous = Some(span);
    }
    out
}

impl Annotator for QuoteContextDetector {
    const ID: &'static str = "turbo-sentdetect:quote-context";
    const VERSION: &'static str = "1";
    type Reads = (View,);
    type Writes = (Sentences,);

    fn annotate(&self, (view,): Refs<'_, Self>) -> Result<(Sentences,), Error> {
        let text = view.text();
        let mut rules = Vec::new();
        self.rules.splitter.try_split(text, &mut rules)?;
        let spans = if rules.windows(2).any(|pair| candidate(text, pair[0], pair[1]).is_some()) {
            // Score the whole document, not separated rule spans. The
            // classifier needs tokens on both sides of a candidate.
            let (tokens, scores) = self.sat.scores(&[text]).remove(0)?;
            let mut sat = Vec::new();
            self.sat.sentences(text, &tokens, &scores, &mut sat);
            let mut scored: Vec<u32> = tokens
                .into_iter()
                .zip(&scores)
                .filter_map(|([start, end], score)| (start < end && score.is_finite()).then_some(end))
                .collect();
            scored.sort_unstable();
            scored.dedup();
            revise(text, rules, &scored, &sat)
        } else {
            rules
        };
        let mut out = Spans::with_capacity(view.id(), spans.len());
        for span in spans {
            out.push(span);
        }
        Ok((Sentences { spans: out },))
    }

    fn model(&self) -> Option<ModelRef> {
        self.sat.model()
    }

    fn execution(&self) -> Option<Execution> {
        self.sat.execution()
    }

    fn config_hash(&self) -> u64 {
        Fnv1a::new().u64(self.rules.config_hash()).u64(self.sat.config_hash()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spans(parts: &[&str]) -> Vec<Span> {
        let mut start = 0;
        parts
            .iter()
            .map(|p| {
                let end = start + p.len() as u32;
                let span = Span::new(start, end);
                start = end;
                span
            })
            .collect()
    }

    #[test]
    fn only_eligible_boundaries_with_scored_coordinates_are_changed() {
        let parts = ["彼女は「行く？」", "と聞いた。", "私はうなずいた。"];
        let text = parts.concat();
        let rules = spans(&parts);
        let joined = spans(&["彼女は「行く？」と聞いた。", "私はうなずいた。"]);
        assert_eq!(revise(&text, rules.clone(), &[rules[0].end], &joined), joined);
        assert_eq!(revise(&text, rules.clone(), &[], &joined), rules);
        assert_eq!(revise(&text, rules.clone(), &[rules[0].end], &rules), rules);
        let inside_closer = spans(&["彼女は「行く？", "」と聞いた。", "私はうなずいた。"]);
        assert_eq!(revise(&text, rules.clone(), &[rules[0].end], &inside_closer), rules);
    }

    #[test]
    fn candidate_requires_a_paired_quote_and_an_adjacent_cjk_letter() {
        for (left, right, expected) in [
            ("「『行く？』」", "と聞いた。", true),
            ("“你要去吗？”", "是她问我的问题。", true),
            ("“你要去吗？”", " 我回答。", false),
            ("“你要去吗？”", "“好。”", false),
            ("行く？」", "と聞いた。", false),
            ("『坊っちゃん』", "を読んだ。", false),
            ("「行く？」", "Next.", false),
            // The quote's own script does not matter; the text after it does.
            ("彼は“Really?”", "と言った。", true),
            // Title marks are not quotes this mode reads.
            ("《你要去吗？》", "是一首歌。", false),
            ("〈行く？〉", "を読んだ。", false),
        ] {
            let text = [left, right].concat();
            let spans = spans(&[left, right]);
            assert_eq!(candidate(&text, spans[0], spans[1]).is_some(), expected, "{text:?}");
        }
    }
}
