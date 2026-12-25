//! Shared, one-pass projection for checking a corpus and training a V1 head.
use super::{Document, Error, Result, SentenceCorpus};
use turbo_tokenize::sentence_input::source_boundary_spans;

// Keep diagnostics bounded even for long unbroken words. Escape control
// characters and never move an invalid byte offset to a nearby character.
fn context(text: &str, byte: u32) -> String {
    const SIDE: usize = 24;
    let Some((left, right)) = text.split_at_checked(byte as usize) else {
        return "invalid UTF-8 offset".into();
    };
    let start = left.char_indices().rev().nth(SIDE - 1).map_or(0, |(i, _)| i);
    let end = right.char_indices().nth(SIDE).map_or(right.len(), |(i, _)| i);
    format!("{:?} | {:?}", &left[start..], &right[..end])
}

impl Document {
    /// Project unchanged gold onto V1 units. An inexact document cannot be
    /// used for training, even if some of its sentences project exactly.
    pub fn into_source_boundary_v1(mut self) -> Result<Self> {
        let mut first = None;
        self.project(|detail| {
            first.get_or_insert(Error(detail));
        });
        first.map_or(Ok(self), Err)
    }

    fn project(&mut self, mut report: impl FnMut(String)) {
        let words = source_boundary_spans(&self.text);
        let mut ranges = Vec::with_capacity(self.sentences.len());
        let mut at = 0;
        let mut shared_error = false;
        let mut exact = true;
        for (i, span) in self.sentences.iter().enumerate() {
            let number = i + 1;
            let start = at;
            while at < words.len() && words[at].end <= span.end {
                at += 1;
            }
            // A unit crossing the edge belongs to neither sentence exactly.
            // Keep it at the cursor until its end, so a later edge inside
            // that same unit is also checked. Report a shared edge once.
            if !shared_error && words.get(start).is_none_or(|w| w.start != span.start) {
                report(format!("sentence {number} start at byte {}: {}", span.start, context(&self.text, span.start)));
                exact = false;
            }
            let bad_end = start == at || words[at - 1].end != span.end;
            shared_error = bad_end && self.sentences.get(i + 1).is_some_and(|next| next.start == span.end);
            if bad_end {
                let other = if shared_error { format!(" / sentence {} start", number + 1) } else { String::new() };
                report(format!("sentence {number} end{other} at byte {}: {}", span.end, context(&self.text, span.end)));
                exact = false;
            }
            ranges.push(start..at);
        }
        if at != words.len() {
            // A final unit straddling the last edge was already reported.
            let last = self.sentences.last().map_or(0, |s| s.end);
            if let Some(extra) = words[at..].iter().find(|w| w.start >= last) {
                report(format!(
                    "source unit outside gold after {} sentences at byte {}: {}",
                    self.sentences.len(),
                    extra.start,
                    context(&self.text, extra.start)
                ));
            }
            return;
        }
        if exact {
            self.words = words.iter().map(|s| self.text[s.range()].to_owned()).collect();
            self.word_spans = words;
            self.sentence_words = ranges;
        }
    }
}

impl SentenceCorpus {
    /// Visit all splits even on refusal. Stream one bounded message per
    /// unsupported edge and never return a partially projected corpus.
    pub fn into_source_boundary_v1(mut self, mut report: impl FnMut(&str)) -> Result<Self> {
        let mut count = 0usize;
        for (split, docs) in [("train", &mut self.train), ("dev", &mut self.dev), ("test", &mut self.test)] {
            for (i, doc) in docs.iter_mut().enumerate() {
                doc.project(|detail| {
                    count += 1;
                    report(&format!("{split} document {} {detail}", i + 1));
                });
            }
        }
        if count != 0 {
            let noun = if count == 1 { "edge" } else { "edges" };
            return Err(Error(format!("source boundary V1: {count} unsupported {noun}, corpus refused")));
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use turbo_analysis::Span;

    #[test]
    fn isolated_start_end_and_uncovered_units_are_not_silently_accepted() {
        for (span, detail) in [
            (Span::new(2, 9), "sentence 1 start at byte 2"),
            (Span::new(0, 7), "sentence 1 end at byte 7"),
            (Span::new(0, 5), "outside gold"),
            (Span::new(0, 1), "invalid UTF-8 offset"),
            (Span::new(0, 10), "invalid UTF-8 offset"),
        ] {
            let document = Document {
                text: "Élan fin".into(),
                words: vec![],
                word_spans: vec![],
                sentences: vec![span],
                sentence_words: vec![],
            };
            let error = document.into_source_boundary_v1().unwrap_err();
            assert!(error.0.contains(detail), "{error}");
        }
    }
}
