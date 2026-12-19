//! The maxent sentence detector: `SentenceDetectorME.sentPosDetect`.

use std::cell::RefCell;
use std::sync::Arc;

use turbo_analysis::{Annotator, Error, ModelRef, Refs, Span, Spans, View};
use turbo_analysis_layers::{Confidence, Sentences};
use turbo_maxent::best_outcome;
use turbo_unicode::category::general_category;
use turbo_unicode::java::code_point as java;
use turbo_unicode::sentence_break::sentence_break;
use turbo_unicode::{GeneralCategory, SentenceBreak};

use crate::context::{Limits, Lookup, SdContext, Walks};
use crate::eos::{Position, language_base};
use crate::features::Features;
use crate::inventory::{AbbreviationInventories, AbbreviationInventory, Verdict};
use crate::me::model::SentenceModel;
use crate::retain::{RETAINED, release};
use crate::scan::{decode, find_whitespace, skip_whitespace, trim};
use crate::{WHITESPACE_HASH, check_len, fold_hash};

fn ascii_terminator(cp: u32) -> bool {
    cp == u32::from(b'!') || cp == u32::from(b'?')
}

fn unicode_terminator(cp: u32) -> bool {
    cp >= 0x80 && sentence_break(cp) == SentenceBreak::STerm
}

/// Whether the apostrophe at byte `at` sits inside a word, as in `don't`,
/// and so opens and closes no quotation.
fn is_word_apostrophe(text: &str, at: usize) -> bool {
    let before = text[..at].chars().next_back();
    let after = text[at + 1..].chars().next();
    before.is_some_and(char::is_alphanumeric) && after.is_some_and(char::is_alphanumeric)
}

/// Advances the ASCII quotation state over `text[from..to]`: each `"` and
/// each `'` outside a word alternates between opening and closing, so a
/// set flag means the next such mark closes a quotation already open.
fn advance_quote_state(text: &str, from: usize, to: usize, double_open: &mut bool, single_open: &mut bool) {
    for (off, c) in text[from..to].char_indices() {
        match c {
            '"' => *double_open = !*double_open,
            '\'' if !is_word_apostrophe(text, from + off) => *single_open = !*single_open,
            _ => {}
        }
    }
}

/// The end of the closing punctuation right after a direct terminator at
/// `after`: `Pe`/`Pf` marks, plus an ASCII quote that closes a quotation
/// the quote state has open. An opening ASCII quote and an apostrophe
/// inside a word stay with the sentence that follows.
fn direct_boundary_end(
    text: &str,
    after: usize,
    quote_scan: &mut usize,
    double_open: &mut bool,
    single_open: &mut bool,
) -> usize {
    advance_quote_state(text, *quote_scan, after, double_open, single_open);
    let mut end = after;
    for c in text[after..].chars() {
        let closes = match c {
            '"' if *double_open => {
                *double_open = false;
                true
            }
            '\'' if *single_open && !is_word_apostrophe(text, end) => {
                *single_open = false;
                true
            }
            _ => matches!(general_category(c), GeneralCategory::Pe | GeneralCategory::Pf),
        };
        if !closes {
            break;
        }
        end += c.len_utf8();
    }
    *quote_scan = end;
    end
}

/// What became of a candidate the model was asked about.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Decision {
    /// The model's best outcome is a split, and it was taken.
    Split,
    /// The model's best outcome is not a split.
    NoSplit,
    /// The model said split, and the abbreviation dictionary or the
    /// abbreviation inventory refused it.
    Vetoed,
}

/// One candidate the model was asked about, as the detector saw it.
#[derive(Copy, Clone, Debug)]
pub struct Candidate<'a> {
    /// The end character's position.
    pub at: Position,
    /// The context's features.
    pub features: &'a Features,
    /// The probability of each outcome, in the model's outcome order.
    pub probs: &'a [f64],
    pub decision: Decision,
}

/// Buffers one detection works in, kept between calls so that detecting
/// many texts allocates only while they grow.
#[derive(Clone, Debug, Default)]
pub struct Scratch {
    enders: Vec<Position>,
    features: Features,
    probs: Vec<f64>,
    lookup: Lookup,
    window: Vec<u16>,
    /// The accepted sentence starts, as byte offsets, and their
    /// probabilities.
    starts: Vec<u32>,
    start_probs: Vec<f64>,
}

impl Scratch {
    pub fn new() -> Scratch {
        Scratch::default()
    }

    fn release_large(&mut self) {
        release(&mut self.enders);
        self.features.release_large(RETAINED);
        release(&mut self.probs);
        self.lookup.release_large(RETAINED);
        release(&mut self.window);
        release(&mut self.starts);
        release(&mut self.start_probs);
    }

    #[cfg(test)]
    fn largest_capacity(&self) -> usize {
        [
            self.enders.capacity(),
            self.features.largest_capacity(),
            self.probs.capacity(),
            self.lookup.largest_capacity(),
            self.window.capacity(),
            self.starts.capacity(),
            self.start_probs.capacity(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }
}

/// Splits a view into sentences with a maxent model, writing `Sentences`
/// and a probability per sentence.
#[derive(Clone, Debug)]
pub struct SentenceDetector {
    model: Arc<SentenceModel>,
    /// Consulted when the model says split; the bundled inventory of the
    /// model's language by default.
    inventory: AbbreviationInventory,
    legacy_boundaries: bool,
}

impl SentenceDetector {
    /// The detector of a model with the bundled abbreviation inventory of
    /// the model's language ([`AbbreviationInventories::for_language`]):
    /// every class for English, none for a language without one.
    pub fn new(model: impl Into<Arc<SentenceModel>>) -> SentenceDetector {
        let model = model.into();
        let inventory = AbbreviationInventories::for_language(model.language());
        SentenceDetector { model, inventory, legacy_boundaries: false }
    }

    /// Uses the legacy boundary behavior and no bundled abbreviation inventory.
    /// Explicit model punctuation is unchanged in either mode.
    pub fn with_jvm_parity(self) -> SentenceDetector {
        SentenceDetector { inventory: AbbreviationInventory::EMPTY, legacy_boundaries: true, ..self }
    }

    /// Whether the legacy boundary policy is enabled without an inventory.
    pub fn is_jvm_parity(&self) -> bool {
        self.legacy_boundaries && self.inventory.is_unset()
    }

    /// The same detector with an abbreviation inventory. Where the model
    /// says split, a [`Verdict::Suppress`] refuses the split, a
    /// [`Verdict::Allow`] takes it whatever the model's dictionary says,
    /// and [`Verdict::Neutral`] leaves the dictionary to decide. The
    /// features are the model's own, so the probabilities do not change.
    pub fn with_abbreviations(self, inventory: AbbreviationInventory) -> SentenceDetector {
        SentenceDetector { inventory, ..self }
    }

    /// The abbreviation inventory it consults.
    pub fn abbreviations(&self) -> &AbbreviationInventory {
        &self.inventory
    }

    /// The model it runs.
    pub fn sentence_model(&self) -> &SentenceModel {
        &self.model
    }

    /// Appends to `out` every sentence of `text` with its probability, in
    /// text order, as `sentPosDetect` and `probs` give them.
    ///
    /// # Panics
    ///
    /// When `text` is longer than `u32::MAX` bytes.
    pub fn detect(&self, text: &str, out: &mut Vec<(Span, f64)>) {
        with_scratch(|scratch| self.detect_with(text, scratch, out));
    }

    /// [`detect`](Self::detect) with buffers kept by the caller.
    pub fn detect_with(&self, text: &str, scratch: &mut Scratch, out: &mut Vec<(Span, f64)>) {
        self.run(text, scratch, out, self.model.limits(), |_| {});
    }

    /// [`detect_with`](Self::detect_with), calling `trace` with every
    /// candidate the model is asked about: its features, the model's
    /// probabilities and the decision.
    ///
    /// The features are all those the Java builds. `detect_with` leaves
    /// out a word feature longer than every predicate of the model, which
    /// cannot change the probabilities; this does not, so on a long text
    /// without whitespace, where the words around each candidate reach to
    /// the ends of the text, it takes time quadratic in the text length.
    pub fn detect_traced(
        &self,
        text: &str,
        scratch: &mut Scratch,
        out: &mut Vec<(Span, f64)>,
        trace: impl FnMut(Candidate<'_>),
    ) {
        self.run(text, scratch, out, Limits::NONE, trace);
    }

    fn run(
        &self,
        text: &str,
        scratch: &mut Scratch,
        out: &mut Vec<(Span, f64)>,
        limits: Limits,
        mut trace: impl FnMut(Candidate<'_>),
    ) {
        let model = &*self.model;
        let maxent = model.maxent();
        let ctx = SdContext::new(model.eos(), model.abbreviations(), limits);
        let Scratch { enders, features, probs, lookup, window, starts, start_probs } = scratch;
        let scanned = model.eos().positions(text, enders);
        let mut walks = Walks::new();
        probs.resize(maxent.num_outcomes(), 0.0);
        starts.clear();
        start_probs.clear();
        let bytes = text.as_bytes();
        let language = language_base(model.language());
        let unspaced_ascii = ["ja", "jpn", "ar", "ara"].iter().any(|tag| language.eq_ignore_ascii_case(tag));
        // The first whitespace at or after `ws_from` is at `ws_at` (the text
        // length when there is none), kept so that a text without
        // whitespace is not searched to its end at every split.
        let (mut ws_from, mut ws_at) = (usize::MAX, 0);
        // The ASCII quotation state up to `quote_scan`, advanced in step
        // with the candidates so a direct split can tell a closing ASCII
        // quote from an opening one.
        let (mut quote_scan, mut double_open, mut single_open) = (0, false, false);

        // The start of the current segment, just after the last split.
        let mut index = Position::default();
        for i in 0..enders.len() {
            let cint = enders[i];
            let (cp, width) = decode(bytes, cint.byte as usize);
            let after = cint.byte as usize + width;
            let direct =
                !self.legacy_boundaries && (unicode_terminator(cp) || (unspaced_ascii && ascii_terminator(cp)));
            if let Some(next) = enders.get(i + 1) {
                if direct {
                    // Treat an adjacent punctuation run as one candidate at its end.
                    if next.byte as usize == after {
                        let following = decode(bytes, after).0;
                        if ascii_terminator(following) || unicode_terminator(following) {
                            continue;
                        }
                    }
                } else {
                    // Keep the existing abbreviation/token grouping for weak marks.
                    let through = next.byte as usize + decode(bytes, next.byte as usize).1;
                    if find_whitespace(text, after, through) == through {
                        let upper = after < bytes.len() && {
                            let cp = decode(bytes, after).0;
                            cp < 0x1_0000 && java::is_upper_case(cp)
                        };
                        if !upper {
                            continue;
                        }
                    }
                }
            }
            // A candidate before the last sentence start is not asked
            // about: with `useTokenEnd`, a split puts the rest of its token
            // in the sentence it ends ("hard.Bekannt." after a split at
            // "hard."), and the end characters there are passed over.
            if starts.last().is_some_and(|&s| cint.byte < s) {
                continue;
            }

            ctx.context(scanned, cint, &mut walks, features, lookup);
            maxent.eval_features(features.iter(), probs);
            let best = best_outcome(probs);
            let decision = if best != model.split_outcome() {
                Decision::NoSplit
            } else {
                match self.inventory.judge(text, cint.byte as usize) {
                    Verdict::Suppress => Decision::Vetoed,
                    Verdict::Allow => Decision::Split,
                    Verdict::Neutral
                        if model
                            .abbreviation_index()
                            .is_some_and(|a| !a.allows_break(scanned, index, cint, window)) =>
                    {
                        Decision::Vetoed
                    }
                    Verdict::Neutral => Decision::Split,
                }
            };
            trace(Candidate { at: cint, features, probs, decision });
            if decision != Decision::Split {
                continue;
            }
            if index.unit != cint.unit {
                let from = if direct {
                    // Keep closing punctuation with the sentence. Do not consume an opening quote.
                    direct_boundary_end(text, after, &mut quote_scan, &mut double_open, &mut single_open)
                } else if model.use_token_end() {
                    if !(ws_from <= after && after <= ws_at) {
                        ws_from = after;
                        ws_at = find_whitespace(text, after, text.len());
                    }
                    ws_at
                } else {
                    after
                };
                starts.push(skip_whitespace(text, from, text.len()) as u32);
                start_probs.push(probs[best]);
            }
            index = Position { byte: after as u32, unit: cint.unit + 1 };
        }

        // mapPositionsToSpans: each sentence runs from the previous start
        // to the next, trimmed of White_Space; one that trims to nothing is
        // dropped with its probability. The text after the last start is a
        // last sentence with probability 1.
        let mut push = |start: usize, end: usize, p: f64| {
            if let Some((s, e)) = trim(text, start, end) {
                out.push((Span::new(s as u32, e as u32), p));
            }
        };
        let mut sentence_start = 0;
        for (&s, &p) in starts.iter().zip(start_probs.iter()) {
            push(sentence_start, s as usize, p);
            sentence_start = s as usize;
        }
        if starts.last().is_none_or(|&s| s as usize != text.len()) {
            push(sentence_start, text.len(), 1.0);
        }
    }
}

thread_local! {
    /// The buffers of the annotator, one set per thread, so that a
    /// pipeline running many documents allocates only while they grow.
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::new());
}

/// Runs `f` with this thread's buffers, or with fresh ones when they are
/// already in use further up the stack, then releases any buffer that grew
/// past [`RETAINED`].
pub(crate) fn with_scratch<R>(f: impl FnOnce(&mut Scratch) -> R) -> R {
    SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut scratch) => {
            let r = f(&mut scratch);
            scratch.release_large();
            r
        }
        Err(_) => f(&mut Scratch::new()),
    })
}

#[cfg(test)]
fn retained_capacity() -> usize {
    SCRATCH.with_borrow(|s| s.largest_capacity())
}

impl Annotator for SentenceDetector {
    const ID: &'static str = "turbo-sentdetect:maxent";
    type Reads = (View,);
    type Writes = (Sentences, Confidence<Sentences>);

    fn annotate(&self, (view,): Refs<'_, Self>) -> Result<(Sentences, Confidence<Sentences>), Error> {
        let text = view.text();
        check_len(Self::ID, text)?;
        let mut found = Vec::new();
        with_scratch(|scratch| self.detect_with(text, scratch, &mut found));
        let mut spans = Spans::with_capacity(view.id(), found.len());
        let confidence = found.iter().map(|&(s, p)| {
            spans.push(s);
            p
        });
        let confidence = Confidence::new(confidence.collect());
        Ok((Sentences { spans }, confidence))
    }

    fn model(&self) -> Option<ModelRef> {
        Some(self.model.model_ref().clone())
    }

    fn requires(&self) -> &[turbo_analysis::KeyId] {
        const REQUIRES: &[turbo_analysis::KeyId] = &[turbo_analysis::Key::<View>::DEFAULT.id()];
        REQUIRES
    }

    fn produces(&self) -> &[turbo_analysis::KeyId] {
        const PRODUCES: &[turbo_analysis::KeyId] = &[
            turbo_analysis::Key::<Sentences>::DEFAULT.id(),
            turbo_analysis::Key::<Confidence<Sentences>>::DEFAULT.id(),
        ];
        PRODUCES
    }

    /// The whitespace and boundary policy, plus the abbreviation inventory when present.
    fn config_hash(&self) -> u64 {
        let h = if self.legacy_boundaries { WHITESPACE_HASH } else { fold_hash(WHITESPACE_HASH, 1) };
        if self.inventory.is_unset() { h } else { fold_hash(h, self.inventory.config_hash()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use turbo_analysis::Document;

    #[test]
    fn maxent_scores_unspaced_unicode_sentence_ends() {
        for (language, punctuation, text, sentences) in [
            ("ja", "。！？!?", "🙂京都です。大阪です。", ["🙂京都です。", "大阪です。"]),
            ("jpn", "。！？!?", "京都です？！大阪です。", ["京都です？！", "大阪です。"]),
            ("ja", "。！？!?」", "「京都です。」大阪です。", ["「京都です。」", "大阪です。"]),
            ("ja", "。！？!?」", "京都です。「大阪です。」", ["京都です。", "「大阪です。」"]),
            ("ja", "。！？!?", "京都です!大阪です。", ["京都です!", "大阪です。"]),
            ("ar", ".!?؟۔", "هل وصلت؟نعم.", ["هل وصلت؟", "نعم."]),
            ("ara", ".!?؟۔", "هل وصلت؟ نعم.", ["هل وصلت؟", "نعم."]),
        ] {
            let detector = SentenceDetector::new(SentenceModel::test_model_with(language, punctuation));
            let mut found = Vec::new();
            detector.detect(text, &mut found);
            let found: Vec<_> = found.iter().map(|(s, _)| &text[s.start as usize..s.end as usize]).collect();
            assert_eq!(found, sentences, "{language}: {text}");
        }
    }

    #[test]
    fn ascii_closing_quotes_stay_with_the_sentence_they_close() {
        for (language, punctuation, text, spans) in [
            ("ja", "。！？!?", "\"京都です。\"大阪です。", vec![Span::new(0, 17), Span::new(17, 32)]),
            ("ja", "。！？!?", "'京都です。'大阪です。", vec![Span::new(0, 17), Span::new(17, 32)]),
            ("ja", "。！？!?", "京都です。\"大阪です。\"", vec![Span::new(0, 15), Span::new(15, 32)]),
            ("ar", ".!?؟۔", "\"هل وصلت؟\"نعم.", vec![Span::new(0, 17), Span::new(17, 24)]),
            ("ar", ".!?؟۔", "'هل وصلت؟'نعم.", vec![Span::new(0, 17), Span::new(17, 24)]),
            ("ar", ".!?؟۔", "هل وصلت؟\"نعم؟\"", vec![Span::new(0, 15), Span::new(15, 25)]),
            (
                "ja",
                "。！？!?",
                "don't stop。'大阪です。'次です。",
                vec![Span::new(0, 13), Span::new(13, 30), Span::new(30, 42)],
            ),
        ] {
            let detector = SentenceDetector::new(SentenceModel::test_model_with(language, punctuation));
            let mut found = Vec::new();
            detector.detect(text, &mut found);
            let got: Vec<Span> = found.iter().map(|&(s, _)| s).collect();
            assert_eq!(got, spans, "{language}: {text}");
        }
    }

    #[test]
    fn dotted_abbreviations_still_group_before_model_scoring() {
        let detector = SentenceDetector::new(SentenceModel::test_model_with("de", ".!?"));
        let mut seen = Vec::new();
        detector.detect_traced("Das ist z.b. gut.", &mut Scratch::new(), &mut Vec::new(), |c| seen.push(c.at.byte));
        assert_eq!(seen, [11, 16]);
    }

    #[test]
    fn a_large_document_does_not_pin_its_buffers_to_the_thread() {
        let text = "One sentence here. ".repeat(70_000);
        let detector = SentenceDetector::new(SentenceModel::test_model()).with_jvm_parity();
        let (got, kept) = std::thread::scope(|s| {
            s.spawn(|| {
                let doc = Document::new(text.as_str());
                let view = doc.get::<View>().unwrap();
                let (sentences, _) = detector.annotate((view,)).unwrap();
                (sentences.spans.len(), retained_capacity())
            })
            .join()
            .unwrap()
        });
        assert_eq!(got, 70_000);
        assert!(kept <= RETAINED, "the thread kept a buffer of {kept} elements");
    }

    #[test]
    fn a_detection_nested_in_another_uses_its_own_buffers() {
        let detector = SentenceDetector::new(SentenceModel::test_model()).with_jvm_parity();
        let (mut outer, mut inner) = (Vec::new(), Vec::new());
        with_scratch(|scratch| {
            detector.detect("Inner one. Inner two.", &mut inner);
            let doc = Document::new("Annotated one. Annotated two.");
            let view = doc.get::<View>().unwrap();
            let (sentences, _) = detector.annotate((view,)).unwrap();
            assert_eq!(sentences.spans.len(), 2);
            detector.detect_with("Outer one. Outer two.", scratch, &mut outer);
        });
        assert_eq!(inner.iter().map(|&(s, _)| s).collect::<Vec<_>>(), [Span::new(0, 10), Span::new(11, 21)]);
        assert_eq!(outer.iter().map(|&(s, _)| s).collect::<Vec<_>>(), [Span::new(0, 10), Span::new(11, 21)]);
    }
}
