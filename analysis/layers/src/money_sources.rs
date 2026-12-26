//! What decided the currency of each amount of a document.

use turbo_analysis::{Document, Error};
use turbo_analysis::{Ix, Layer, ProjectableLayer, Span, Spans, TextSpans, ViewId};

/// What decided the currency of an amount, the strongest first, so that a
/// weaker one is the greater in order.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CurrencySource {
    /// The amount itself: a code (`50 AUD`), a sign or a word of one
    /// currency (`50 €`, `50 euros`), or a sign with its country (`A$50`).
    Written,
    /// The home country of the text, which the caller gave.
    Given,
    /// Another amount of the document that says its currency, where the names
    /// of the text agree: `A$50` once, and `$20` behind it, in a text that
    /// names Australia twice and no other country with a dollar.
    Document,
    /// The place in the dateline the text starts with (`SYDNEY, Jan 27 -`).
    /// A guess: it is where a story was filed, and not whose money the story
    /// counts in.
    Dateline,
    /// The countries the text names. A guess: a text names countries that
    /// are not its own.
    Vote,
    /// None of these. A sign or a word of several currencies is read as the
    /// best known of them, `$50` and `50 dollars` as US dollars.
    Default,
}

impl CurrencySource {
    /// All of them, the strongest first.
    pub const ALL: [CurrencySource; 6] = [
        CurrencySource::Written,
        CurrencySource::Given,
        CurrencySource::Document,
        CurrencySource::Dateline,
        CurrencySource::Vote,
        CurrencySource::Default,
    ];

    /// The name, in lower case.
    pub fn name(self) -> &'static str {
        match self {
            CurrencySource::Written => "written",
            CurrencySource::Document => "document",
            CurrencySource::Given => "given",
            CurrencySource::Dateline => "dateline",
            CurrencySource::Vote => "vote",
            CurrencySource::Default => "default",
        }
    }

    /// The source with the name `name`.
    pub fn parse(name: &str) -> Option<CurrencySource> {
        CurrencySource::ALL.into_iter().find(|source| source.name() == name)
    }
}

/// What decided the currency of each amount of [`Money`](crate::Money): a
/// row for each of its rows, on the same span.
#[derive(Clone, Debug)]
pub struct MoneySources {
    pub spans: Spans<MoneySources>,
    pub source: Vec<CurrencySource>,
    /// How sure the currency is, from 0 to 1. For [`CurrencySource::Vote`]
    /// the share of the country in the vote. The others have a fixed number
    /// each that orders them and is not measured, 0 for
    /// [`CurrencySource::Default`].
    pub confidence: Vec<f64>,
    /// For [`CurrencySource::Vote`] how many names in the text spoke for the
    /// country, and 0 for the others.
    pub mentions: Vec<u32>,
}

impl MoneySources {
    /// No amounts, over `view`.
    pub fn new(view: ViewId) -> MoneySources {
        MoneySources { spans: Spans::new(view), source: Vec::new(), confidence: Vec::new(), mentions: Vec::new() }
    }

    /// Appends the row of the amount on `span`.
    pub fn push(&mut self, span: Span, source: CurrencySource, confidence: f64, mentions: u32) {
        self.spans.push(span);
        self.source.push(source);
        self.confidence.push(confidence);
        self.mentions.push(mentions);
    }

    /// The row of the amount on `span`.
    pub fn on(&self, span: Span) -> Option<Ix<MoneySources>> {
        let (mut low, mut high) = (0, self.spans.len() as u32);
        while low < high {
            let at = low + (high - low) / 2;
            if self.spans.get(Ix::new(at)) < span {
                low = at + 1;
            } else {
                high = at;
            }
        }
        let at = Ix::new(low);
        (at.get() < self.spans.len() && self.spans.get(at) == span).then_some(at)
    }
}

impl Layer for MoneySources {
    const ID: &'static str = "turbo:money-sources";

    fn len(&self) -> usize {
        self.spans.len()
    }

    fn text_spans(&self) -> Option<TextSpans<'_>> {
        Some(self.spans.text_spans())
    }

    fn check(&self) -> Result<(), String> {
        let n = self.spans.len();
        if [self.source.len(), self.confidence.len(), self.mentions.len()].iter().any(|&len| len != n) {
            return Err("a source, a confidence and a count for every amount".into());
        }
        self.spans.check(Self::OVERLAP)?;
        for (i, (&source, &confidence)) in self.source.iter().zip(&self.confidence).enumerate() {
            if !(0.0..=1.0).contains(&confidence) {
                return Err(format!("amount {i} has the confidence {confidence} outside [0, 1]"));
            }
            if (source == CurrencySource::Vote) != (self.mentions[i] > 0) {
                return Err(format!("amount {i} has {} mentions and the source {}", self.mentions[i], source.name()));
            }
        }
        Ok(())
    }
}

impl ProjectableLayer for MoneySources {
    fn project_view(&self, doc: &Document, to: ViewId) -> Result<Self, Error> {
        Ok(MoneySources { spans: doc.project_spans_monotonic(&self.spans, to)?, ..self.clone() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled() -> MoneySources {
        let mut sources = MoneySources::new(ViewId::SOURCE);
        sources.push(Span::new(3, 7), CurrencySource::Written, 1.0, 0);
        sources.push(Span::new(9, 12), CurrencySource::Vote, 0.95, 4);
        sources
    }

    #[test]
    fn the_sources_are_in_order_and_have_names() {
        assert!(CurrencySource::ALL.is_sorted());
        for source in CurrencySource::ALL {
            assert_eq!(CurrencySource::parse(source.name()), Some(source));
        }
        assert_eq!(CurrencySource::parse("Vote"), None);
    }

    #[test]
    fn a_row_is_found_by_its_span() {
        let sources = filled();
        assert_eq!(sources.check(), Ok(()));
        assert_eq!(sources.on(Span::new(3, 7)), Some(Ix::new(0)));
        assert_eq!(sources.on(Span::new(9, 12)), Some(Ix::new(1)));
        for other in [Span::new(0, 1), Span::new(3, 6), Span::new(9, 13), Span::new(20, 21)] {
            assert_eq!(sources.on(other), None);
        }
        assert_eq!(MoneySources::new(ViewId::SOURCE).on(Span::new(0, 1)), None);
    }

    #[test]
    fn check_refuses_rows_that_do_not_hold_together() {
        let refused = |change: fn(&mut MoneySources)| {
            let mut sources = filled();
            change(&mut sources);
            sources.check().unwrap_err()
        };
        assert!(refused(|s| s.source.truncate(1)).contains("every amount"));
        assert!(refused(|s| s.mentions.truncate(1)).contains("every amount"));
        assert!(refused(|s| s.confidence[0] = 1.1).contains("outside [0, 1]"));
        assert!(refused(|s| s.confidence[0] = f64::NAN).contains("outside [0, 1]"));
        assert!(refused(|s| s.mentions[0] = 1).contains("mentions"));
        assert!(refused(|s| s.mentions[1] = 0).contains("mentions"));
    }
}
