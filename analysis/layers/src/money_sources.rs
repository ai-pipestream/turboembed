//! What decided the currency of each amount of a document.

use turbo_analysis::{Document, Error};
use turbo_analysis::{Ix, Layer, ProjectableLayer, Span, Spans, TextSpans, ViewId};

use crate::RegionCode;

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
    /// names Australia in two sentences and no other country with a dollar.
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

/// Why nothing decides the currency of an amount with a sign or a word of
/// several ([`CurrencySource::Default`]). Each such amount has one. Where more
/// than one is true, what the amount itself shows goes before what the text
/// does.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Undecided {
    /// The words of the amount say another money than the text or the caller
    /// does, or one that is not read (`$500 pesos`, `$20 euros`), or can say a
    /// currency and do not for sure (`$5 million US players`).
    Words,
    /// It is an amount again that the text has in another currency (`C$50
    /// million ($38 million)`, `€50 million ($65 million)`), or the text has
    /// such a pair of two dollars, and so writes both its currency and the bare
    /// sign.
    SaidTwice,
    /// The text has the credit of an international news agency
    /// ([`CountryEvidence::international_agency`](crate::CountryEvidence)).
    Agency,
    /// Its dateline is one for readers in another country
    /// ([`CountryEvidence::foreign_dateline`](crate::CountryEvidence)).
    ForeignDateline,
    /// The home country that the caller gave has no currency with this sign.
    HomeCountry,
    /// No amount with this sign says its currency. `€5` says nothing of a `$`.
    NoneWritten,
    /// Those that do say more than one. An amount in words (`100 million
    /// Canadian dollars`) counts, and has no row. One that is not sure (`$5
    /// million US players`) counts too.
    WrittenDisagree,
    /// They say US dollars only. A text that writes `US$` has another `$`.
    OnlyUsDollars,
    /// An amount with the bare sign comes before the first that says its
    /// currency.
    BareFirst,
    /// The text names or has a sign of this country, which has another currency
    /// with the sign.
    OtherCountry(RegionCode),
    /// The text names the country of the written currency in less than two
    /// sentences, or another one as often.
    Places,
    /// The text or the caller can say a currency, by evidence weaker than the
    /// least source that was asked for. That evidence was not looked at, so a
    /// lower one can still leave the amount undecided, for another reason. It
    /// is the reason too, whatever the least source, where the other amounts
    /// agree on a currency and the document has no
    /// [`CountryEvidence`](crate::CountryEvidence) to look at.
    LeastSource,
}

impl Undecided {
    /// The name, in lower case.
    pub fn name(self) -> &'static str {
        match self {
            Undecided::Words => "words",
            Undecided::SaidTwice => "said-twice",
            Undecided::Agency => "agency",
            Undecided::ForeignDateline => "foreign-dateline",
            Undecided::HomeCountry => "home-country",
            Undecided::NoneWritten => "none-written",
            Undecided::WrittenDisagree => "written-disagree",
            Undecided::OnlyUsDollars => "only-us-dollars",
            Undecided::BareFirst => "bare-first",
            Undecided::OtherCountry(_) => "other-country",
            Undecided::Places => "places",
            Undecided::LeastSource => "least-source",
        }
    }

    /// The country of [`Undecided::OtherCountry`].
    pub fn country(self) -> Option<RegionCode> {
        if let Undecided::OtherCountry(country) = self { Some(country) } else { None }
    }

    /// The one with this [`name`](Undecided::name), and with a country for
    /// [`Undecided::OtherCountry`] and none for the others.
    pub fn parse(name: &str, country: Option<RegionCode>) -> Option<Undecided> {
        if let Some(country) = country {
            return Some(Undecided::OtherCountry(country)).filter(|why| why.name() == name);
        }
        let all = [
            Undecided::Words,
            Undecided::SaidTwice,
            Undecided::Agency,
            Undecided::ForeignDateline,
            Undecided::HomeCountry,
            Undecided::NoneWritten,
            Undecided::WrittenDisagree,
            Undecided::OnlyUsDollars,
            Undecided::BareFirst,
            Undecided::Places,
            Undecided::LeastSource,
        ];
        all.into_iter().find(|why| why.name() == name)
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
    /// For [`CurrencySource::Default`] why nothing decides it, and `None` for
    /// the others.
    pub undecided: Vec<Option<Undecided>>,
    /// The weakest evidence that could decide a currency here.
    pub least: CurrencySource,
}

impl MoneySources {
    /// No amounts, over `view`, whose currencies evidence down to `least`
    /// decides.
    pub fn new(view: ViewId, least: CurrencySource) -> MoneySources {
        MoneySources {
            spans: Spans::new(view),
            source: Vec::new(),
            confidence: Vec::new(),
            mentions: Vec::new(),
            undecided: Vec::new(),
            least,
        }
    }

    /// Appends the row of the amount on `span`, whose currency `source`
    /// decides.
    pub fn push(&mut self, span: Span, source: CurrencySource, confidence: f64, mentions: u32) {
        self.spans.push(span);
        self.source.push(source);
        self.confidence.push(confidence);
        self.mentions.push(mentions);
        self.undecided.push(None);
    }

    /// Appends the row of the amount on `span`, whose currency nothing decides.
    pub fn push_undecided(&mut self, span: Span, why: Undecided) {
        self.push(span, CurrencySource::Default, 0.0, 0);
        self.undecided.pop();
        self.undecided.push(Some(why));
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
        let columns = [self.source.len(), self.confidence.len(), self.mentions.len(), self.undecided.len()];
        if columns.iter().any(|&len| len != n) {
            return Err("a source, a confidence, a count and a reason for every amount".into());
        }
        self.spans.check(Self::OVERLAP)?;
        for (i, (&source, &confidence)) in self.source.iter().zip(&self.confidence).enumerate() {
            if !(0.0..=1.0).contains(&confidence) {
                return Err(format!("amount {i} has the confidence {confidence} outside [0, 1]"));
            }
            if (source == CurrencySource::Vote) != (self.mentions[i] > 0) {
                return Err(format!("amount {i} has {} mentions and the source {}", self.mentions[i], source.name()));
            }
            if (source == CurrencySource::Default) != self.undecided[i].is_some() {
                return Err(format!("amount {i} has the source {} and the wrong reason", source.name()));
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
        let mut sources = MoneySources::new(ViewId::SOURCE, CurrencySource::Vote);
        sources.push(Span::new(3, 7), CurrencySource::Written, 1.0, 0);
        sources.push(Span::new(9, 12), CurrencySource::Vote, 0.95, 4);
        sources.push_undecided(Span::new(13, 15), Undecided::Agency);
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
        assert_eq!(MoneySources::new(ViewId::SOURCE, CurrencySource::Vote).on(Span::new(0, 1)), None);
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
        assert!(refused(|s| s.undecided.truncate(1)).contains("every amount"));
        assert!(refused(|s| s.undecided[2] = None).contains("wrong reason"));
        assert!(refused(|s| s.undecided[0] = Some(Undecided::Words)).contains("wrong reason"));
    }

    #[test]
    fn a_reason_has_a_name_and_one_a_country() {
        let us = RegionCode::parse("US").ok();
        for name in [
            "words",
            "said-twice",
            "agency",
            "foreign-dateline",
            "home-country",
            "none-written",
            "written-disagree",
            "only-us-dollars",
            "bare-first",
            "places",
            "least-source",
        ] {
            let why = Undecided::parse(name, None).unwrap();
            assert_eq!((why.name(), why.country(), Undecided::parse(name, us)), (name, None, None));
        }
        let other = Undecided::parse("other-country", us).unwrap();
        assert_eq!(
            (other.name(), other.country(), Undecided::parse("other-country", None)),
            ("other-country", us, None)
        );
    }
}
