//! The amounts of a document, the shared signs read by what the document and
//! the caller say of its country.

#[cfg(test)]
mod tests;

use turbo_analysis::{Annotator, Error, Ix, Refs, View};
use turbo_analysis_layers::{
    CountryEvidence, CountryVote, Currency, CurrencySource, Money, MoneySources, NumberNotation, RegionCode, Undecided,
};

use super::source::{Mark, Shown, currency_in, is_peso, marks, says_dollars, spoken_for};
use crate::money::MoneyExtractor;

/// How sure a currency is by what decided it, the vote aside, which has the
/// share of its country. Numbers that order the sources and are not
/// measured.
const WRITTEN: f64 = 1.0;
const GIVEN: f64 = 0.9;
const DOCUMENT: f64 = 0.8;
const DATELINE: f64 = 0.7;

/// How strong the vote for a country has to be to decide a currency.
///
/// The default is four names, two of them different, with nine tenths of the
/// vote. Of 134 American texts with a bare `$` (43 news stories of MASC and
/// 91 texts of the English Web Treebank) it reads none wrong, and right
/// the one about Canadian birth certificates. With three quarters of the vote one is
/// wrong, and with one name and nine tenths three are. It is no proof: a
/// story from Washington with `Taiwan` three times and `Taiwanese` once
/// passes it, and only its dateline says otherwise.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VoteBar {
    /// The least number of names in the text that speak for the country.
    pub mentions: u32,
    /// The least number of different ones among them.
    pub words: u32,
    /// The least share of the country in the vote.
    pub share: f64,
}

impl Default for VoteBar {
    fn default() -> VoteBar {
        VoteBar { mentions: 4, words: 2, share: 0.9 }
    }
}

impl VoteBar {
    /// The first country of the vote, when it is that strong.
    pub fn winner(&self, evidence: &CountryEvidence) -> Option<CountryVote> {
        let strong = |v: &CountryVote| v.mentions >= self.mentions && v.words >= self.words && v.share >= self.share;
        evidence.votes().next().filter(strong)
    }
}

/// Writes the amounts of money that [`MoneyExtractor`] finds, with the
/// currency of a shared sign (`$50`, `50 dollars`, `£50`, `¥50`) decided by
/// the strongest evidence there is, and what decided it as
/// `turbo:money-sources` ([`CurrencySource`]):
///
/// 1. The amount says it (`A$50`, `50 AUD`, `$50 AUD`, `$50 in US dollars`). One
///    whose words say another money that is not read (`$20 euros`) is
///    undecided, whatever else there is.
/// 2. The home country of the text, which the caller gives
///    ([`with_home`](DocumentMoneyAnnotator::with_home)).
/// 3. The other amounts of the document do, and its names agree. A text says
///    `A$50,000` once and writes `$20,000` behind it. The amounts have to say
///    the same currency, with none of a bare sign before the first. And
///    [`CountryEvidence`] in the document has to name the country of that
///    currency in two sentences, more often than any other, and show no sign at
///    all of another country whose currency has the sign: in a text about a
///    firm in Melbourne and its rival in Denver, `$` can be either. Mexico and
///    the others with a peso do not count beside a dollar. US dollars are never
///    carried, since a text writes `US$` where its own `$` is another one.
///    With a home country given, the other amounts say nothing. A foreign
///    price in a text about the country it is from is still read wrong, when
///    the text shows no other country.
/// 4. The place in the dateline of the text.
/// 5. The vote of the countries the text names, when it is strong
///    ([`VoteBar`]).
///
/// In `C$50 million ($38 million)` the second amount is the first one again,
/// in another currency. So 3 to 5 do not make it Canadian, and the text does
/// not leave out the `C` of its Canadian amounts, so 3 says nothing of the
/// others. The other sources decide them as if it were not there.
///
/// A text with the credit of an international news agency
/// ([`CountryEvidence::international_agency`]) writes `$` for US dollars
/// wherever it is from, and so can one with a dateline for readers in another
/// country ([`CountryEvidence::foreign_dateline`]). So 3 to 5 give no `$` of
/// them a currency.
///
/// The caller says how far down this goes with
/// [`with_least_source`](DocumentMoneyAnnotator::with_least_source). By
/// itself it stops at 3, since the last two are guesses: a text names
/// countries that it does not come from, and a dateline is where a story was
/// filed. Without evidence a sign has the currency that [`MoneyExtractor`]
/// gives it, US dollars for `$`, and the source [`CurrencySource::Default`]: it
/// is undecided, and not known to be US dollars. [`MoneySources::undecided`]
/// says why ([`Undecided`]).
///
/// No evidence changes the digits. `$50,000` is fifty thousand in a text
/// about Germany too, and the amounts and their spans are those of
/// [`MoneyExtractor`] in the notation of
/// [`with_notation`](DocumentMoneyAnnotator::with_notation).
///
/// ```
/// use turbo_analysis::{Analyzer, Document, Key, Provenance};
/// use turbo_analysis_layers::{CountryEvidence, CountryNames, CurrencySource, Money, MoneySources, RegionCode};
/// use turbo_numeric::DocumentMoneyAnnotator;
///
/// let countries = Key::<CountryEvidence>::DEFAULT;
/// let analyzer = Analyzer::builder().given(countries).add(DocumentMoneyAnnotator::new()).build()?;
/// let text = "Australians with A$50,000 pay a levy. Those in Queensland with $20,000 do not.";
/// let mut doc = Document::new(text);
/// // `turbo-geo` has the step that finds the two names.
/// let names = vec![CountryNames { country: RegionCode::parse("AU").unwrap(), sure: 2, sentences: 2, doubtful: 0, left_out: 0 }];
/// doc.add(&countries, CountryEvidence { names, ..Default::default() }, Provenance::by("example"))?;
/// analyzer.run(std::slice::from_mut(&mut doc)).remove(0)?;
/// let currencies: Vec<&str> = doc.get::<Money>().unwrap().currency.iter().map(|c| c.as_str()).collect();
/// assert_eq!(currencies, ["AUD", "AUD"]);
/// let sources = &doc.get::<MoneySources>().unwrap().source;
/// assert_eq!(sources[..], [CurrencySource::Written, CurrencySource::Document]);
/// # Ok::<(), turbo_analysis::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct DocumentMoneyAnnotator {
    extractor: MoneyExtractor,
    home: Option<RegionCode>,
    least: CurrencySource,
    bar: VoteBar,
}

impl Default for DocumentMoneyAnnotator {
    fn default() -> DocumentMoneyAnnotator {
        DocumentMoneyAnnotator::new()
    }
}

impl DocumentMoneyAnnotator {
    /// The least source it takes unless told: the document's other amounts.
    pub const LEAST: CurrencySource = CurrencySource::Document;

    pub fn new() -> DocumentMoneyAnnotator {
        DocumentMoneyAnnotator {
            extractor: MoneyExtractor::default(),
            home: None,
            least: DocumentMoneyAnnotator::LEAST,
            bar: VoteBar::default(),
        }
    }

    /// The country the text comes from, as its publisher's or its site's.
    /// It decides the signs and words of its own currency, and says nothing
    /// of the others: `$` in a British text has no evidence from it.
    pub fn with_home(mut self, home: Option<RegionCode>) -> DocumentMoneyAnnotator {
        self.home = home;
        self
    }

    /// The weakest evidence that decides a currency.
    /// [`CurrencySource::Document`] and those behind it need
    /// [`CountryEvidence`] in the document. Without it they decide none.
    pub fn with_least_source(mut self, least: CurrencySource) -> DocumentMoneyAnnotator {
        self.least = least;
        self
    }

    /// How strong the vote has to be.
    pub fn with_vote_bar(mut self, bar: VoteBar) -> DocumentMoneyAnnotator {
        self.bar = bar;
        self
    }

    /// The notation the text writes its numbers in, for a caller who knows
    /// it. [`NumberNotation::LatinUs`] unless told, whatever the country.
    pub fn with_notation(mut self, notation: NumberNotation) -> DocumentMoneyAnnotator {
        self.extractor = MoneyExtractor::new(notation);
        self
    }

    /// What decides the currency of the amounts with a bare `sign`, the
    /// strongest first, and why it is open where none of these does.
    fn ranked(&self, sign: char, shown: &Shown, evidence: Option<&CountryEvidence>) -> (Vec<Decision>, Undecided) {
        let mut ranked = Vec::new();
        let mut add = |currency, source, confidence, mentions| {
            if self.least >= source
                && let Some(currency) = currency
            {
                ranked.push(Decision { currency, source, confidence, mentions });
            }
        };
        let of = |country| currency_in(sign, country);
        let given = self.home.and_then(of);
        add(given, CurrencySource::Given, GIVEN, 0);
        // With a least source above the document's amounts its names are not
        // asked, and a caller may leave out the steps that find them.
        let spoken = |own| match evidence {
            _ if self.least < CurrencySource::Document => Err(Undecided::LeastSource),
            Some(evidence) => spoken_for(evidence, sign, own),
            None => Err(Undecided::LeastSource),
        };
        let carried = match self.home {
            None => shown.carried(sign).and_then(spoken),
            Some(_) => given.ok_or(Undecided::HomeCountry),
        };
        // A home that is not taken is weaker than the least.
        let why = carried.err().unwrap_or(Undecided::LeastSource);
        let Some(evidence) = evidence else { return (ranked, why) };
        // Such a text writes `$` for US dollars wherever the story is from, and
        // a paper that prints it may not. With a home, or a least source above
        // the text's own, the names are not asked, so the reason is not theirs.
        let not_asked = self.home.is_some() || self.least < CurrencySource::Document;
        if sign == '$' && evidence.international_agency {
            return (ranked, if not_asked { why } else { Undecided::Agency });
        }
        if sign == '$' && evidence.foreign_dateline {
            return (ranked, if not_asked { why } else { Undecided::ForeignDateline });
        }
        let carried = carried.ok().filter(|_| self.home.is_none());
        add(carried, CurrencySource::Document, DOCUMENT, 0);
        add(evidence.dateline.and_then(of), CurrencySource::Dateline, DATELINE, 0);
        if let Some(vote) = self.bar.winner(evidence) {
            add(of(vote.country), CurrencySource::Vote, vote.share, vote.mentions);
        }
        (ranked, why)
    }
}

/// The currency of an amount and what says so.
#[derive(Copy, Clone, Debug)]
struct Decision {
    currency: Currency,
    source: CurrencySource,
    confidence: f64,
    mentions: u32,
}

impl Annotator for DocumentMoneyAnnotator {
    const ID: &'static str = "turbo-numeric:document-money";
    const VERSION: &'static str = MoneyExtractor::VERSION;
    type Reads = (View, Option<CountryEvidence>);
    type Writes = (Money, MoneySources);

    fn annotate(&self, (view, evidence): Refs<'_, Self>) -> Result<(Money, MoneySources), Error> {
        let (mut money,) = self.extractor.annotate((view,))?;
        let text = view.text();
        let marks = marks(text, &money);
        let shown = Shown::of(text, &money, &marks);
        let mut signs: Vec<(char, (Vec<Decision>, Undecided))> = Vec::new();
        let mut sources = MoneySources::new(view.id(), self.least);
        for (i, &mark) in marks.iter().enumerate() {
            let span = money.spans.get(Ix::new(i as u32));
            let sign = match mark {
                Mark::Own(currency) => {
                    money.currency[i] = currency;
                    sources.push(span, CurrencySource::Written, WRITTEN, 0);
                    continue;
                }
                Mark::Unread => {
                    sources.push_undecided(span, Undecided::Words);
                    continue;
                }
                Mark::Likely(_) | Mark::Pesos => '$',
                Mark::Shared(sign) => sign,
            };
            let at = signs.iter().position(|(of, _)| *of == sign).unwrap_or_else(|| {
                signs.push((sign, self.ranked(sign, &shown, evidence)));
                signs.len() - 1
            });
            let (ranked, why) = &signs[at].1;
            let dollars = says_dollars(text, span, sign);
            let says = |d: &&Decision| match mark {
                Mark::Likely(currency) => d.currency == currency,
                Mark::Pesos => is_peso(d.currency),
                _ => !dollars || !is_peso(d.currency),
            };
            // The home country is a fact, and the others are read from the
            // text.
            let fits =
                |d: &&Decision| says(d) && (d.source == CurrencySource::Given || !shown.is_other_than(i, d.currency));
            if let Some(decided) = ranked.iter().find(fits) {
                money.currency[i] = decided.currency;
                sources.push(span, decided.source, decided.confidence, decided.mentions);
            } else if !matches!(mark, Mark::Shared(_)) || !ranked.is_empty() && !ranked.iter().any(|d| says(&d)) {
                sources.push_undecided(span, Undecided::Words);
            } else if shown.is_again(i) {
                sources.push_undecided(span, Undecided::SaidTwice);
            } else {
                sources.push_undecided(span, *why);
            }
        }
        Ok((money, sources))
    }

    fn config_hash(&self) -> u64 {
        let mut hash = turbo_analysis::Fnv1a::new();
        hash.u64(self.extractor.config_hash()).str(self.least.name());
        hash.str(self.home.as_ref().map_or("", RegionCode::as_str));
        hash.u64(u64::from(self.bar.mentions)).u64(u64::from(self.bar.words)).u64(self.bar.share.to_bits());
        hash.finish()
    }
}
