//! The amounts of a document, the shared signs read by what the document and
//! the caller say of its country.

#[cfg(test)]
mod tests;

use turbo_analysis::{Annotator, Error, Refs, View};
use turbo_analysis_layers::{
    CountryEvidence, CountryVote, Currency, CurrencySource, Money, MoneySources, NumberNotation, RegionCode,
};

use super::source::{Mark, Shown, currency_in, mark, shown};
use crate::money::{MoneyExtractor, code};

/// How sure a currency is by what decided it, the vote aside, which has the
/// share of its country. Numbers that order the sources and are not
/// measured.
const WRITTEN: f64 = 1.0;
const DOCUMENT: f64 = 0.9;
const GIVEN: f64 = 0.8;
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
/// 1. The amount says it (`A$50`, `50 AUD`, `$50 AUD`).
/// 2. The other amounts of the document do. A text says `A$50,000` once and
///    writes `$20,000` behind it. They have to agree, with none of a bare
///    sign before the first. `C$50 million ($38 million)` shows that `$` is
///    not the Canadian one, and then no weaker evidence makes it that.
///    `US$` in a text whose home the caller gives as another country with a
///    dollar marks a foreign amount, and says nothing of a bare `$`.
/// 3. The home country of the text, which the caller gives
///    ([`with_home`](DocumentMoneyAnnotator::with_home)).
/// 4. The place in the dateline of the text.
/// 5. The vote of the countries the text names, when it is strong
///    ([`VoteBar`]).
///
/// The caller says how far down this goes with
/// [`with_least_source`](DocumentMoneyAnnotator::with_least_source). By
/// itself it stops at 3, since the last two are guesses: a text names
/// countries that it does not come from. Without evidence a sign is read as
/// [`MoneyExtractor`] reads it, `$` as US dollars.
///
/// No evidence changes the digits. `$50,000` is fifty thousand in a text
/// about Germany too, and the amounts and their spans are those of
/// [`MoneyExtractor`] in the notation of
/// [`with_notation`](DocumentMoneyAnnotator::with_notation).
///
/// ```
/// use turbo_analysis::{Analyzer, Document};
/// use turbo_analysis_layers::{CurrencySource, Money, MoneySources};
/// use turbo_numeric::DocumentMoneyAnnotator;
///
/// let analyzer = Analyzer::builder().add(DocumentMoneyAnnotator::new()).build()?;
/// let mut doc = Document::new("Those with A$50,000 pay a levy. Those with $20,000 do not.");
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
    /// The least source it takes unless told: the caller's country.
    pub const LEAST: CurrencySource = CurrencySource::Given;

    pub fn new() -> DocumentMoneyAnnotator {
        DocumentMoneyAnnotator {
            extractor: MoneyExtractor::default(),
            home: None,
            least: DocumentMoneyAnnotator::LEAST,
            bar: VoteBar::default(),
        }
    }

    /// The country the text comes from, as its publisher's or its site's.
    /// A sign that is not one of this country's own currency is read as
    /// without evidence, and counts as given: `$` in a British text is the
    /// US dollar.
    pub fn with_home(mut self, home: Option<RegionCode>) -> DocumentMoneyAnnotator {
        self.home = home;
        self
    }

    /// The weakest evidence that decides a currency.
    /// [`CurrencySource::Dateline`] and [`CurrencySource::Vote`] need
    /// [`CountryEvidence`] in the document.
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

    /// The currency of the amounts with a bare `sign`, read as `usual`
    /// without evidence, and what says so.
    fn decide(
        &self,
        sign: char,
        usual: Currency,
        shown: Shown,
        evidence: Option<&CountryEvidence>,
    ) -> (Currency, CurrencySource, f64, u32) {
        let takes = |source: CurrencySource| self.least >= source;
        let allowed = |currency: &Currency| shown.not != Some(*currency);
        let home = self.home.map(|home| currency_in(sign, home).unwrap_or(usual)).filter(allowed);
        let foreign = |c: &Currency| *c == code(b"USD") && sign == '$' && home.is_some_and(|home| home != *c);
        if takes(CurrencySource::Document)
            && let Some(currency) = shown.carried.filter(|c| !foreign(c))
        {
            return (currency, CurrencySource::Document, DOCUMENT, 0);
        }
        if takes(CurrencySource::Given)
            && let Some(currency) = home
        {
            return (currency, CurrencySource::Given, GIVEN, 0);
        }
        let of = |country| currency_in(sign, country).filter(allowed);
        if takes(CurrencySource::Dateline)
            && let Some(currency) = evidence.and_then(|e| e.dateline).and_then(of)
        {
            return (currency, CurrencySource::Dateline, DATELINE, 0);
        }
        if takes(CurrencySource::Vote)
            && let Some(vote) = evidence.and_then(|e| self.bar.winner(e))
            && let Some(currency) = of(vote.country)
        {
            return (currency, CurrencySource::Vote, vote.share, vote.mentions);
        }
        (usual, CurrencySource::Default, 0.0, 0)
    }
}

impl Annotator for DocumentMoneyAnnotator {
    const ID: &'static str = "turbo-numeric:document-money";
    type Reads = (View, Option<CountryEvidence>);
    type Writes = (Money, MoneySources);

    fn annotate(&self, (view, evidence): Refs<'_, Self>) -> Result<(Money, MoneySources), Error> {
        let (mut money,) = self.extractor.annotate((view,))?;
        let text = view.text();
        let marks: Vec<Mark> =
            money.spans.iter().map(|(ix, span)| mark(text, span, money.currency[ix.get()])).collect();
        let mut decided: Vec<(char, (Currency, CurrencySource, f64, u32))> = Vec::new();
        let mut sources = MoneySources::new(view.id());
        for (i, &mark) in marks.iter().enumerate() {
            let (currency, source, confidence, mentions) = match mark {
                Mark::Own(currency) => (currency, CurrencySource::Written, WRITTEN, 0),
                Mark::Shared(sign) => match decided.iter().find(|(of, _)| *of == sign) {
                    Some(&(_, decision)) => decision,
                    None => {
                        let shown = shown(text, &money, &marks, sign);
                        let decision = self.decide(sign, money.currency[i], shown, evidence);
                        decided.push((sign, decision));
                        decision
                    }
                },
            };
            money.currency[i] = currency;
            sources.push(money.spans.get(turbo_analysis::Ix::new(i as u32)), source, confidence, mentions);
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
