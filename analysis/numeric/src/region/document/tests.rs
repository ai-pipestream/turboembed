//! The currency of each amount and what decided it.

use turbo_analysis::{Analyzer, Document, Ix, Key, Provenance};
use turbo_analysis_layers::CurrencySource::{Dateline, Vote};

use super::super::REGION_CONFIGS;
use super::*;

fn country(code: &str) -> RegionCode {
    RegionCode::parse(code).unwrap()
}

fn vote(code: &str, share: f64, mentions: u32, words: u32) -> CountryVote {
    CountryVote { country: country(code), share, mentions, words }
}

fn evidence(dateline: Option<&str>, votes: &[CountryVote]) -> CountryEvidence {
    let mut evidence = CountryEvidence { dateline: dateline.map(country), ..Default::default() };
    votes.iter().for_each(|&v| evidence.push(v));
    evidence
}

fn run(step: DocumentMoneyAnnotator, text: &str, evidence: Option<CountryEvidence>) -> Document {
    let mut doc = Document::new(text);
    if let Some(evidence) = evidence {
        doc.add(&Key::DEFAULT, evidence, Provenance::by("test")).unwrap();
    }
    let analyzer = Analyzer::builder().given(Key::<CountryEvidence>::DEFAULT).add(step).build().unwrap();
    analyzer.run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
    doc
}

/// Each amount as `currency source confidence mentions`.
fn decided(step: DocumentMoneyAnnotator, text: &str, evidence: Option<CountryEvidence>) -> Vec<String> {
    let doc = run(step, text, evidence);
    let (money, sources) = (doc.get::<Money>().unwrap(), doc.get::<MoneySources>().unwrap());
    let rows = money.spans.iter().map(|(ix, span)| {
        let row = sources.on(span).unwrap().get();
        assert_eq!(row, ix.get());
        let source = sources.source[row].name();
        format!("{} {source} {} {}", money.currency[row], sources.confidence[row], sources.mentions[row])
    });
    rows.collect()
}

fn step() -> DocumentMoneyAnnotator {
    DocumentMoneyAnnotator::new()
}

const BARE: &str = "It cost $900.";

#[test]
fn the_strongest_evidence_decides() {
    let all = || Some(evidence(Some("NZ"), &[vote("AU", 1.0, 5, 3)]));
    let guess = || step().with_least_source(Vote);
    let home = |step: DocumentMoneyAnnotator| step.with_home(Some(country("SG")));
    let text = "It cost C$5 and $900.";
    assert_eq!(decided(home(guess()), text, all()), ["CAD written 1 0", "CAD document 0.9 0"]);
    assert_eq!(decided(home(guess()), BARE, all()), ["SGD given 0.8 0"]);
    assert_eq!(decided(guess(), BARE, all()), ["NZD dateline 0.7 0"]);
    assert_eq!(decided(guess(), BARE, Some(evidence(None, &[vote("AU", 0.95, 5, 3)]))), ["AUD vote 0.95 5"]);
    assert_eq!(decided(guess(), BARE, None), ["USD default 0 0"]);
}

#[test]
fn the_caller_names_the_least_evidence() {
    let all = || Some(evidence(Some("NZ"), &[vote("AU", 1.0, 5, 3)]));
    let text = "It cost C$5 and $900.";
    let last =
        |least, text, step: DocumentMoneyAnnotator| decided(step.with_least_source(least), text, all()).pop().unwrap();
    assert_eq!(last(CurrencySource::Written, text, step()), "USD default 0 0");
    assert_eq!(last(CurrencySource::Document, text, step()), "CAD document 0.9 0");
    let home = || step().with_home(Some(country("SG")));
    assert_eq!(last(CurrencySource::Document, BARE, home()), "USD default 0 0");
    assert_eq!(last(CurrencySource::Given, BARE, home()), "SGD given 0.8 0");
    assert_eq!(last(CurrencySource::Given, BARE, step()), "USD default 0 0", "a guess is not taken unasked");
    assert_eq!(last(Dateline, BARE, step()), "NZD dateline 0.7 0");
    assert_eq!(decided(step(), BARE, all()), ["USD default 0 0"]);
}

#[test]
fn a_home_with_another_sign_leaves_the_usual_currency() {
    let home = |code: &str, text: &str| decided(step().with_home(Some(country(code))), text, None);
    assert_eq!(home("GB", "It cost $900 or \u{A3}5."), ["USD given 0.8 0", "GBP given 0.8 0"]);
    assert_eq!(home("AU", "It cost \u{A3}5 or $900."), ["GBP given 0.8 0", "AUD given 0.8 0"]);
    assert_eq!(home("CN", "It cost \u{A5}5."), ["CNY given 0.8 0"]);
    assert_eq!(home("US", BARE), ["USD given 0.8 0"]);
    assert_eq!(home("HK", BARE), ["HKD given 0.8 0"]);
}

/// A text from Australia marks the foreign dollars and not its own.
#[test]
fn us_dollars_in_a_text_from_elsewhere_say_nothing_of_the_bare_ones() {
    let text = "It cost US$5 and $900.";
    assert_eq!(decided(step(), text, None), ["USD written 1 0", "USD document 0.9 0"]);
    let home = |code: &str| decided(step().with_home(Some(country(code))), text, None);
    assert_eq!(home("AU"), ["USD written 1 0", "AUD given 0.8 0"]);
    assert_eq!(home("US"), ["USD written 1 0", "USD document 0.9 0"]);
    assert_eq!(home("DE"), ["USD written 1 0", "USD document 0.9 0"]);
}

#[test]
fn an_amount_that_is_said_again_is_in_another_currency() {
    let text = "It paid C$50 million ($38 million), and $5.";
    let guess = step().with_least_source(Vote).with_home(Some(country("CA")));
    let canada = evidence(Some("CA"), &[vote("CA", 1.0, 9, 4)]);
    assert_eq!(decided(guess, text, Some(canada)), ["CAD written 1 0", "USD default 0 0", "USD default 0 0"]);
}

#[test]
fn the_vote_needs_its_names_words_and_share() {
    let bar = VoteBar::default();
    let last =
        |v: CountryVote| decided(step().with_least_source(Vote), BARE, Some(evidence(None, &[v]))).pop().unwrap();
    assert!(last(vote("AU", bar.share, bar.mentions, bar.words)).starts_with("AUD vote"));
    for weak in [
        vote("AU", bar.share - 0.01, 9, 9),
        vote("AU", 1.0, bar.mentions - 1, bar.words),
        vote("AU", 1.0, 9, bar.words - 1),
        // Strong, with another sign for its money.
        vote("DE", 1.0, 9, 9),
    ] {
        assert_eq!(last(weak), "USD default 0 0", "{weak:?}");
    }
    let low = step().with_least_source(Vote).with_vote_bar(VoteBar { mentions: 1, words: 1, share: 0.5 });
    assert_eq!(decided(low, BARE, Some(evidence(None, &[vote("AU", 0.5, 1, 1)]))), ["AUD vote 0.5 1"]);
}

/// No evidence for any country of the table changes a digit or a span.
#[test]
fn no_evidence_changes_the_digits() {
    let text = "It cost $50,000, US$45,000, $5.50, $1,000.00, A$1.234 and \u{A3}2,500.";
    let read = |doc: &Document| -> Vec<(turbo_analysis::Span, String)> {
        let money = doc.get::<Money>().unwrap();
        money.spans.iter().map(|(ix, span)| (span, money.amount(ix).to_plain_string())).collect()
    };
    let plain = read(&run(step(), text, None));
    let digits: Vec<&str> = plain.iter().map(|(_, d)| d.as_str()).collect();
    assert_eq!(digits, ["50000", "45000", "5.50", "1000.00", "1.234", "2500"]);
    let mut other = 0;
    for &(code, notation, ..) in &REGION_CONFIGS {
        let country = RegionCode::new(code).unwrap();
        other += usize::from(notation != NumberNotation::LatinUs);
        let votes = [CountryVote { country, share: 1.0, mentions: 9, words: 9 }];
        let evidence = CountryEvidence { dateline: Some(country), ..evidence(None, &votes) };
        let step = step().with_home(Some(country)).with_least_source(Vote);
        assert_eq!(read(&run(step, text, Some(evidence))), plain, "{country}");
    }
    assert!(other > 30, "{other} countries write their numbers in another notation");
    // The caller who knows the notation says so.
    let doc = run(step().with_notation(NumberNotation::LatinEu), "It cost $50.000,25.", None);
    assert_eq!(read(&doc)[0].1, "50000.25");
}

#[test]
fn each_option_is_in_the_hash() {
    let bar = VoteBar::default();
    let steps = [
        step(),
        step().with_home(Some(country("AU"))),
        step().with_least_source(Vote),
        step().with_vote_bar(VoteBar { mentions: 9, ..bar }),
        step().with_vote_bar(VoteBar { words: 9, ..bar }),
        step().with_vote_bar(VoteBar { share: 0.5, ..bar }),
        step().with_notation(NumberNotation::LatinEu),
    ];
    let hashes: std::collections::BTreeSet<u64> = steps.iter().map(Annotator::config_hash).collect();
    assert_eq!(hashes.len(), steps.len());
    assert_eq!(DocumentMoneyAnnotator::default(), step());
}

#[test]
fn a_text_without_amounts_has_no_sources() {
    let doc = run(step(), "It cost nothing.", None);
    assert_eq!(doc.get::<MoneySources>().unwrap().on(turbo_analysis::Span::new(0, 2)), None::<Ix<MoneySources>>);
}
