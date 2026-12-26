//! The currency of each amount and what decided it.

use turbo_analysis::{Analyzer, Document, Ix, Key, Provenance};
use turbo_analysis_layers::CountryNames;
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
    evidence.names = votes.iter().map(|v| names(v.country.as_str(), v.mentions, 0)).collect();
    if let Some(country) = evidence.dateline.filter(|&country| evidence.sure_names(country) == 0) {
        evidence.names.push(CountryNames { country, sure: 1, sentences: 1, doubtful: 0, left_out: 0 });
    }
    evidence
}

fn names(code: &str, sure: u32, doubtful: u32) -> CountryNames {
    CountryNames { country: country(code), sure, sentences: sure, doubtful, left_out: 0 }
}

/// A text that names these countries, each so often for sure and in doubt.
fn named(rows: &[(&str, u32, u32)]) -> Option<CountryEvidence> {
    let names = rows.iter().map(|&(code, sure, doubtful)| names(code, sure, doubtful)).collect();
    Some(CountryEvidence { names, ..Default::default() })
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

/// A text that names no country.
fn nowhere() -> Option<CountryEvidence> {
    Some(CountryEvidence::default())
}

#[test]
fn the_strongest_evidence_decides() {
    let all = || Some(evidence(Some("NZ"), &[vote("AU", 1.0, 5, 3)]));
    let guess = || step().with_least_source(Vote);
    let home = |step: DocumentMoneyAnnotator| step.with_home(Some(country("SG")));
    let text = "It cost C$5 and $900.";
    assert_eq!(decided(home(guess()), text, all()), ["CAD written 1 0", "SGD given 0.9 0"]);
    assert_eq!(decided(home(guess()), BARE, all()), ["SGD given 0.9 0"]);
    assert_eq!(decided(guess(), text, nowhere()), ["CAD written 1 0", "USD default 0 0"]);
    let ottawa = || Some(evidence(Some("CA"), &[vote("CA", 1.0, 2, 1)]));
    assert_eq!(decided(guess(), text, ottawa()), ["CAD written 1 0", "CAD document 0.8 0"]);
    assert_eq!(decided(guess(), text, all()), ["CAD written 1 0", "NZD dateline 0.7 0"]);
    assert_eq!(decided(guess(), BARE, all()), ["NZD dateline 0.7 0"]);
    assert_eq!(decided(guess(), BARE, Some(evidence(None, &[vote("AU", 0.95, 5, 3)]))), ["AUD vote 0.95 5"]);
    assert_eq!(decided(guess(), BARE, None), ["USD default 0 0"]);
}

/// `C$5` says something of `$900` in a text that names Canada twice, no
/// country as often, and none with a dollar of its own.
#[test]
fn the_names_of_the_text_have_to_agree_with_the_currency_of_the_document() {
    let bare = |text, evidence| decided(step(), text, evidence).pop().unwrap();
    let text = "It cost C$5 and $900.";
    for rows in [
        &[("CA", 2, 0)][..],
        &[("CA", 3, 2), ("DE", 2, 9), ("BR", 1, 0)],
        // A peso is not meant, and Bermuda and Uruguay have the one or the
        // other.
        &[("CA", 2, 0), ("CL", 1, 0), ("MX", 1, 0), ("AR", 1, 0), ("CO", 1, 0), ("CU", 1, 0), ("UY", 1, 0)],
    ] {
        assert_eq!(bare(text, named(rows)), "CAD document 0.8 0", "{rows:?}");
    }
    for rows in [
        &[][..],
        &[("CA", 1, 9)],
        &[("CA", 2, 0), ("DE", 2, 0)],
        &[("CA", 9, 0), ("US", 1, 0)],
        // One name in doubt is enough for a rival.
        &[("CA", 9, 0), ("US", 0, 1)],
        &[("CA", 9, 0), ("BM", 0, 1)],
        &[("CA", 9, 0), ("PA", 0, 1)],
        &[("AU", 9, 0)],
    ] {
        assert_eq!(bare(text, named(rows)), "USD default 0 0", "{rows:?}");
    }
    assert_eq!(bare(text, None), "USD default 0 0");
    // A text that writes `US$` has a `$` that is something else.
    for jets in ["It cost US$5 and $900.", "It cost 5 US dollars and $900.", "It cost $5 USD and $900."] {
        for rows in [&[("US", 2, 0)][..], &[("US", 9, 0), ("DE", 1, 0)], &[("CA", 9, 0)], &[("CL", 2, 0)]] {
            assert_eq!(bare(jets, named(rows)), "USD default 0 0", "{jets} {rows:?}");
        }
    }
    // Pesos themselves, and pounds.
    assert_eq!(bare("It cost MX$5 and $900.", named(&[("MX", 2, 0)])), "MXN document 0.8 0");
    assert_eq!(bare("It cost MX$5 and $900.", named(&[("MX", 2, 0), ("CL", 1, 0)])), "USD default 0 0");
    assert_eq!(bare("It cost 5 EGP and \u{A3}900.", named(&[("EG", 2, 0)])), "EGP document 0.8 0");
}

/// `dollars` are no pesos, whatever says that the text counts in these.
#[test]
fn the_word_dollars_is_no_peso() {
    let text = "It cost MX$5, $900 or 900 dollars.";
    let mexico = || Some(evidence(Some("MX"), &[vote("MX", 1.0, 9, 4)]));
    let home = |code: &str| step().with_home(Some(country(code)));
    let guess = step().with_least_source(Vote);
    assert_eq!(decided(home("MX"), text, None)[1..], ["MXN given 0.9 0", "USD default 0 0"]);
    assert_eq!(decided(step(), text, mexico())[1..], ["MXN document 0.8 0", "USD default 0 0"]);
    assert_eq!(
        decided(guess.clone(), "It cost $900 or 900 dollars.", mexico()),
        ["MXN dateline 0.7 0", "USD default 0 0"]
    );
    assert_eq!(decided(home("AU"), text, None)[1..], ["AUD given 0.9 0", "AUD given 0.9 0"]);
}

/// A currency in words is that of a rate more often than that of the text.
#[test]
fn a_rate_in_words_needs_the_names_too() {
    for (rate, code) in [
        ("The greenback bought 1.05 Canadian dollars.", "CA"),
        ("The euro bought 1.32 Australian dollars.", "AU"),
        ("It bought 7.79 Hong Kong dollars.", "HK"),
        ("The fund holds 5 million Singapore dollars.", "SG"),
    ] {
        let text = format!("{rate} Oil rose to $88.10 a barrel.");
        // The step for the countries counts the name of a currency as a doubt.
        assert_eq!(decided(step(), &text, named(&[(code, 0, 1)])).last().unwrap(), "USD default 0 0", "{text}");
        assert!(decided(step(), &text, named(&[(code, 2, 1)])).last().unwrap().ends_with("document 0.8 0"), "{text}");
    }
}

#[test]
fn the_caller_names_the_least_evidence() {
    let all = || Some(evidence(Some("NZ"), &[vote("AU", 1.0, 5, 3)]));
    let text = "It cost C$5 and $900.";
    let last = |least, text, evidence, step: DocumentMoneyAnnotator| {
        decided(step.with_least_source(least), text, evidence).pop().unwrap()
    };
    let home = || step().with_home(Some(country("SG")));
    let canada = || named(&[("CA", 2, 0)]);
    assert_eq!(last(CurrencySource::Written, text, canada(), home()), "USD default 0 0");
    assert_eq!(last(CurrencySource::Given, text, canada(), step()), "USD default 0 0");
    assert_eq!(last(CurrencySource::Given, BARE, all(), home()), "SGD given 0.9 0");
    assert_eq!(last(CurrencySource::Document, text, canada(), step()), "CAD document 0.8 0");
    assert_eq!(last(CurrencySource::Document, BARE, all(), home()), "SGD given 0.9 0");
    assert_eq!(last(CurrencySource::Document, BARE, all(), step()), "USD default 0 0", "a guess is not taken unasked");
    assert_eq!(last(Dateline, BARE, all(), step()), "NZD dateline 0.7 0");
    assert_eq!(decided(step(), BARE, all()), ["USD default 0 0"]);
}

/// The home country says something of its own signs and words only.
#[test]
fn a_home_decides_the_signs_of_its_own_currency() {
    let home = |code: &str, text: &str| decided(step().with_home(Some(country(code))), text, None);
    assert_eq!(home("GB", "It cost $900 or \u{A3}5."), ["USD default 0 0", "GBP given 0.9 0"]);
    assert_eq!(home("AU", "It cost \u{A3}5 or $900."), ["GBP default 0 0", "AUD given 0.9 0"]);
    assert_eq!(home("CN", "It cost \u{A5}5."), ["CNY given 0.9 0"]);
    assert_eq!(home("US", BARE), ["USD given 0.9 0"]);
    assert_eq!(home("HK", BARE), ["HKD given 0.9 0"]);
    // All that ISO 4217 has the US dollar for.
    let dollarized = "AS BQ EC FM GU HT IO MH MP PA PR PW SV TC TL UM US VG VI";
    for code in dollarized.split(' ') {
        assert_eq!(home(code, BARE), ["USD given 0.9 0"], "{code}");
    }
    assert_eq!((home("BM", BARE), home("BB", BARE)), (vec!["BMD given 0.9 0".into()], vec!["BBD given 0.9 0".into()]));
    for (codes, words) in [
        (&[("PK", "PKR"), ("LK", "LKR"), ("NP", "NPR"), ("MU", "MUR"), ("SC", "SCR"), ("IN", "INR")][..], "9 rupees"),
        (&[("EG", "EGP"), ("LB", "LBP"), ("SY", "SYP"), ("SD", "SDP"), ("GB", "GBP")], "50 pounds sent"),
    ] {
        for (code, currency) in codes {
            let text = format!("It cost {words}.");
            assert_eq!(home(code, &text), [format!("{currency} given 0.9 0")], "{code}");
        }
    }
    // A country without the sign, and a code of none.
    for code in ["DE", "GB", "ZZ"] {
        assert_eq!(home(code, "It cost 9 rupees."), ["INR default 0 0"], "{code}");
    }
}

/// With a home given, the other amounts say nothing of the bare ones, also
/// where the home has another sign.
#[test]
fn a_home_goes_before_the_other_amounts() {
    let text = "It cost C$5 and $900.";
    let canada = || named(&[("CA", 2, 0)]);
    assert_eq!(decided(step(), text, canada()), ["CAD written 1 0", "CAD document 0.8 0"]);
    let home = |code: &str| decided(step().with_home(Some(country(code))), text, canada()).pop().unwrap();
    assert_eq!(home("AU"), "AUD given 0.9 0");
    assert_eq!(home("CA"), "CAD given 0.9 0");
    assert_eq!(home("DE"), "USD default 0 0");
}

/// The words behind an amount go before the home.
#[test]
fn the_words_behind_an_amount_go_before_the_home() {
    let home = |code: &str, text: &str| decided(step().with_home(Some(country(code))), text, None);
    assert_eq!(home("AU", "It cost $20 million US dollars."), ["USD written 1 0"]);
    assert_eq!(home("AU", "It cost $5 million in Canadian dollars."), ["CAD written 1 0"]);
    assert_eq!(home("AU", "It cost $5 million dollars."), ["AUD given 0.9 0"]);
    for text in ["It cost $20,000 dollars.", "It cost $20,000 Dollars.", "It cost $20,000 (dollars)."] {
        assert_eq!(home("MX", text), ["USD default 0 0"], "{text}");
    }
    assert_eq!(home("MX", "It cost $20,000 in all."), ["MXN given 0.9 0"]);
}

/// Its bare `$` is no other dollar than that of the United States, and its
/// pounds are those of the text.
#[test]
fn a_text_of_an_international_agency_gives_a_dollar_no_country() {
    let of = |country: &str, agency| {
        let evidence = evidence(Some(country), &[vote(country, 1.0, 9, 4)]);
        Some(CountryEvidence { international_agency: agency, ..evidence })
    };
    let last = |least, text, evidence| decided(step().with_least_source(least), text, evidence).pop().unwrap();
    let text = "It cost C$5 and $900.";
    for (least, without) in [
        (CurrencySource::Document, "CAD document 0.8 0"),
        (Dateline, "CAD document 0.8 0"),
        (Vote, "CAD document 0.8 0"),
    ] {
        assert_eq!(last(least, text, of("CA", false)), without);
        assert_eq!(last(least, text, of("CA", true)), "USD default 0 0");
        assert_eq!(last(least, BARE, of("CA", true)), "USD default 0 0");
        assert_eq!(last(least, "It cost 900 dollars.", of("CA", true)), "USD default 0 0");
    }
    assert_eq!(last(Vote, "It cost \u{A3}900.", of("EG", true)), "EGP dateline 0.7 0");
    let home = step().with_home(Some(country("CA")));
    assert_eq!(decided(home, text, of("CA", true)).pop().unwrap(), "CAD given 0.9 0");
}

/// Only that amount: the vote and the home decide the others.
#[test]
fn an_amount_that_is_said_again_is_in_another_currency() {
    let text = "It paid C$50 million ($38 million), and $5.";
    let canada = || Some(evidence(Some("CA"), &[vote("CA", 1.0, 9, 4)]));
    let last = |least, evidence| decided(step().with_least_source(least), text, evidence)[1..].to_vec();
    assert_eq!(last(Vote, canada()), ["USD default 0 0", "CAD dateline 0.7 0"]);
    assert_eq!(last(Vote, Some(evidence(None, &[vote("CA", 1.0, 9, 4)]))), ["USD default 0 0", "CAD vote 1 9"]);
    assert_eq!(last(Vote, Some(evidence(Some("AU"), &[]))), ["AUD dateline 0.7 0", "AUD dateline 0.7 0"]);
    assert_eq!(last(CurrencySource::Document, canada()), ["USD default 0 0", "USD default 0 0"]);
    let home = step().with_home(Some(country("CA")));
    assert_eq!(decided(home, text, canada())[1..], ["CAD given 0.9 0", "CAD given 0.9 0"]);
    // The first amount is not in US dollars, whatever it is in.
    let us = "Orex paid $50 million (US$38 million).";
    let guess = step().with_least_source(Vote);
    assert_eq!(decided(guess.clone(), us, nowhere()), ["USD default 0 0", "USD written 1 0"]);
    assert_eq!(decided(guess, us, Some(evidence(Some("US"), &[]))), ["USD default 0 0", "USD written 1 0"]);
}

/// The last amount of `text` as its currency, or as why it has none.
fn why(step: DocumentMoneyAnnotator, text: &str, evidence: Option<CountryEvidence>) -> String {
    let doc = run(step, text, evidence);
    let sources = doc.get::<MoneySources>().unwrap();
    let of = |why: Undecided| match why.country() {
        Some(country) => format!("{} {country}", why.name()),
        None => why.name().to_owned(),
    };
    sources
        .undecided
        .last()
        .unwrap()
        .map_or_else(|| doc.get::<Money>().unwrap().currency.last().unwrap().to_string(), of)
}

/// The names have to be in two sentences, however many there are.
#[test]
fn the_country_of_the_written_currency_is_in_two_sentences() {
    let text = "It cost C$5 and $900.";
    let of = |sure, sentences| {
        let names = vec![CountryNames { sentences, ..names("CA", sure, 0) }];
        why(step(), text, Some(CountryEvidence { names, ..Default::default() }))
    };
    assert_eq!([of(9, 1), of(2, 1), of(2, 2), of(9, 2)], ["places", "places", "CAD", "CAD"]);
}

/// A caller without the step that finds the countries is told what is true
/// without it.
#[test]
fn an_amount_of_a_text_without_evidence_has_a_reason() {
    for (text, want) in [
        (BARE, "none-written"),
        ("It cost US$5 and $900.", "only-us-dollars"),
        ("It cost C$5, A$5 and $900.", "written-disagree"),
        ("It cost $900, or C$5 and $900.", "bare-first"),
        ("It cost $900 euros.", "words"),
        ("It cost \u{20AC}5 ($6).", "said-twice"),
        // It could be carried, and nobody looked at the names.
        ("It cost C$5 and $900.", "least-source"),
    ] {
        assert_eq!(why(step(), text, None), want, "{text}");
    }
    assert_eq!(why(step(), "It cost C$5 and $900.", nowhere()), "places");
}

/// A home, or a least source above the text's own, leaves the names unread. So
/// the reason is the same with and without them.
#[test]
fn the_credit_is_no_reason_where_the_names_are_not_asked() {
    let of = |agency, foreign| {
        let names = named(&[("CA", 2, 0), ("AU", 0, 1)]).unwrap();
        Some(CountryEvidence { international_agency: agency, foreign_dateline: foreign, ..names })
    };
    let text = "It cost C$5 and $900.";
    for evidence in [None, of(false, false), of(true, false), of(false, true), of(true, true)] {
        let home = |code: &str| step().with_home(Some(country(code)));
        assert_eq!(why(home("GB"), text, evidence.clone()), "home-country", "{evidence:?}");
        assert_eq!(why(home("AU"), text, evidence.clone()), "AUD", "{evidence:?}");
        for least in [CurrencySource::Written, CurrencySource::Given] {
            assert_eq!(why(step().with_least_source(least), text, evidence.clone()), "least-source", "{evidence:?}");
            assert_eq!(why(step().with_least_source(least), BARE, evidence.clone()), "none-written", "{evidence:?}");
        }
        let written = home("AU").with_least_source(CurrencySource::Written);
        assert_eq!(why(written, text, evidence.clone()), "least-source", "{evidence:?}");
    }
    // With both the credit is the reason.
    let why = |agency, foreign| why(step(), text, of(agency, foreign));
    assert_eq!(why(true, true), "agency");
    assert_eq!(
        [why(true, false), why(false, true), why(false, false)],
        ["agency", "foreign-dateline", "other-country AU"]
    );
}

/// The one with the most names and signs, and of two with as many the first by
/// its code.
#[test]
fn the_other_country_is_the_one_the_text_shows_most() {
    let of = |rows: &[(&str, u32, u32)]| why(step(), "It cost C$5 and $900.", named(rows));
    assert_eq!(of(&[("AU", 1, 0), ("CA", 9, 0), ("US", 0, 5)]), "other-country US");
    assert_eq!(of(&[("AU", 1, 1), ("CA", 9, 0), ("US", 1, 0)]), "other-country AU");
    assert_eq!(of(&[("AU", 0, 1), ("CA", 9, 0), ("US", 0, 1)]), "other-country AU");
}

/// A currency that the words can say is taken from a home or the text, and not
/// from the words alone.
#[test]
fn a_currency_that_the_words_can_say_needs_another_source() {
    let home = |code: &str, text: &str| why(step().with_home(Some(country(code))), text, None);
    for (text, code) in [("It has $5 million US players.", "US"), ("It put $5 million in Canadian funds.", "CA")] {
        assert_eq!(why(step(), text, nowhere()), "words", "{text}");
        assert!(home(code, text).starts_with(code), "{text}");
        assert_eq!([home("AU", text), home("DE", text)], ["words", "words"], "{text}");
    }
    let canada = || named(&[("CA", 2, 0)]);
    assert_eq!(why(step(), "It cost C$5 and has $9 Canadian players.", canada()), "CAD");
    assert_eq!(why(step(), "It cost C$5 and has $9 US players.", canada()), "words");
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
    // The second country is never the one, however strong.
    let second = step().with_least_source(Vote).with_vote_bar(VoteBar { mentions: 2, words: 1, share: 0.4 });
    let votes = [vote("NO", 0.6, 1, 1), vote("AU", 0.4, 2, 1)];
    assert_eq!(decided(second, BARE, Some(evidence(None, &votes))), ["USD default 0 0"]);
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
