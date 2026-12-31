//! What the amounts of made-up texts say of their currencies.

use std::collections::{BTreeMap, BTreeSet};

use turbo_analysis::ViewId;

use super::*;
use crate::MoneyExtractor;

thread_local! {
    /// How many amounts were looked up for their currency.
    pub(super) static LOOKED_UP: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// How many bytes were looked at for a number or for the words of a rate.
    pub(super) static BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The amounts of `text` with their marks.
fn read(text: &str) -> (Money, Vec<Mark>) {
    let mut money = Money::new(ViewId::SOURCE);
    MoneyExtractor::default().scan(text, &mut money);
    let marks = super::marks(text, &money);
    (money, marks)
}

/// Each amount as its own currency, as one with `?` that its words can say, as
/// the sign it shares, or as `pesos` or `other` for words that say no dollar.
pub(super) fn marks(text: &str) -> Vec<String> {
    let name = |mark| match mark {
        Mark::Own(currency) => currency.to_string(),
        Mark::Likely(currency) => format!("{currency}?"),
        Mark::Shared(sign) => sign.to_string(),
        Mark::Pesos => "pesos".into(),
        Mark::Unread => "other".into(),
    };
    read(text).1.into_iter().map(name).collect()
}

/// The currency the amounts of `text` with one say a bare `$` is in, too, and US
/// dollars where they say these only.
fn dollars(text: &str) -> String {
    let (money, marks) = read(text);
    match Shown::of(text, &money, &marks).carried('$') {
        Ok(currency) => currency.to_string(),
        Err(Undecided::OnlyUsDollars) => "USD".into(),
        Err(_) => String::new(),
    }
}

/// The bare amounts of `text` that are another one again, each with the
/// currency it is not in.
fn again(text: &str) -> Vec<String> {
    let (money, marks) = read(text);
    let shown = Shown::of(text, &money, &marks);
    let mut again: Vec<(usize, Currency)> = shown.not_in.iter().copied().collect();
    again.sort_unstable_by_key(|a| (a.0, a.1.to_string()));
    let words = |(ix, span): (turbo_analysis::Ix<Money>, Span)| (ix.get(), &text[span.range()]);
    let amounts: Vec<(usize, &str)> = money.spans.iter().map(words).collect();
    again.into_iter().map(|(row, not)| format!("{} not {not}", amounts[row].1)).collect()
}

#[test]
fn an_amount_says_its_currency_or_shares_a_sign() {
    let cases: [(&str, &[&str]); 31] = [
        ("It cost $50 and then -$1.2M.", &["$", "$"]),
        ("It cost $A40, -$US40 million, CDN$40 and $20.", &["AUD", "USD", "CAD", "$"]),
        ("It cost US$50, A$50, NZ$ 50 or R$50.", &["USD", "AUD", "NZD", "BRL"]),
        ("It cost \u{A3}50, 70\u{A3} and \u{A5}50.", &["\u{A3}", "\u{A3}", "\u{A5}"]),
        ("It cost 50 AUD and EUR 50.", &["AUD", "EUR"]),
        ("It cost \u{20AC}50, 50 euros and 50\u{20B9}.", &["EUR", "EUR", "INR"]),
        ("It cost 50 dollars and 50 Pounds.", &["$", "\u{A3}"]),
        ("It cost 50 rupees or 50 pounds sterling.", &["\u{20A8}", "GBP"]),
        ("It cost $50 AUD, or $50 (NZD).", &["AUD", "NZD"]),
        ("It cost AUD $50, or U.S. $50, or US $50.", &["AUD", "USD", "USD"]),
        // The code of the next amount, and codes of no dollar.
        ("They cost $50 AUD 60.", &["$", "AUD"]),
        ("It cost $50 EUR.", &["other"]),
        ("The BUS $50 and the THE $50.", &["$", "$"]),
        ("It cost $50 AUDI.", &["$"]),
        ("It cost $50 AUD $60.", &["$", "AUD"]),
        ("It cost AUD\u{A0}$50 or $50\u{A0}NZD.", &["AUD", "NZD"]),
        // Whose dollars they are, and not what a thing is.
        ("It cost $40 Canadian, $5 Cdn a day or $6 (Australian).", &["CAD", "CAD", "AUD"]),
        ("It cost $40 CDN for one, $5 U.S. for two and $7 New Zealand.", &["CAD", "USD", "NZD"]),
        ("A $40 Canadian ham, a $5 Australian-made hat, $6 Canadians and $7 (US$6).", &["$", "$", "$", "$", "USD"]),
        ("It cost $20 million US dollars, or $5 U.S. Dollars.", &["USD", "USD"]),
        ("It cost $5 million in Canadian dollars, or $6 (in Hong Kong dollars).", &["CAD", "HKD"]),
        ("It cost $5 Singapore dollars, or $6 New Zealand\ndollars.", &["SGD", "NZD"]),
        ("It cost $5 in Canadian ham, $6 Hong Kong time and $7 dollarized.", &["$"; 3]),
        ("It cost 50 dollars US, 50 dollars (AUD) or 50 dollars in Canadian dollars.", &["USD", "AUD", "CAD"]),
        ("It cost 50 dollars, 20 dollars US made and 50 pounds AUD.", &["$", "USD?", "other"]),
        ("It cost \u{A3}5 Canadian dollars.", &["other"]),
        // `US` in a line of capitals is `us`.
        ("JOIN US $50 OFF, or JOIN US $50 today. Join US $50 OFF.", &["$"; 3]),
        ("Buy US $50 bonds. It is U.S. $50 OFF.", &["USD", "USD"]),
        ("The BUS $50 and the PLUS $50.", &["$", "$"]),
        // Three capitals at the end of a word are no code.
        ("The part EVAUD $50 is old.", &["$"]),
        // Currencies that the table of the countries has no such sign for.
        ("It cost $50 HKD, \u{A3}50 EGP or \u{A3}50 AUD.", &["HKD", "EGP", "other"]),
    ];
    for (text, want) in cases {
        assert_eq!(marks(text), want, "{text}");
    }
}

/// Each name of the table before `dollars`, behind an amount and in one.
#[test]
fn each_name_says_whose_dollars_they_are() {
    let table = "AUD AU, HKD HK, NZD NZ, AUD Australian, AUD Aussie, BSD Bahamian, BBD Barbadian, BBD Barbados, BZD Belize, BMD Bermudian, \
                 BMD Bermuda, BND Brunei, CAD Canadian, KYD Cayman, KYD Cayman Islands, XCD East Caribbean, \
                 XCD Eastern Caribbean, FJD Fijian, FJD Fiji, GYD Guyanese, HKD Hong Kong, JMD Jamaican, NZD Kiwi, \
                 LRD Liberian, NAD Namibian, NZD New Zealand, SGD Singaporean, SGD Singapore, SRD Surinamese, \
                 TWD Taiwanese, TWD New Taiwan, TWD Taiwan, TTD Trinidad and Tobago, USD U.S., USD US, \
                 USD United States, USD American";
    let rows: Vec<(&str, &str)> = table.split(", ").map(|row| row.split_once(' ').unwrap()).collect();
    assert_eq!(rows.len(), said::WHOSE_DOLLARS.len());
    for (currency, name) in rows {
        assert_eq!(marks(&format!("It cost $20 {name} dollars.")), [currency], "{name}");
        let said = said::others(&format!("It made 20 million {name} dollars."));
        assert_eq!(said.iter().map(|s| s.1.as_str()).collect::<Vec<_>>(), [currency], "{name}");
    }
}

#[test]
fn the_ends_of_a_range_are_in_one_currency() {
    for (text, want) in [
        ("It cost $20 to $30 US.", ["USD", "USD"]),
        ("It cost $20-$30 Canadian.", ["CAD", "CAD"]),
        ("It cost $20\u{2013}$30 (AUD).", ["AUD", "AUD"]),
        ("Between $20 and $30 US.", ["USD", "USD"]),
        ("It cost US$20-$30.", ["USD", "USD"]),
        ("It cost A$20 to $30.", ["AUD", "AUD"]),
        ("It cost between C$20 and $30.", ["CAD", "CAD"]),
        ("It cost \u{A3}20 to US$30.", ["\u{A3}", "USD"]),
        ("It cost US$20 to \u{A3}30.", ["USD", "\u{A3}"]),
        // Two prices, and money that was changed.
        ("It cost $20 or $30 US.", ["$", "USD"]),
        ("It cost US$20 or $30.", ["USD", "$"]),
        ("It cost $20 \u{2014} $30 Canadian \u{2014} there.", ["$", "CAD"]),
        ("It cost $20 - $30 Canadian - there.", ["$", "CAD"]),
        ("She converted $20 to $30 Canadian.", ["$", "CAD"]),
        ("Changing her last $20 to $30 Canadian was dear.", ["$", "CAD"]),
        ("He exchanged US$20 to $30.", ["USD", "$"]),
        ("He swapped $20 to $30 Canadian.", ["$", "CAD"]),
        ("It has changed. It cost $20 to $30 Canadian.", ["CAD", "CAD"]),
        ("It cost between $20 and $30 US.", ["USD", "USD"]),
        ("It cost $200 to $300 pesos.", ["pesos", "pesos"]),
        ("It cost $200 to $300 US players.", ["USD?", "USD?"]),
        ("It cost $20 and $30 US.", ["$", "USD"]),
        ("It rose $20 to US$30.", ["$", "USD"]),
        ("It rose \u{A3}20 to $30 US.", ["\u{A3}", "USD"]),
        ("It rose A$20 to $30 US.", ["AUD", "USD"]),
        ("It cost $20, then $30 US.", ["$", "USD"]),
        ("It cost $20 to $30.", ["$", "$"]),
        // A line break is a space.
        ("It cost $20 to\n$30 US.", ["USD", "USD"]),
        ("It cost $20\r\nto $30 US.", ["USD", "USD"]),
        ("It cost between\n$20 and\n$30 US.", ["USD", "USD"]),
        // The dot of a short form ends no sentence, and an empty line does.
        ("The bank converted Mr. Doe's $100 to $136 Canadian.", ["$", "CAD"]),
        ("The bank changed 5.5 percent, i.e. $100 to $136 Canadian.", ["$", "CAD"]),
        ("They were\nconverted\n$100 to $136 Canadian.", ["$", "CAD"]),
        ("They have changed\n\n$100 to $136 Canadian.", ["CAD", "CAD"]),
        ("They have changed! It is $100 to $136 Canadian.", ["CAD", "CAD"]),
        ("It rained. They have changed. It is $100 to $136 Canadian.", ["CAD", "CAD"]),
        // A rate of exchange.
        ("The rate was US$1 to $1.30.", ["USD", "$"]),
        ("RATE: US$1 to $1.30.", ["USD", "$"]),
        ("The rate was US$1.00 to $1.30.", ["USD", "$"]),
        ("A rate of 1 dollar to $1.30 Canadian.", ["$", "CAD"]),
        ("At separate shops it cost US$1 to $1.30.", ["USD", "USD"]),
        ("The rates rose from US$1 to $1.30.", ["USD", "USD"]),
        ("At the exchange rate of $1.30 to $1 US it is dear.", ["$", "USD"]),
        // A price, and no rate of exchange.
        ("The rate fell from $1.35 to $1.30 US.", ["USD", "USD"]),
        ("The rate was $100 to $136 Canadian.", ["CAD", "CAD"]),
        ("The room rate is US$80 to $100 a night.", ["USD", "USD"]),
        ("The bank cut its rate, and shares rose from US$20 to $30.", ["USD", "USD"]),
        ("The rate was US$1 million to $2 million.", ["USD", "USD"]),
        // Other words with a verb of change in them.
        ("On the New York Stock Exchange, Orex rose from US$20 to $30.", ["USD", "USD"]),
        ("The price is unchanged at US$20 to $30.", ["USD", "USD"]),
        ("The convertible costs US$20 to $30 a day.", ["USD", "USD"]),
        // A sentence that ends in a short form or a bracket, or with its line, is
        // read on.
        ("The plan changed in Jan. It costs $20 to $30 US.", ["$", "USD"]),
        ("The plan has changed (again). It costs $20 to $30 US.", ["$", "USD"]),
        ("Prices have changed\nTickets cost $20 to $30 US.", ["$", "USD"]),
        // With a dash the range is on one line.
        ("It cost US$70-\n$80.", ["USD", "$"]),
    ] {
        assert_eq!(marks(text), want, "{text}");
    }
    let forms = "change changed changes changing convert converted converting converts exchanged exchanging \
                 swap swapped swapping swaps Swapped";
    for verb in forms.split_whitespace() {
        assert_eq!(marks(&format!("They {verb} $100 to $136 Canadian.")), ["$", "CAD"], "{verb}");
    }
    assert_eq!(marks("On the stock exchange it rose $100 to $136 Canadian."), ["CAD", "CAD"]);
    // The words are read from 100 bytes before the first amount on, and none
    // of them in part.
    let far = |word: &str, count| format!("The {word}{:count$}US$1 to $1.30.", "");
    assert_eq!(marks(&far("rate", 96)), ["USD", "$"]);
    assert_eq!(marks(&far("corporate", 96)), ["USD", "USD"]);
    assert_eq!(marks(&far("rate", 97)), ["USD", "USD"]);
    assert_eq!(marks("It cost $10 to $20 to $30 US."), ["USD"; 3]);
    assert_eq!(marks("It cost US$10 to $20 to $30."), ["USD"; 3]);
}

#[test]
fn amounts_that_agree_say_the_currency_of_the_bare_ones() {
    for (text, want) in [
        ("A$50 for one and $20 for two.", "AUD"),
        ("A$50, A$60 and 70 AUD, and $20.", "AUD"),
        ("The levy is 50,000 Australian dollars, or $2 a day.", "AUD"),
        ("It made 3 million New Zealand dollars. Then it made $4.", "NZD"),
        ("Exports of AUD15 billion rose by $2 billion.", "AUD"),
        // Euros say nothing of a dollar, and no amount is bare.
        ("A$50, 7 euros and $20.", "AUD"),
        ("7 euros and $20.", ""),
        ("\u{A3}5, A$50 and $20.", "AUD"),
        ("50 EGP (\u{A3}2), A$50 and $20.", "AUD"),
        ("HK$50 and $20.", "HKD"),
        ("5Australian dollars and $20.", ""),
        ("EUR15 billion and $20.", ""),
        // `R$` is a sign of its own.
        ("R$50 and $20.", ""),
        ("A$50 and A$60.", "AUD"),
        ("$50 and $60.", ""),
        // Two currencies, or a bare one before the first.
        ("A$50, NZ$60 and $20.", ""),
        ("$20 for one and A$50 for two.", ""),
        ("Levy of $50,000. The levy of A$50,000 is new. $5 is not.", ""),
        ("5 Canadian dollars for one, $20 for two and C$50 for three.", "CAD"),
        ("US$50 for one and 60 Canadian dollars and $20.", ""),
        // One that is not sure counts against the others, and alone it says
        // nothing.
        ("A$50, $7 million USD over five years and $20.", ""),
        ("A$50, $7 million US players and $20.", ""),
        ("A$50, $7 million Australian players and $20.", "AUD"),
        ("A$50, $4,000 cad. It cost $20.", ""),
        ("A$50, \u{A5}500 in CNY for it and $20.", "AUD"),
        ("$7 million Canadian players and $20.", ""),
        // Words that are no amounts.
        ("The Australian dollar fell. It cost A$5 and $20.", "AUD"),
        ("The Australian dollar fell. It cost $20.", ""),
        ("Many Canadian dollars were spent, $20 of them.", ""),
        ("It made 5 million NonAustralian dollars and $20.", ""),
    ] {
        assert_eq!(dollars(text), want, "{text}");
    }
    for scale in ["hundred", "thousand", "million", "billion", "trillion", "bn", "mn"] {
        assert_eq!(dollars(&format!("It made five {scale} Australian dollars and $20.")), "AUD", "{scale}");
        assert_eq!(dollars(&format!("It made AUD5 {scale} and $20.")), "AUD", "{scale}");
    }
}

#[test]
fn a_code_or_a_sign_with_letters_is_an_amount_when_it_looks_like_one() {
    for (text, want) in [
        ("It made AUD15bn and $20.", "AUD"),
        ("It made AUD1,500 and $20.", "AUD"),
        ("It cost AUD15.50 and $20.", "AUD"),
        ("It cost AUD 15 and $20.", "AUD"),
        ("The part CAD500 costs $20.", ""),
        ("Buy the bond LRD2025. It costs $20.", ""),
        ("It is the AUD15. It costs $20.", ""),
        ("The part XAUD15.50 costs $20.", ""),
        ("It cost $A40, and $20 for a child.", "AUD"),
        ("It cost $US40 million, and $20 for a child.", "USD"),
        ("It cost CDN$40, and $20 for a child.", "CAD"),
        ("It cost Cdn$40, and $20 for a child.", "CAD"),
        ("It cost CAN$1.5 million, and $20 for a child.", "CAD"),
        ("The part XCDN$40 costs $20.", ""),
        ("AUD million is no amount, and AUDx5 is none. It costs $20.", ""),
        ("The part 7$A40 costs $20.", ""),
        ("It cost $R40, $Q40 or $A, and $20 for a child.", ""),
        ("It is CDN$ and $20.", ""),
    ] {
        assert_eq!(dollars(text), want, "{text}");
    }
}

#[test]
fn an_amount_that_is_another_one_again_is_not_in_its_currency() {
    let deal = |rest: &str| format!("It paid C$50 million{rest} for it, and $5.");
    for rest in [
        " ($38 million)",
        " [$38 million]",
        " (about $38 million)",
        " (then worth $38 million)",
        " (approx. $38 million)",
        " (approx $38 million)",
        " (~$38 million)",
        " (= $38 million)",
        " (i.e. $38 million)",
        " (\u{20AC}30 million, $38 million)",
        " (\u{20AC}30 million and $38 million)",
        " (\u{20AC}30 million; about $38 million)",
        " (\u{20AC}30 million and about $38 million)",
        " (EUR30 million, $38 million)",
        " = \u{20AC}30 million = $38 million",
        " (roughly $38 million at today's rate)",
        " (worth $38 million at the time)",
        " (more than $38 million)",
        ", about $38 million,",
        ", or $38 million,",
        ", equivalent to $38 million,",
        ", which is $38 million,",
        ", or $38 million at the current rate,",
        " or about $38 million,",
        " - $38 million -",
        " \u{2014} $38 million \u{2014}",
        " = $38 million",
        " \u{2248} $38 million",
        "/$38 million,",
        " deal ($38 million)",
        " deal in May ($38 million)",
        " deal, worth $38 million,",
        " (which is $38 million)",
        " (now $38 million)",
        " (currently $38 million)",
        " (about $38 million before tax)",
        " (about $38 million, after tax)",
        ", or $38 million before tax",
        " (nearly $38 million)",
        " (close to $38 million)",
        " (slightly more than $38 million)",
        " (a little under $38 million)",
        " (converted: $38 million)",
        " (US equivalent $38 million)",
        " (in U.S. dollars, $38 million)",
        " (in American money $38 million)",
        ", the equivalent of $38 million,",
        ", or the equivalent of $38 million,",
        ", which was worth $38 million,",
        ", that is $38 million,",
        ", close to $38 million,",
        ", or $38 million in cash,",
        ", about $38 million to a rival",
        " - about $38 million -",
        " \u{2013} or $38 million \u{2013}",
        " \u{2014} about $38 million,",
        "/$38 million a day",
        " is about $38 million,",
        " was worth $38 million,",
        " equals $38 million,",
        " converts to $38 million,",
        " translates to about $38 million,",
        " was about $38 million,",
        " (almost $38 million)",
        " (approximately $38 million)",
        " (around $38 million)",
        " (just $38 million)",
        " (just over $38 million)",
        " (a little less than $38 million)",
        ", about $38 million by 2030",
        ", about $38 million from a rival",
        ", about $38 million after tax",
        ", equal to $38 million,",
        " (at about $38 million)",
        " (about $38 million in new dollars)",
        " (about $38 million in old money)",
        " (about $38 million at the old rates)",
        " (about $38 million in its own currency)",
        " (about $38 million at the old bank rate)",
        // Whatever follows it in the bracket.
        " ($38 million for seniors)",
        " ($38 million a year ago)",
        " ($38 million in 2009)",
        " ($38 million, at today's rate)",
        " ($38 million at 5 shops at the going rate)",
        " (or $38 million with a card)",
        " (\u{20AC}30 million, $38 million in 2009)",
        " ($38 million",
        " an hour ($38 million an hour)",
        // A line break is a space.
        "\n($38 million)",
        "\r\n($38 million)",
        " (about\n$38 million)",
        " deal\nin May ($38 million)",
        " deal\nin\nMay ($38 million)",
        " deal,\nworth $38 million,",
    ] {
        let text = deal(rest);
        assert_eq!(again(&text), ["$38 million not CAD"], "{text}");
        assert_eq!(dollars(&text), "", "the C is written: {text}");
    }
    for rest in [
        // Other words are before it in the bracket.
        " (in 1999 $38 million)",
        " (up from $38 million)",
        " (\u{20AC}30 million-$38 million)",
        // They are two amounts.
        " or $38 million,",
        ", or $38 million a day,",
        ", then $38 million,",
        ", $38 million,",
        ", now $38 million,",
        ", in $38 million,",
        " is $38 million,",
        "- about $38 million",
        " - $38 million",
        "-$38 million-",
        " and $38 million,",
        " deal, or $38 million,",
        " deal with a rival in May, worth $38 million,",
        ", worth twice the $38 million,",
        // They are too far from each other.
        " deal with a rival ($38 million)",
        // An empty line is between them.
        "\n\n($38 million)",
        " deal\r\n \r\n($38 million)",
        " (about\n\n$38 million)",
        ". It rained ($38 million)",
        " equivalent equivalent equivalent equivalent equivalent equivalent to $38 million,",
    ] {
        let text = deal(rest);
        assert_eq!(again(&text), [""; 0], "{text}");
        assert_eq!(dollars(&text), "CAD", "{text}");
    }
    for (text, want) in [
        ("It paid $38 million (C$50 million).", &["$38 million not CAD"][..]),
        ("It paid 50 million Canadian dollars ($38 million).", &["$38 million not CAD"]),
        ("It paid AUD50 million ($38 million).", &["$38 million not AUD"]),
        ("It paid AUD50 million, or $38 million, for it.", &["$38 million not AUD"]),
        ("It paid C$5 (US$4, $6).", &["$6 not CAD", "$6 not USD"]),
        ("It paid \u{20AC}5 (A$8, $6).", &["$6 not AUD"]),
        ("It paid C$5 ($4) for one and C$7 ($6) for two.", &["$4 not CAD", "$6 not CAD"]),
        ("It paid 5 GBP (6 pounds).", &["6 pounds not GBP"]),
        ("It paid C$5 ($4 and $3, up from $2).", &["$4 not CAD", "$3 not CAD"]),
        ("It paid C$5 ($4) and $3.", &["$4 not CAD"]),
        ("It paid C$5 ($4\n\n$3).", &["$4 not CAD"]),
        ("It paid C$5 ($4,\nabout\n$3).", &["$4 not CAD", "$3 not CAD"]),
    ] {
        assert_eq!(again(text), want, "{text}");
    }
}

/// An amount again has another currency, also when no other has its sign.
#[test]
fn an_amount_again_is_one_in_any_currency() {
    let rows = |text: &str| {
        let (money, marks) = read(text);
        let shown = Shown::of(text, &money, &marks);
        (0..marks.len()).filter(|&row| shown.is_again(row)).collect::<Vec<_>>()
    };
    assert_eq!(rows("It paid \u{20AC}5 ($6), C$5 ($4) and $7."), [1, 3]);
    assert_eq!(rows("It paid 5 Canadian dollars ($4) and $7."), [0]);
    assert_eq!((rows("It paid $5 (\u{A3}4)."), rows("It paid $5 ($4).")), (vec![], vec![]));
}

/// An amount again with its own words is written, and the text has two
/// currencies.
#[test]
fn an_amount_again_can_say_its_currency() {
    let text = "It paid C$50 million, worth $38 million in U.S. dollars, for it, and $5.";
    assert_eq!((marks(text), again(text)), (vec!["CAD".into(), "USD".into(), "$".into()], vec![]));
    assert_eq!(dollars(text), "");
}

/// The text between two amounts that are one is of 48 bytes at the most.
#[test]
fn the_amounts_that_are_one_are_near_each_other() {
    let gap = |word: &str| format!(" {word} about about about about some nearly worth ");
    assert_eq!((gap("some").len(), gap("about").len()), (48, 49));
    let text = |word: &str| format!("It paid C$5{}$38, and $5.", gap(word));
    assert_eq!(again(&text("some")), ["$38 not CAD"]);
    assert_eq!(again(&text("about")), [""; 0]);
}

#[test]
fn the_shared_signs_are_those_the_countries_share() {
    let mut currencies: BTreeMap<char, BTreeSet<Currency>> = BTreeMap::new();
    for (sign, currency) in REGION_CONFIGS.iter().filter_map(|row| row.3) {
        currencies.entry(sign).or_default().insert(currency);
    }
    let shared: BTreeSet<char> = currencies.into_iter().filter(|(_, of)| of.len() > 1).map(|(s, _)| s).collect();
    assert_eq!(shared, SHARED_SIGNS.into());
}

#[test]
fn a_sign_in_a_country_is_its_own_currency() {
    let of = |sign, country| {
        let country = RegionCode::parse(country).unwrap();
        currency_in(sign, country).map(|c| c.to_string())
    };
    for (sign, country, want) in [
        ('$', "AU", Some("AUD")),
        ('$', "HK", Some("HKD")),
        ('$', "US", Some("USD")),
        ('$', "DE", None),
        ('$', "BR", None),
        ('\u{A3}', "GB", Some("GBP")),
        ('\u{A3}', "AU", None),
        ('\u{A5}', "CN", Some("CNY")),
        ('\u{A3}', "EG", Some("EGP")),
        ('\u{A3}', "SY", Some("SYP")),
        ('\u{A3}', "SS", Some("SSP")),
        ('\u{20A8}', "IN", Some("INR")),
        ('\u{20A8}', "PK", Some("PKR")),
        ('$', "PK", None),
        ('\u{20A8}', "GB", None),
    ] {
        assert_eq!(of(sign, country).as_deref(), want, "{sign} {country}");
    }
}

#[test]
fn another_country_with_the_sign_is_a_rival() {
    let rival =
        |sign, own: &str, country| is_rival(sign, Currency::parse(own).unwrap(), RegionCode::parse(country).unwrap());
    assert!(rival('$', "AUD", "US") && rival('$', "MXN", "US") && rival('$', "MXN", "CL"));
    assert!(rival('\u{20A8}', "INR", "PK") && rival('\u{A3}', "GBP", "EG"));
    // Its own country, one with another sign, and one with a peso.
    for (own, country) in [("AUD", "AU"), ("AUD", "KI"), ("AUD", "DE"), ("AUD", "BR"), ("AUD", "CL")] {
        assert!(!rival('$', own, country), "{own} {country}");
    }
    assert!(rival('$', "BBD", "BM") && rival('$', "BMD", "BB"));
    for peso in ["AR", "CL", "CO", "CU", "MX", "UY"] {
        assert!(!rival('$', "CAD", peso), "{peso}");
    }
}

/// The currencies of a run are collected once, and not for each of its amounts.
#[test]
fn a_run_of_amounts_is_read_once() {
    let looked_up = |text: &str| {
        let (money, marks) = read(text);
        LOOKED_UP.with(|count| count.set(0));
        let shown = Shown::of(text, &money, &marks);
        (money.spans.len(), shown.not_in.len(), LOOKED_UP.with(|count| count.get()))
    };
    let run = |inside: &str| looked_up(&format!("A$1 ({})", vec![inside; 500].join(", ")));
    assert_eq!(run("$2"), (501, 500, 501));
    assert_eq!(run("$2, A$3, NZ$4"), (1501, 1000, 1501));
}

/// A number and the words of a rate are looked for near the amount.
#[test]
fn a_text_without_an_end_is_not_read_for_each_amount() {
    let bytes = |text: &str| {
        let (money, marks) = read(text);
        BYTES.with(|count| count.set(0));
        Shown::of(text, &money, &marks);
        BYTES.with(|count| count.get())
    };
    for (first, again) in
        [("", "5 dollars or about 4 dollars at x "), ("$5 ", "U.S.dollar"), ("$5 ", "\u{E9}US dollar ")]
    {
        let looked = [100, 1000].map(|times| bytes(&format!("{first}{}", again.repeat(times))));
        assert!(looked[0] > 0 && looked[1] < 11 * looked[0], "{again}: {looked:?}");
    }
    // The words of a rate are near, and a cut in a letter is none.
    let far = |word: &str| format!("It paid C$5, about $4 at {word} rate, and $5.");
    assert_eq!(again(&far(&"x".repeat(43))), ["$4 not CAD"]);
    assert_eq!(again(&far(&"x".repeat(44))), [""; 0]);
    assert_eq!(again(&far(&"\u{E9}".repeat(30))), [""; 0]);
}

/// A text of many amounts is read in time that grows with its length.
#[test]
fn many_amounts_are_read_quickly() {
    let text = "It cost A$1,234 and 5 Canadian dollars (AUD15, and $7), or ($8, $9 ".repeat(20_000);
    let start = std::time::Instant::now();
    let (money, marks) = read(&text);
    let shown = Shown::of(&text, &money, &marks);
    assert_eq!((shown.carried('$'), shown.not_in.len()), (Err(Undecided::WrittenDisagree), 0));
    assert!(start.elapsed().as_secs() < 20, "{:?}", start.elapsed());
}

#[test]
fn an_explicit_prefix_belongs_to_the_second_amount_only() {
    for (second, iso) in [("$US30", "USD"), ("$A30", "AUD"), ("$CA３０", "CAD"), ("Cdn$30", "CAD")] {
        for text in [
            format!("It rose $20 to {second}."),
            format!("It rose $20-{second}."),
            format!("Between $20 and {second}."),
        ] {
            assert_eq!(marks(&text), ["$", iso], "{text}");
        }
    }
    assert_eq!(marks("It cost $A20 to $30."), ["AUD", "AUD"]);
}

#[test]
fn canadian_prices_following_a_us_price() {
    for join in ["/", " and ", " or ", " plus "] {
        let text = format!("It cost $20 US{join}Cdn$26.");
        assert_eq!(marks(&text), ["USD", "CAD"], "{text}");
    }
}
