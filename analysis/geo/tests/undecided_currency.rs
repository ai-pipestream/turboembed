//! Why an amount of a made-up text gets no currency, and what of a text makes
//! it so.

use std::sync::OnceLock;

use turbo_analysis::{Analyzer, Document};
use turbo_analysis_layers::{CountryEvidence, CurrencySource, Money, MoneySources, RegionCode};
use turbo_geo::{BundledGazetteer, NameFinder, PopulationPriorGeocoder, document_region_steps_with};
use turbo_glossary::ImageBuf;
use turbo_numeric::DocumentMoneyAnnotator;
use turbo_tokenize::uax29::UntypedWordTokenizer;

fn run_with(money: DocumentMoneyAnnotator, text: &str) -> Document {
    static NAMES: OnceLock<ImageBuf> = OnceLock::new();
    let cities = BundledGazetteer::get();
    let image = NAMES.get_or_init(|| ImageBuf::copy_from(&cities.name_image().unwrap()));
    let steps = Analyzer::builder().add(UntypedWordTokenizer::default());
    let names = NameFinder::from_bytes(image.bytes()).unwrap();
    let chain = document_region_steps_with(steps, names, PopulationPriorGeocoder::new(cities), money).build().unwrap();
    let mut doc = Document::new(text);
    chain.run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
    doc
}

fn step() -> DocumentMoneyAnnotator {
    DocumentMoneyAnnotator::new()
}

fn home(code: &str) -> DocumentMoneyAnnotator {
    step().with_home(RegionCode::parse(code).ok())
}

/// Each amount as its currency, or as `open` with the reason and its country.
fn amounts(money: DocumentMoneyAnnotator, text: &str) -> Vec<String> {
    let doc = run_with(money, text);
    let sources = doc.get::<MoneySources>().unwrap();
    let currencies = doc.get::<Money>().unwrap().currency.iter();
    let row = |(currency, why): (&turbo_analysis_layers::Currency, &Option<turbo_analysis_layers::Undecided>)| {
        let Some(why) = why else { return currency.to_string() };
        why.country().map_or(format!("open {}", why.name()), |country| format!("open {} {country}", why.name()))
    };
    currencies.zip(&sources.undecided).map(row).collect()
}

/// The last amount.
fn last(text: &str) -> String {
    amounts(step(), text).pop().unwrap()
}

#[test]
fn each_open_amount_has_the_reason_of_its_text() {
    let mine = "Australians paid A$90 for it. Perth has one.";
    for (text, why) in [
        ("It cost $5 in Perth, Australia.", "open none-written"),
        ("It cost $5, said Australians in Perth, and then A$6.", "open bare-first"),
        ("Australians in Perth paid A$90, NZ$5 and $6.", "open written-disagree"),
        // Another currency that is not sure.
        ("Australians paid A$90 for it. Perth gets $7 million USD over five years and $3.", "open written-disagree"),
        ("Australians paid A$90 for it. In Perth it cost $4,000 cad. It has $5.", "open written-disagree"),
        ("Australians in Perth paid US$90 and $6.", "open only-us-dollars"),
        ("Australians in Perth paid A$90 ($60).", "open said-twice"),
        ("Australians in Perth paid A$90 ($60). It has $5.", "open said-twice"),
        ("Australians paid A$90\n($60). Perth has one.", "open said-twice"),
        ("Australians paid A$90 an hour ($60 an hour in 2009). Perth has one.", "open said-twice"),
        ("Australians in Perth paid \u{20AC}50 million ($65 million).", "open said-twice"),
        ("Australians paid A$90 for it. Perth has one, France and the French two, and it cost $5.", "open places"),
        ("A farmer in Perth paid A$90 for it and $5.", "open places"),
        ("Australians in Perth paid A$90 for it and $5, said the French in France.", "open places"),
        ("Australians in Perth paid A$90 for it and $5, said Canada.", "open other-country CA"),
        ("PERTH, March 4 (Reuters) - Australians in Sydney paid A$90 for it and $5.", "open agency"),
        ("PERTH, Australia (CNN) -- Australians in Sydney paid A$90 for it and $5.", "open foreign-dateline"),
    ] {
        let given: Vec<String> = amounts(step(), text);
        assert!(given.iter().any(|a| a == why), "{text} {given:?}");
    }
    assert_eq!(last(&format!("{mine} It has $5.")), "AUD");
    // The country with the most names and signs in the text.
    assert_eq!(last(&format!("{mine} It has $5. Fiji and Canada, NZ, NZ.")), "open other-country NZ");
    assert_eq!(
        last(&format!("{mine} It has $5. The NZ and the U.S. Treasury, the Pentagon.")),
        "open other-country US"
    );
    let written = step().with_least_source(CurrencySource::Written);
    assert_eq!(amounts(written.clone(), &format!("{mine} It has $5.")), ["AUD", "open least-source"]);
    assert_eq!(amounts(written.with_home(RegionCode::parse("AU").ok()), "It has $5."), ["open least-source"]);
    let one = step().with_least_source(CurrencySource::Written);
    assert_eq!(amounts(one, "It cost A$90 and $5."), ["AUD", "open least-source"]);
    assert_eq!(amounts(home("DE"), "It has $5."), ["open home-country"]);
    // With both, that of the agency.
    let both = format!("PERTH, Australia (Reuters) - {mine} It has $5.");
    assert_eq!(amounts(step(), &both), ["AUD", "open agency"]);
    // The credit and the dateline say nothing of the reason that a home or a
    // least source above the text's own gives.
    for head in ["PERTH, March 4 (Reuters) - ", "PERTH, Australia (CNN) -- ", ""] {
        let text = format!("{head}{mine} It has $5.");
        let high = step().with_least_source(CurrencySource::Given);
        assert_eq!(amounts(home("GB"), &text), ["AUD", "open home-country"], "{head}");
        assert_eq!(amounts(home("GB").with_least_source(CurrencySource::Vote), &text)[0], "AUD", "{head}");
        assert_eq!(amounts(high, &text), ["AUD", "open least-source"], "{head}");
        let written = home("AU").with_least_source(CurrencySource::Written);
        assert_eq!(amounts(written, &text), ["AUD", "open least-source"], "{head}");
    }
    assert_eq!(amounts(step(), "It has $5 pesos."), ["open words"]);
}

/// Words that say another money leave the amount open, whatever the home.
#[test]
fn the_home_decides_no_amount_whose_words_say_another_money() {
    for (words, want) in [
        ("$20 in USD", "USD"),
        ("$20 [USD]", "USD"),
        ("$20 us dollars", "USD"),
        ("$20 in US currency", "USD"),
        ("$500 Mexican pesos", "MXN"),
        ("$20 New Taiwan dollars", "TWD"),
        ("$20 Singaporean dollars", "SGD"),
        ("$20 US this year", "USD"),
        ("$5 million US players", "open words"),
        ("$5 million Australian players", "AUD"),
        ("$20 NZ", "open words"),
        ("$500 pesos", "open words"),
        ("$20 euros", "open words"),
        ("$20 EUR", "open words"),
        ("$20 Martian dollars", "open words"),
        ("$9 US Weekly magazine", "open words"),
        ("$4,000 CAD/CAM system", "open words"),
        ("$4,000 cad/cam system", "AUD"),
        ("$50 cad dollars", "CAD"),
        ("$4,000 cad", "open words"),
        ("$40,000 USD/year", "USD"),
        ("$20", "AUD"),
    ] {
        assert_eq!(amounts(home("AU"), &format!("The hat cost {words}.")), [want], "{words}");
        // Nor do the other amounts of the text.
        let text = format!("Australians in Perth paid A$90. In Sydney the hat cost {words}.");
        assert_eq!(last(&text), want, "{words}");
    }
    assert_eq!(amounts(home("AU"), "It has a $20 American and Canadian hat."), ["AUD"]);
    assert_eq!(amounts(home("AU"), "It cost $20 US and $30 Canadian."), ["USD", "CAD"]);
    assert_eq!(amounts(home("AU"), "It cost $20 to $30 US."), ["USD", "USD"]);
    assert_eq!(amounts(home("AU"), "Oil is US$70-$80 a barrel."), ["USD", "USD"]);
    assert_eq!(amounts(home("AU"), "It cost $20 to\n$30 US."), ["USD", "USD"]);
    assert_eq!(amounts(home("AU"), "The rate was US$1 to $1.30."), ["USD", "AUD"]);
    assert_eq!(amounts(home("AU"), "The room rate is US$80 to $100 a night."), ["USD", "USD"]);
    assert_eq!(amounts(step(), "Rent: $900 USD\nFood: $300"), ["USD", "open only-us-dollars"]);
    assert_eq!(amounts(home("US"), "It cost $100 or $130 Canadian."), ["USD", "CAD"]);
    assert_eq!(amounts(home("US"), "He paid $5 Australian\nShiraz is cheap."), ["open words"]);
    assert_eq!(amounts(home("MX"), "It cost $500 pesos and 50 dollars."), ["MXN", "open words"]);
}

/// A credit away from the dateline, too.
#[test]
fn a_credit_of_an_agency_or_a_dateline_abroad_leaves_the_sign_open() {
    let story = "Shares of the Australian miner Orex rose to A$14.20. Iron ore in Perth rose to $118.";
    let summary = "Orex jumps\n* Shares up 2 percent\n* Deal with a mill\n* More to come\n";
    for text in [
        format!("{summary}PERTH, March 4 (Reuters) - {story}"),
        format!("Orex jumps\n\nA deal\n\nBy Jane Doe\n\nMarch 4, 2011\n\nPERTH, March 4 (Reuters) - {story}"),
        format!("(Reuters)\n{story}"),
        format!("By Jane Doe, Associated Press\n{story}"),
        format!("{story}\nCopyright 2011 The Associated Press."),
        format!("PERTH, March 4 [Reuters] - {story}"),
        format!("PERTH, March 4 (Reuters) {story}"),
        format!("PERTH, Australia (AP) {story}"),
        format!("REUTERS - {story}"),
        format!("{story}\n(Reporting by Jane Doe; Editing by John Roe)"),
    ] {
        assert_eq!(last(&text), "open agency", "{text}");
    }
    for text in [format!("PERTH, Australia (CNN) -- {story}"), format!("PERTH (Australia) - {story}")] {
        let doc = run_with(step(), &text);
        let evidence = doc.get::<CountryEvidence>().unwrap();
        assert_eq!((evidence.foreign_dateline, evidence.international_agency, evidence.dateline), (true, false, None));
        assert_eq!(last(&text), "open foreign-dateline", "{text}");
        assert_eq!(amounts(home("AU"), &text), ["AUD", "AUD"], "{text}");
        // It says nothing of another sign.
        assert_eq!(last(&format!("{text} It is \u{A3}5.")), "open none-written", "{text}");
    }
    for text in [
        format!("PERTH, March 4 - {story}"),
        format!("Australian Federal Police (AFP) - {story}"),
        format!("(ASX: ORX, Reuters: ORX.AX) - {story}"),
        format!("Accounts payable (AP) - {story}"),
        // The staff of any newsroom, and the credit of a picture.
        format!("{story}\n(Reporting by Jane Doe in Perth and Ann Lee in\nSydney)"),
        format!("{story}\n(Reporting by Jane Doe, AAP)"),
        format!("{story}\n(Writing by hand is dying out.)"),
        format!("{story}\nJane Doe/Reuters"),
    ] {
        assert_eq!(last(&text), "AUD", "{text}");
    }
}

#[test]
fn the_state_behind_a_city_is_american_or_one_of_the_text() {
    let bare = |rest: &str| last(&format!("Australian miner Orex paid A$90 for each. Perth has one. {rest}"));
    for (rest, want) in [
        ("The shop is in Moline, IL. It asks $65.", "open other-country US"),
        ("The shop is in Plano, TX. It asks $65.", "open other-country US"),
        ("The shop in Bethesda, MD 20814 asks $65.", "open other-country US"),
        ("The shop in Edmond, OK 73034 asks $65.", "open other-country US"),
        // A city that the table has in America.
        ("The shop in Vancouver, WA, asks $65.", "open other-country US"),
        ("The shop in Port Angeles, WA, asks $65.", "open other-country US"),
        // Behind a city, and not behind a person.
        ("The shop in Bethesda, MD, asks $65.", "open other-country US"),
        ("The shop in Edmond, OK asks $65.", "open other-country US"),
        ("Shops of Baltimore, MD, ask $65.", "open other-country US"),
        ("Tony Houston, MD, asks $65.", "AUD"),
        ("Fine, OK, it has $65.", "AUD"),
        ("The shop in Rush, PA to the north asks $65.", "AUD"),
        ("Jane Doe, PA to the minister, asks $65.", "AUD"),
        ("Jane Doe, MD, asks $65.", "AUD"),
        ("The shop in Perth, WA, asks $65.", "AUD"),
        ("The shop is in Perth, WA. It asks $65.", "AUD"),
        ("The shop in Port Hedland, WA, asks $65.", "AUD"),
        ("The shop in Margaret River, WA, asks $65.", "AUD"),
        ("The shops of NSW, WA and Tasmania ask $65.", "AUD"),
        ("The shop in Perth, WA 6004 asks $65.", "AUD"),
        ("The shop in Perth, WA 6004, asks $65.", "AUD"),
        ("The shop in Moxville, WA 98032 asks $65.", "open other-country US"),
        ("The shop in Moxville, WA 60040, asks $65.", "open other-country US"),
        ("The shop in Moxville, WA 98032-1234 asks $65.", "open other-country US"),
        ("The shop in Perth, WA 600401 asks $65.", "AUD"),
        ("The shop in Perth, WA 60040th asks $65.", "AUD"),
        // In brackets the letters are those of the words before them.
        ("Western Australia (WA) has two. It asks $65.", "AUD"),
        ("He has multiple sclerosis (MS). It asks $65.", "AUD"),
        ("She is a chartered accountant (CA). It asks $65.", "AUD"),
        ("The shop in Adelaide, SA, asks $65.", "AUD"),
    ] {
        assert_eq!(bare(rest), want, "{rest}");
    }
    // In a dateline, too, when the text does not name another country more.
    let dateline = |text: &str| run_with(step(), text).get::<CountryEvidence>().unwrap().dateline.unwrap().to_string();
    assert_eq!(dateline("PERTH, WA, March 4 - It rained."), "AU");
    assert_eq!(dateline("PERTH, WA, March 4 - It rained in Queensland."), "AU");
    assert_eq!(dateline("PERTH, WA, March 4 - It rained in Ohio and Texas."), "US");
    assert_eq!(dateline("VANCOUVER, WA, March 4 - It rained."), "US");
    assert_eq!(dateline("MOXVILLE, WA, March 4 - It rained."), "US");
    assert_eq!(last("PERTH, WA, March 4 - It asked A$65 or $60, the Australian mayor of the city said."), "AUD");
    // The state says which Perth it is, too.
    let council = "The council of Perth, WA, paid A$90. In Sydney, Australia, it asked $65.";
    assert_eq!(last(council), "AUD");
    let canadian = "Canadian miner Orex paid C$90. Ottawa has one. The shop in Perth, WA, asks $65.";
    assert_eq!(last(canadian), "open other-country AU");
}

/// A large city is a sign of its country where its name can be another thing,
/// from a million people on.
#[test]
fn a_name_in_doubt_counts_by_the_size_of_the_city() {
    let text = |rest: &str| format!("Australians paid A$90 for it. Perth has one. {rest} It has $5.");
    let names = |text: &str| -> Vec<String> {
        let doc = run_with(step(), text);
        let names = &doc.get::<CountryEvidence>().unwrap().names;
        names.iter().map(|n| format!("{} {}+{}-{}", n.country, n.sure, n.doubtful, n.left_out)).collect()
    };
    assert_eq!(names(&text("Orlando said so.")), ["AU 2+0-0", "US 0+1-0"]);
    assert_eq!(last(&text("Orlando said so.")), "open other-country US");
    // A country keeps the name of its currency when its city is that of the
    // text.
    let hamilton = "Auckland and Wellington paid NZ$5 for it, or 4 Canadian dollars in Hamilton. It has $9.";
    assert_eq!(names(hamilton), ["CA 0+1-1", "NZ 2+0-0"]);
    assert_eq!(last(hamilton), "open written-disagree");
}
