//! The chain from the words of a document to its country and its money, on
//! made-up texts.

use std::sync::OnceLock;

use turbo_analysis::{Analyzer, Document, Ix, Layer, ViewId};
use turbo_analysis_layers::{Entities, Money, Regions};
use turbo_geo::{
    BundledGazetteer, Locations, NameFinder, PLACES, PopulationPriorGeocoder, REGION_MARGIN, document_region_steps,
};
use turbo_glossary::ImageBuf;
use turbo_tokenize::uax29::UntypedWordTokenizer;

fn run(text: &str) -> Document {
    static CHAIN: OnceLock<Analyzer> = OnceLock::new();
    let chain = CHAIN.get_or_init(|| {
        let cities = BundledGazetteer::get();
        let image = Box::leak(Box::new(ImageBuf::copy_from(&cities.name_image().unwrap())));
        let steps = Analyzer::builder().add(UntypedWordTokenizer::default());
        let names = NameFinder::from_bytes(image.bytes()).unwrap();
        document_region_steps(steps, names, PopulationPriorGeocoder::new(cities)).build().unwrap()
    });
    let mut doc = Document::new(text);
    chain.run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
    doc
}

/// The country that leads the vote by the margin of the chain.
fn winner(doc: &Document) -> Option<String> {
    let vote = doc.get::<Regions>().unwrap().winner(REGION_MARGIN).unwrap();
    vote.map(|v| v.country_code.as_str().to_string())
}

fn votes(doc: &Document) -> Vec<(String, f64)> {
    let share = |share: f64| (share * 1000.0).round() / 1000.0;
    doc.get::<Regions>().unwrap().iter().map(|v| (v.country_code.as_str().to_string(), share(v.share))).collect()
}

fn currencies(doc: &Document) -> Vec<String> {
    doc.get::<Money>().unwrap().currency.iter().map(|c| c.as_str().to_string()).collect()
}

#[track_caller]
fn check(text: &str, country: Option<&str>, money: &[&str]) {
    let doc = run(text);
    assert_eq!((winner(&doc).as_deref(), currencies(&doc)), (country, money.iter().map(|m| m.to_string()).collect()));
}

#[test]
fn a_text_without_a_place_keeps_us_dollars() {
    check("The repair cost $900 and took a week.", None, &["USD"]);
    check("", None, &[]);
}

#[test]
fn the_places_of_one_country_say_the_currency() {
    // A country, a region and a city, each alone and together.
    check("The harvest in Australia sold for $4 million.", Some("AU"), &["AUD"]);
    check("A farm in Queensland sold for $4 million.", Some("AU"), &["AUD"]);
    check("A house in Melbourne sold for $4 million.", Some("AU"), &["AUD"]);
    check("Canada: a mill in Ontario near Toronto sold for $4 million.", Some("CA"), &["CAD"]);
}

#[test]
fn a_nationality_word_alone_says_the_currency() {
    check("The Australian government will pay $4 million.", Some("AU"), &["AUD"]);
    check("Order French fries for $4.", None, &["USD"]);
}

#[test]
fn two_countries_without_a_clear_first_change_nothing() {
    let doc = run("Australia and Canada share the cost of $4 million.");
    assert_eq!(votes(&doc), [("AU".into(), 0.5), ("CA".into(), 0.5)]);
    assert_eq!((winner(&doc), currencies(&doc)), (None, vec!["USD".to_string()]));
    // Three of one country against one of the other do.
    check("Australia and Canada share it. Australia pays $4 million, in Australia.", Some("AU"), &["AUD"]);
}

#[test]
fn an_amount_that_says_its_currency_keeps_it() {
    check(
        "Australia pays US$5 million, A$6 million, 7 euros and $8 million.",
        Some("AU"),
        &["USD", "AUD", "EUR", "AUD"],
    );
    check("Canada pays A$6 million and $8 million.", Some("CA"), &["AUD", "CAD"]);
}

#[test]
fn the_family_name_of_a_person_is_no_vote() {
    // Windsor is a city in Canada, Jordan and Chad are countries.
    let text = "Kevin Windsor lost his house in Queensland. Chad Jordan, a neighbour, lent him $900.";
    let doc = run(text);
    assert_eq!(votes(&doc), [("AU".to_string(), 1.0)]);
    assert_eq!(currencies(&doc), ["AUD"]);
    check("Kevin Windsor wants $900 from Chad.", None, &["USD"]);
}

#[test]
fn a_nationality_word_weighs_less_than_a_country() {
    let doc = run("Australia met a Canadian team.");
    // 0.95 and 0.70.
    assert_eq!(votes(&doc), [("AU".to_string(), 0.576), ("CA".to_string(), 0.424)]);
}

#[test]
fn a_region_has_no_coordinates_of_a_city_elsewhere() {
    // The table has a Florida in Uruguay and an Armenia in Colombia.
    let doc = run("They moved from Armenia to Florida, and then to Boston and Singapore.");
    let locations = doc.get::<Locations>().unwrap();
    let names: Vec<&str> = locations.entry.iter().map(|e| e.name()).collect();
    assert_eq!(names, ["Boston", "Singapore"]);
    let countries: Vec<String> = votes(&doc).into_iter().map(|v| v.0).collect();
    assert_eq!(countries, ["US", "AM", "SG"]);
}

#[test]
fn both_layers_of_names_are_there() {
    let doc = run("We live in Sydney, Australia.");
    let names = |entities: &Entities| -> Vec<String> {
        (0..entities.len())
            .map(|i| doc.text(ViewId::SOURCE)[entities.spans.get(Ix::new(i as u32)).range()].to_string())
            .collect()
    };
    assert_eq!(names(doc.get_key(&PLACES).unwrap()), ["Sydney"]);
    assert_eq!(names(doc.get::<Entities>().unwrap()), ["Sydney", "Australia"]);
}
