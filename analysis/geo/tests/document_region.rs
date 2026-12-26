//! The chain from the words of a document to its country and its money, on
//! made-up texts.

use std::sync::OnceLock;

use turbo_analysis::export::{Codecs, DocumentGraph, ExportError, export, import};
use turbo_analysis::{Analyzer, Document, Ix, Key, Layer, ViewId};
use turbo_analysis_layers::{
    CountryEvidence, CountryNames, CurrencySource, Entities, Money, MoneySources, RegionCode, Regions,
};
use turbo_geo::{
    BundledGazetteer, Locations, NameFinder, PLACES, PopulationPriorGeocoder, REGION_MARGIN, document_region_steps,
    document_region_steps_with,
};
use turbo_glossary::ImageBuf;
use turbo_numeric::DocumentMoneyAnnotator;
use turbo_tokenize::uax29::UntypedWordTokenizer;

/// The chain with `money` as its last step, or the one it has itself.
fn chain(money: Option<DocumentMoneyAnnotator>) -> Analyzer {
    static NAMES: OnceLock<&'static ImageBuf> = OnceLock::new();
    let cities = BundledGazetteer::get();
    let image =
        NAMES.get_or_init(|| Box::leak(Box::new(ImageBuf::copy_from(&BundledGazetteer::get().name_image().unwrap()))));
    let steps = Analyzer::builder().add(UntypedWordTokenizer::default());
    let names = NameFinder::from_bytes(image.bytes()).unwrap();
    let geocoder = PopulationPriorGeocoder::new(cities);
    match money {
        Some(money) => document_region_steps_with(steps, names, geocoder, money),
        None => document_region_steps(steps, names, geocoder),
    }
    .build()
    .unwrap()
}

fn run_with(chain: &Analyzer, text: &str) -> Document {
    let mut doc = Document::new(text);
    chain.run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
    doc
}

fn run(text: &str) -> Document {
    static CHAIN: OnceLock<Analyzer> = OnceLock::new();
    run_with(CHAIN.get_or_init(|| chain(None)), text)
}

/// With a guess of the currency.
fn guess(text: &str) -> Document {
    static CHAIN: OnceLock<Analyzer> = OnceLock::new();
    let least = || DocumentMoneyAnnotator::new().with_least_source(CurrencySource::Vote);
    run_with(CHAIN.get_or_init(|| chain(Some(least()))), text)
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

/// Each amount as `currency source`.
fn decided(doc: &Document) -> Vec<String> {
    let sources = &doc.get::<MoneySources>().unwrap().source;
    currencies(doc).iter().zip(sources).map(|(currency, source)| format!("{currency} {}", source.name())).collect()
}

/// The country of the vote, and that no currency comes of it.
#[track_caller]
fn check(text: &str, country: Option<&str>) {
    let doc = run(text);
    assert_eq!(winner(&doc).as_deref(), country);
    let count = doc.get::<Money>().unwrap().spans.len();
    assert_eq!(decided(&doc), vec!["USD default"; count], "{text}");
}

#[test]
fn a_text_without_a_place_has_no_country() {
    check("The repair cost $900 and took a week.", None);
    check("", None);
}

#[test]
fn the_places_of_a_text_vote_and_decide_no_currency() {
    // A country, a region and a city, each alone and together.
    check("The harvest in Australia sold for $4 million.", Some("AU"));
    check("A farm in Queensland sold for $4 million.", Some("AU"));
    check("A house in Melbourne sold for $4 million.", Some("AU"));
    check("Canada: a mill in Ontario near Toronto sold for $4 million.", Some("CA"));
    check("The Australian government will pay $4 million.", Some("AU"));
    check("Order French fries for $4.", None);
}

/// A story that names another country is not from there.
#[test]
fn a_home_article_with_a_foreign_country_in_it_keeps_its_dollars() {
    for text in [
        "The mill in Ohio will move to Mexico next year, at a cost of $90 million. The Mexican plant opens in May.",
        "A German car costs $50,000.",
        "Our waiter was Canadian. The soup was $9.",
        "The senator voted for $1 billion in arms to Taiwan.",
    ] {
        let doc = run(text);
        assert!(!doc.get::<Regions>().unwrap().is_empty(), "{text}");
        assert!(decided(&doc).iter().all(|d| d == "USD default"), "{text}");
    }
}

#[test]
fn a_country_of_another_notation_changes_no_digits() {
    let amounts = |text: &str| -> Vec<String> {
        let doc = guess(text);
        let money = doc.get::<Money>().unwrap();
        money
            .spans
            .iter()
            .map(|(i, _)| format!("{} {}", money.amount(i).to_plain_string(), money.currency[i.get()]))
            .collect()
    };
    assert_eq!(
        amounts("The Dutch supplier in the Netherlands raised the price to US$45,000 from $5.50."),
        ["45000 USD", "5.50 USD"]
    );
    let german = "German beer from Germany costs $5.50 a glass in Bavaria and $1,000.00 a pallet in Berlin, Germany.";
    assert_eq!(amounts(german), ["5.50 USD", "1000.00 USD"]);
    // Brazil has the sign for its own currency, and the other notation.
    let real = "Brazil and Brazilian banks in Brazil, in Bahia and Sergipe, Brazil, sold it for $50,000.";
    assert_eq!(amounts(real), ["50000 USD"]);
}

#[test]
fn a_document_that_says_its_currency_once_says_it_for_all() {
    let doc = run("A farmer in Australia pays A$50,000 for a truck, $20,000 for a boat, US$5 and 7 euros.");
    assert_eq!(decided(&doc), ["AUD written", "USD default", "USD written", "EUR written"], "two dollars");
}

/// The names that say it have to be in two sentences. One sentence can name one
/// place twice, in more ways than a list has.
#[test]
fn two_sentences_name_the_country_of_the_written_currency() {
    let last = |text: &str| decided(&run(&format!("{text} The boat costs $20,000."))).pop().unwrap();
    for text in [
        "An Australian pays A$50,000 for a truck. It is in Perth.",
        "The truck costs A$50,000! \u{201C}Perth has it.\u{201D} (Australia has two.)",
        "Truck sold in Perth\n\nAn Australian pays A$50,000 for it.",
        "It rained on Jan. 27 and in Orex Corp. Chairman Doe's Perth. An Australian pays A$50,000 for a truck.",
        "SYDNEY, Jan 27 (Agency) - An Australian pays A$50,000 for a truck.",
        "SYDNEY, Jan 27 (Agency) - A farmer in Sydney pays A$50,000 for a truck.",
    ] {
        assert_eq!(last(text), "AUD document", "{text}");
    }
    for who in [
        "A farmer",
        "An Australian in Australia",
        "Canberra, the Australian capital,",
        "A farmer in Perth, on Australia's west coast,",
        "A farmer in Perth, in the state of Western Australia,",
        "A farmer in Perth, WA (Australia),",
        "A farmer in Sydney, N.S.W., Australia,",
        "A farmer in Port Hedland,\nin the north of Australia,",
        "A farmer in Queensland, New South Wales, Tasmania",
        "SYDNEY, Jan 27 (Agency) - A farmer",
        // The dot of a short form ends no sentence.
        "Australian miner Orex said on Jan. 27 that its Perth mine",
        "Orex Corp. Chairman Doe of Perth, an Australian,",
        "Australian miner Orex Ltd. Chief Executive Doe of Perth",
        // Nor does the end of a line, in an address or a headline.
        "Jane Doe\nPerth WA 6000\nAustralia\n\nShe",
        "The Orex Mint\n310 Main Street East\nPerth WA 6004\nAustralia\n\nIt",
        "Truck sold in Perth\nAn Australian",
        // Another country has as many names.
        "A farmer in Perth! France and its French boat! An Australian",
        // The name of a currency is none of its country.
        "It has 5 Australian dollars. A farmer in Queensland",
        "Australian-dollar notes are the Australian currency. A farmer in Queensland",
    ] {
        let text = format!("{who} pays A$50,000 for a truck.");
        assert_eq!(last(&text), "USD default", "{text}");
    }
}

/// A text about one country is not about another one by a part of a name, by a
/// name that both have, or by the name of a person.
#[test]
fn a_name_that_means_something_else_is_no_sign_of_another_country() {
    for (text, currency) in [
        ("The premier of British Columbia wants C$5. It is for the Canadian road.", "CAD"),
        ("New Brunswick pays C$5 for it. Ottawa does too.", "CAD"),
        ("The premier of New South Wales wants A$5. It is for the Australian road.", "AUD"),
        ("A road in Victoria got A$5. The Queensland premier wrote. The Australian one did.", "AUD"),
        ("The Victoria premier wants A$5 for Perth. Queensland has it.", "AUD"),
        ("A road in Hamilton got NZ$5. Auckland paid. It is near Wellington.", "NZD"),
        ("Anna Doyle, MP, gave A$5 to Australians. Perth got it.", "AUD"),
        ("Treasurer Tony Windsor gave A$5 to Australians. Perth got it.", "AUD"),
        ("David Crisafulli gave A$5 to Australians. Perth got it.", "AUD"),
        ("Harper said that Canada gave C$5. It went to Ottawa.", "CAD"),
    ] {
        let decided = decided(&run(&format!("{text} It has $9.")));
        assert_eq!(decided[1], format!("{currency} document"), "{text}");
    }
    // The state behind a city says which one it is, and the dateline where the
    // text is from.
    for text in [
        "A road in Hamilton, Ontario, got NZ$5. Auckland paid. It is near Wellington.",
        "A road in Victoria, B.C., got A$5. The Queensland premier wrote. The Australian one did.",
        "HAMILTON, Jan 27 - A road got NZ$5. Auckland paid. It is near Wellington.",
        "A road in Vancouver got NZ$5. Auckland paid. It is near Wellington.",
        // Australia has a small town with each of these names.
        "A road in Portland got A$5. Perth paid. It is not in Queensland.",
        "A road in Hamilton got A$5. Perth paid. It is not in Queensland.",
    ] {
        assert_eq!(decided(&run(&format!("{text} It has $9.")))[1], "USD default", "{text}");
    }
}

/// Such a text writes `$` for US dollars, wherever it is from.
#[test]
fn a_text_of_an_international_agency_decides_no_bare_dollar() {
    let story = "Shares of the Australian miner Orex rose to A$14.20. Iron ore in Perth rose to $118.";
    let amounts = |step: DocumentMoneyAnnotator, dateline: &str| {
        let doc = run_with(&chain(Some(step)), &format!("{dateline}{story}"));
        decided(&doc)[1].clone()
    };
    let step = DocumentMoneyAnnotator::new;
    let guess = || step().with_least_source(CurrencySource::Vote);
    for agency in ["PERTH, March 4 (Reuters) - ", "PERTH, Australia (AP) \u{2014} ", "(Bloomberg) -- "] {
        assert_eq!(amounts(step(), agency), "USD default", "{agency}");
        assert_eq!(amounts(guess(), agency), "USD default", "{agency}");
        let home = step().with_home(RegionCode::parse("AU").ok());
        assert_eq!(amounts(home, agency), "AUD given", "{agency}");
    }
    assert_eq!(amounts(step(), "PERTH, March 4 (AAP) - "), "AUD document");
    assert!(run("(Bloomberg) -- It rained.").get::<CountryEvidence>().unwrap().international_agency);
}

/// A name that has no vote is a sign of another country, too.
#[test]
fn any_sign_of_another_country_leaves_the_bare_sign_open() {
    let bare = |who: &str| {
        let doc = run(&format!("Australia is glad. So are Australians. The mine cost A$20. {who} paid $9."));
        decided(&doc)[1].clone()
    };
    assert_eq!(bare("A buyer"), "AUD document");
    for who in [
        "The U.S. Treasury",
        "Bank of America",
        "The Royal Bank of Canada",
        "A buyer in Palo Alto, Calif.,",
        "A buyer in London, Ont.,",
        "A buyer in Swift Current, Sask.,",
        "A buyer in Moline, IL,",
        "A Denver-based buyer",
        "A Salt Lake City-based buyer",
        "A buyer in the States",
        "A buyer in Georgia",
        "A buyer in Jersey",
        "The New York Times",
        "The Fed",
        "Congress",
        "Wall Street",
        "The Pentagon",
        "Washington",
        "The NZ buyer",
        "The HK buyer",
        "A buyer in B.C.",
        "A buyer in L.A.",
        "A buyer in NYC",
        "Emma Texas",
        "The Boston Smith Group",
        "A man with 5 U.S. dollars",
    ] {
        assert_eq!(bare(who), "USD default", "{who}");
    }
    // Names in which there is no such sign.
    for who in [
        "A buyer in Perth",
        "The Federal Court",
        "In 300 B.C. a king",
        "The HKX and Fedora firm",
        "A Perth-based buyer",
        "A community-based buyer",
        "A buyer in Turkey",
        "Emma Holland",
        "Tony Windsor",
    ] {
        assert_eq!(bare(who), "AUD document", "{who}");
    }
}

#[test]
fn each_name_of_a_country_is_counted_with_its_sentences() {
    let names = |text: &str| -> Vec<String> {
        let doc = run(text);
        let evidence = doc.get::<CountryEvidence>().unwrap();
        let left_out = |n: u32| if n > 0 { format!(" without {n}") } else { String::new() };
        let row = |n: &CountryNames| {
            format!("{} {}/{}+{}{}", n.country, n.sure, n.sentences, n.doubtful, left_out(n.left_out))
        };
        evidence.names.iter().map(row).collect()
    };
    assert_eq!(names("Australia and an Australian in Sydney flew with Air Canada."), ["AU 3/1+0", "CA 0/0+1"]);
    // The place of the dateline has a vote already or gets a count of its own.
    assert_eq!(names("SYDNEY, Jan 27 - It rained in Sydney."), ["AU 2/2+0"]);
    assert_eq!(names("WELLINGTON, Jan 27 - It rained."), ["NZ 1/1+0"]);
    assert_eq!(names("The Canadian dollar rose in Canada. A cent is 99 US cents."), ["CA 1/1+1", "US 0/0+1"]);
    assert_eq!(names("The CANADIAN DOLLAR and 5 Canadian Dollars."), ["CA 0/0+2"]);
    assert_eq!(names("\u{1F1E6}\u{1F1FA} dollars."), ["AU 0/0+1"]);
    // A sign is no sure name.
    assert_eq!(names("The Pentagon and the White House."), ["US 0/0+2"]);
    assert_eq!(names("It rained in Perth, Australia, and in Queensland (Australia)."), ["AU 4/1+0"]);
    assert_eq!(names("It rained in the Australian city of Perth, Australia."), ["AU 3/1+0"]);
    assert_eq!(names("It rained in Queensland, New South Wales, Tasmania."), ["AU 3/1+0"]);
    assert_eq!(names("WAGGA WAGGA - Australia won."), ["AU 2/2+0"]);
    assert_eq!(names("Rain in Perth\n\nAustralia won."), ["AU 2/2+0"]);
    assert_eq!(names("It rained in Perth, Sydney and Melbourne."), ["AU 3/1+0"]);
    assert_eq!(names("It rained in Sydney, Canada and Fiji."), ["AU 1/1+0", "CA 1/1+0", "FJ 1/1+0"]);
    assert_eq!(names("It rained, said Tony Windsor, Canada."), ["CA 1/1+0 without 1"]);
    // New Zealand has a Hamilton too, and the text says which one it means.
    assert_eq!(names("It rained in Auckland, Wellington and Hamilton."), ["CA 0/0+0 without 1", "NZ 2/1+0"]);
    assert_eq!(names("Auckland, Wellington and Dunedin met Hamilton, Canada."), ["CA 2/1+0", "NZ 3/1+0"]);
    assert_eq!(names("HAMILTON, Jan 27 (Agency) - Auckland and Wellington met."), ["CA 1/1+0", "NZ 2/1+0"]);
    assert_eq!(names("NEWCASTLE, Jan 27 (Agency) - Queensland and Australia met."), ["AU 2/1+0", "GB 1/1+0"]);
    // With as many names of each country neither is the one of the text.
    assert_eq!(names("It rained in Queensland and in Victoria."), ["AU 1/1+0", "CA 1/1+0"]);
    assert_eq!(names("It rained in Auckland and in Hamilton."), ["CA 1/1+0", "NZ 1/1+0"]);
    assert_eq!(names("\u{1F1E6}\u{1F1FA} It rained in Georgia."), ["AU 1/1+0", "GE 0/0+1", "US 0/0+1"]);
    assert_eq!(names("It rained, and cost NZ$5 or HK$5."), [""; 0]);
}

/// One foreign price does not make the prices of an American text foreign.
#[test]
fn a_text_with_another_country_with_a_dollar_leaves_the_bare_sign_open() {
    for text in [
        "Perth miner Delve earned A$40 million. Its American rival earned $300 million.",
        "The mill in Winnipeg cost C$12 million. The firm will spend $45 million in Ohio.",
        "Steel fell to C$38.10 in Toronto. In New York, a maker of cars rose to $120.",
        "Australia: A$15\nUnited States: $10",
        "SAN DIEGO - The trip cost A$500 for the hat and $80,000 for the flight.",
        "WASHINGTON - The trip cost A$500 for the hat and $80,000 for the flight.",
        "It pays US$90 million for each jet. Canada set $19 billion aside.",
        "Canadian retailer Orex rose to C$142.10. Delve added $3.20.",
        "An American in the United States lent US$9 billion. In Chile the wage is $172,000 a month.",
        "An American in the United States lent US$9 billion. The wage is $80 a day, the Mexican firm says.",
    ] {
        let decided = decided(&run(text));
        assert!(decided[0].ends_with(" written") && decided[1] == "USD default", "{text} {decided:?}");
    }
}

#[test]
fn the_caller_gives_the_home_country() {
    let home = RegionCode::parse("NZ").ok();
    let chain = chain(Some(DocumentMoneyAnnotator::new().with_home(home)));
    let doc = run_with(&chain, "The Australian team in Australia won $900 and US$50.");
    assert_eq!(decided(&doc), ["NZD given", "USD written"]);
}

#[test]
fn the_vote_decides_when_it_is_asked_and_strong() {
    let strong = "Farms in Queensland and in Perth, Australia, are sold. An Australian bank lent $900.";
    let doc = guess(strong);
    assert_eq!(decided(&doc), ["AUD vote"]);
    let sources = doc.get::<MoneySources>().unwrap();
    assert_eq!((sources.confidence[0], sources.mentions[0]), (1.0, 4));
    assert_eq!(decided(&run(strong)), ["USD default"]);
    // Three names of it, two countries, and one word four times.
    for weak in [
        "Farms in Queensland and in Perth, Australia, are sold for $900.",
        "Farms in Queensland and in Perth, Australia, are sold. An Australian bank lent $900 to Norway.",
        "Farms in Australia, a bank in Australia, a boat in Australia and a mine in Australia cost $900.",
    ] {
        assert_eq!(decided(&guess(weak)), ["USD default"], "{weak}");
    }
}

#[test]
fn a_dateline_is_a_better_guess_than_the_vote() {
    let story = "Taiwan and the Taiwanese army want it. Taiwan and Taipei pay $900.";
    for (dateline, want) in [
        ("", "TWD vote"),
        ("SYDNEY, Jan 27 - ", "AUD dateline"),
        ("WELLINGTON (NZPA) - ", "NZD dateline"),
        ("WASHINGTON (Agency) - ", "USD dateline"),
        ("VICTORIA, B.C. - ", "CAD dateline"),
        // The name of a country, and one that is no place.
        ("SINGAPORE, Jan 27 - ", "SGD dateline"),
        ("SINGAPORE - ", "USD default"),
        ("SPECIAL OFFER - ", "TWD vote"),
        ("AKRON, Ohio - ", "USD dateline"),
    ] {
        assert_eq!(decided(&guess(&format!("{dateline}{story}"))), [want], "{dateline}");
    }
    assert_eq!(
        run("SYDNEY, Jan 27 - It cost $900.").get::<CountryEvidence>().unwrap().dateline,
        RegionCode::parse("AU").ok()
    );
    assert_eq!(decided(&run("SYDNEY, Jan 27 - It cost $900.")), ["USD default"]);
}

#[test]
fn the_evidence_counts_names_and_different_ones() {
    let doc = run("Australia, Australians and the Australian team flew from Perth to Oslo.");
    let evidence = doc.get::<CountryEvidence>().unwrap();
    let counts: Vec<_> = evidence.votes().map(|v| (v.country.to_string(), v.mentions, v.words)).collect();
    assert_eq!(counts, [("AU".to_string(), 4, 3), ("NO".to_string(), 1, 1)]);
    let shares: Vec<f64> = doc.get::<Regions>().unwrap().iter().map(|v| v.share).collect();
    assert_eq!(evidence.share, shares);
}

#[test]
fn two_countries_without_a_clear_first_have_no_winner() {
    let doc = run("Australia and Canada share the cost of $4 million.");
    assert_eq!(votes(&doc), [("AU".into(), 0.5), ("CA".into(), 0.5)]);
    assert_eq!(winner(&doc), None);
    // A lead of a fifth of the votes is not enough.
    check("Australia and Canada share it. Australia and Canada, and Australia, pay $4 million.", None);
    // Three of one country against one of the other do.
    check("Australia and Canada share it. Australia pays $4 million, in Australia.", Some("AU"));
}

#[test]
fn a_person_with_the_name_of_a_country_is_no_vote() {
    // Windsor is a city in Canada, Jordan and Chad are countries.
    let text = "Kevin Windsor lost his house in Queensland. Chad Jordan, a neighbour, lent him $900.";
    assert_eq!(votes(&run(text)), [("AU".to_string(), 1.0)]);
    check("Kevin Windsor wants $900 from Chad.", None);
    for person in [
        "Peter Cuban paid $280 million. Cuban owns a team.",
        "Emma Holland earned $2 million. Holland will act again.",
        "Oscar Israel raised $2 million.",
        "Henry Wales raised $9 million.",
        "Dawn Finland was paid $900.",
        "Judge Holland fined him $900.",
        "Mr. Holland paid $900.",
        "Kyle Montana earned $4 million.",
    ] {
        check(person, None);
    }
}

#[test]
fn an_american_town_votes_for_its_country() {
    for text in [
        "The fire in Cuba, Mo., caused $40,000 in damage.",
        "Ontario, Calif. approved a $9 million airport. Ontario leaders were glad.",
        "Jamaica, Queens got a $9 million school.",
        "Lebanon, Tenn. approved a $9 million school.",
        "Holland, Mich. approved it. Voters in Holland passed the $9 million school. The Holland mayor was glad.",
        "Birmingham, Alabama spent $9 million.",
        "Cambridge, Mass. spent $9 million.",
        "The Georgian mansion in Atlanta, Georgia sold for $2 million.",
    ] {
        let doc = run(text);
        let countries: Vec<String> = votes(&doc).into_iter().map(|v| v.0).collect();
        assert_eq!(countries, ["US"], "{text}");
        assert!(
            doc.get::<Locations>().unwrap().entry.iter().all(|e| e.region_code().unwrap().as_str() == "US"),
            "{text}"
        );
    }
    // Canada is no town in Georgia.
    let doc = run("Canada, Georgia and Texas sent crews.");
    assert_eq!(votes(&doc).len(), 2);
    assert_eq!(winner(&run("London, Ontario spent $9 million.")).as_deref(), Some("CA"));
}

#[test]
fn a_part_of_a_longer_name_and_a_thing_are_no_vote() {
    for text in [
        "Singapore Airlines charged $900 for the seat.",
        "The Panama Canal cost $375 million.",
        "Kuwait Oil spent $375 million.",
        "AIR CANADA CHARGES $900",
        "Tabasco sauce costs $5 a bottle.",
        "Canadian bacon costs $5.",
        "A Cuban sandwich costs $9.",
        "Bermuda shorts cost $20.",
        "Canada geese ruined the $9 million golf course.",
        "The Spanish teacher earns $40,000.",
        "The book, translated from French, costs $20.",
        "Great Danes cost $1,500.",
    ] {
        check(text, None);
    }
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

#[test]
fn the_evidence_and_the_sources_cross_the_document_graph() {
    let mut codecs = Codecs::new();
    turbo_analysis_layers::export::register_codecs(&mut codecs);
    turbo_geo::export::register_codecs(&mut codecs);
    let texts = [
        "SYDNEY, Jan 27 - Farms in Queensland and in Perth, Australia, are sold. An Australian bank lent $900.",
        "Perth, Queensland, Australian and Australia: $900.",
        "It cost A$5 and $7 and 7 euros.",
        "PERTH, March 4 (Reuters) - Orex of Perth asks $900.",
        "PERTH, Australia - It rained in Auckland, Wellington and Hamilton.",
        "",
    ];
    for text in texts {
        let doc = guess(text);
        let graph = export(&doc, &codecs).unwrap();
        let bytes = graph.to_bytes().unwrap();
        let back = import(&DocumentGraph::from_bytes(&bytes).unwrap(), &codecs).unwrap();
        assert_eq!(export(&back, &codecs).unwrap().to_bytes().unwrap(), bytes, "{text}");
        assert_eq!(back.get::<CountryEvidence>().unwrap(), doc.get::<CountryEvidence>().unwrap());
        let (a, b) = (doc.get::<MoneySources>().unwrap(), back.get::<MoneySources>().unwrap());
        assert_eq!((&a.source, &a.confidence, &a.mentions), (&b.source, &b.confidence, &b.mentions));
        assert_eq!((&a.undecided, a.least), (&b.undecided, b.least));
        // A body that ends early or goes on is refused.
        for layer in ["turbo:country-evidence", "turbo:money-sources"] {
            let at = graph.layers.iter().position(|l| l.layer == layer).unwrap();
            for change in [
                |body: &mut Vec<u8>| {
                    body.pop();
                },
                |body: &mut Vec<u8>| body.push(0),
            ] {
                let mut graph = DocumentGraph::from_bytes(&bytes).unwrap();
                change(graph.layers[at].body.as_mut().unwrap());
                let refused: Result<Document, ExportError> = import(&graph, &codecs);
                assert!(refused.is_err(), "{layer} of {text}");
            }
        }
    }
    assert!(guess(texts[1]).status(Key::<MoneySources>::DEFAULT.id()).is_some());
}
