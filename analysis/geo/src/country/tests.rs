//! What the finder makes of made-up texts.

use turbo_analysis::Span;

use super::*;

const PLACE: f64 = 0.95;
const NATION: f64 = 0.63;
const INSIDE: f64 = 0.62;
const BARE: f64 = 0.10;

/// The names of `text` with their countries and scores.
fn found(text: &str) -> Vec<(&str, String, f64)> {
    find_countries(text).iter().map(|m| (&text[m.span.range()], m.country.as_str().to_string(), m.score)).collect()
}

/// Each text with its names, `Name CC` with one score for all of them.
#[track_caller]
fn check(score: f64, rows: &[(&str, &[&str])]) {
    for (text, want) in rows {
        let found = found(text);
        let names: Vec<String> = found.iter().map(|(name, country, _)| format!("{name} {country}")).collect();
        assert_eq!(names, *want, "{text:?}");
        assert!(found.iter().all(|f| f.2 == score), "{text:?} {found:?}");
    }
}

#[test]
fn a_country_and_its_regions_are_places() {
    check(
        PLACE,
        &[
            ("Prices in Australia rose, and in New Zealand too.", &["Australia AU", "New Zealand NZ"]),
            ("It rained in Queensland and New South Wales.", &["Queensland AU", "New South Wales AU"]),
            ("They left the United\n   States for Côte d’Ivoire.", &["United\n   States US", "Côte d’Ivoire CI"]),
            (
                "Trinidad & Tobago won, and Trinidad and Tobago lost.",
                &["Trinidad & Tobago TT", "Trinidad and Tobago TT"],
            ),
            ("ENGLAND WINS THE CUP", &["ENGLAND GB"]),
            ("St. Kitts and Nevis, or St Kitts", &["St. Kitts and Nevis KN", "St Kitts KN"]),
            ("a trip to Guinea-Bissau from Timor-Leste", &["Guinea-Bissau GW", "Timor-Leste TL"]),
            ("Australia", &["Australia AU"]),
            ("Brazil’s coast", &["Brazil BR"]),
            // Beside words that a text writes with a capital.
            (
                "In Kenya, Northern Ireland and Western Australia",
                &["Kenya KE", "Northern Ireland GB", "Western Australia AU"],
            ),
            ("The Kenya Government and President of Kenya May 2020", &["Kenya KE", "Kenya KE"]),
            ("Southern Italy, Ancient Greece, said Mainland China", &["Italy IT", "Greece GR", "China CN"]),
            // The words of a heading or a table are on lines of their own.
            ("Annual Report\nNorway\nSales", &["Norway NO"]),
            ("Total   Norway   Sales", &["Norway NO"]),
        ],
    );
}

#[test]
fn a_name_needs_a_capital_and_its_own_words() {
    check(
        PLACE,
        &[
            ("the australia i know, and australian", &[]),
            ("United we stand. The States are many.", &[]),
            ("Sierra leone, Sri", &[]),
            ("Australiana, Germanys, NorwayX", &[]),
            ("Trinidad\n\nand Tobago", &["Trinidad TT"]),
            ("Costa, Rica", &[]),
            ("two New Zealands", &[]),
            ("United. Kingdom", &[]),
        ],
    );
}

#[test]
fn a_short_name_is_in_capitals() {
    check(
        PLACE,
        &[
            ("The U.S. team beat the UK in the USA.", &["U.S. US", "UK GB", "USA US"]),
            ("from the U.K. to the U.A.E. and the U.S", &["U.K. GB", "U.A.E. AE", "U.S US"]),
            ("He told us, Us and usa; USED, USAF, US_1.", &[]),
            // The amount of money says its own currency.
            ("It costs US$50, US $50 or UK£50 and US€3.", &[]),
            // A line of capitals has the word `us`.
            ("COME WITH US TODAY\nthey went with the US team", &["US US"]),
            ("Roe v. Wade, 410 U.S. 113, is cited.", &[]),
            ("The charset is US-ASCII", &[]),
            ("under 39 U.S.C. 12, sold in the UK.", &["UK GB"]),
            ("a US-led force", &["US US"]),
            ("In 1999 U.S. exports rose, the U.S. 7 percent.", &["U.S. US", "U.S. US"]),
            ("NATO, the WHO and the US agree.", &["US US"]),
        ],
    );
}

#[test]
fn an_address_has_no_country() {
    check(
        PLACE,
        &[
            ("Write to @Australia or info@Australia.example", &[]),
            ("See https://news.example/Australia/Norway and www.Norway.example", &[]),
            ("See https://news.example/über/Norway", &[]),
            ("Write to info@mail.Norway now", &[]),
            ("On Norway.com and Norway_1", &[]),
            ("Norway/Sweden, #Finland. Norway.", &["Norway NO", "Sweden SE", "Finland FI", "Norway NO"]),
            ("See https://news.example then Norway", &["Norway NO"]),
        ],
    );
}

#[test]
fn a_part_of_a_longer_name_is_doubtful() {
    check(
        INSIDE,
        &[
            ("He worked at the Bank of England then.", &["England GB"]),
            ("the University of the Philippines", &["Philippines PH"]),
            ("a storm in the Gulf of Mexico", &["Mexico MX"]),
            ("We flew with Air France.", &["France FR"]),
            ("Air France was late.", &["France FR"]),
            ("Lake Malawi is deep.", &["Malawi MW"]),
            ("shares of France Telecom fell", &["France FR"]),
            ("the Reserve Bank Australia desk", &["Australia AU"]),
            ("THE BANK OF ENGLAND", &["ENGLAND GB"]),
        ],
    );
}

#[test]
fn another_place_with_the_name_of_a_country_is_none() {
    check(
        PLACE,
        &[
            ("towns of New England and New Mexico", &["New Mexico US"]),
            ("South America, Latin America and Central America", &[]),
            ("He lives in Peru, Indiana.", &["Indiana US"]),
            ("He lives in Lebanon, PA now.", &[]),
            ("He lives in Mexico, New Mexico.", &["New Mexico US"]),
            ("a farm near Ontario, California", &["California US"]),
            ("They sell in Canada, Ontario first", &["Canada CA", "Ontario CA"]),
            ("a town in Ontario, Canada", &["Ontario CA", "Canada CA"]),
        ],
    );
}

#[test]
fn two_regions_of_one_country_are_a_list() {
    for text in ["in Florida, Georgia and Maine", "in Florida, GA"] {
        assert_eq!(found(text)[0], ("Florida", "US".to_string(), PLACE));
    }
}

#[test]
fn a_word_or_a_persons_name_needs_a_sign_of_the_country() {
    check(
        BARE,
        &[
            ("Turkey is served at noon.", &["Turkey TR"]),
            ("Chad laughed. We gave it to Chad.", &["Chad TD", "Chad TD"]),
            ("Then Jordan ran.", &["Jordan JO"]),
            ("It was in Jordan's hands.", &["Jordan JO"]),
            ("a fire in Georgia", &["Georgia GE"]),
            ("flights to Jersey", &["Jersey JE"]),
            ("Roasted Turkey: how long? A cut from Turkey", &["Turkey TR", "Turkey TR"]),
        ],
    );
    check(
        PLACE,
        &[
            ("a camp in Chad", &["Chad TD"]),
            ("Turkey's parliament met.", &["Turkey TR"]),
            ("carpets from Turkey", &["Turkey TR"]),
            ("Turkey joined. It is in Turkey.", &["Turkey TR", "Turkey TR"]),
            ("Egypt, Jordan and Chad signed.", &["Egypt EG", "Jordan JO", "Chad TD"]),
            ("Chad, Jordan and Egypt signed.", &["Chad TD", "Jordan JO", "Egypt EG"]),
            ("the Republic of Georgia. Georgia is small", &["Republic of Georgia GE", "Georgia GE"]),
        ],
    );
    let texts = [
        "The Turkish team came. Turkey won.",
        "Turkey won, said a Turkish paper.",
        "The Turkish, Kenyan and Chadian teams came. Turkey won.",
    ];
    for text in texts {
        assert!(found(text).iter().any(|f| f.0 == "Turkey" && f.2 == PLACE), "{text}");
    }
    // A region beside it, or a doubtful country, shows nothing.
    assert_eq!(found("Texas, Jordan and Bill")[1].2, BARE);
    assert_eq!(found("Bank of England, Jordan and Bill")[1].2, BARE);
    assert_eq!(found("Egypt. Jordan and Bill")[1].2, BARE);
}

#[test]
fn the_word_for_the_people_is_of_its_own_kind() {
    check(
        NATION,
        &[
            ("the Australian government", &["Australian AU"]),
            ("Australians, Danes and New Zealanders", &["Australians AU", "Danes DK", "New Zealanders NZ"]),
            ("a Dutch firm and the French", &["Dutch NL", "French FR"]),
            ("Polish workers left. Polish the table.", &["Polish PL"]),
            ("the Bank of Irish Farmers", &["Irish IE"]),
            ("the Indian minister, an American one", &["Indian IN", "American US"]),
            ("two Papua New Guineans, no Papua News Guineans", &["Papua New Guineans PG", "Guineans GN"]),
        ],
    );
    assert!(find_countries("Danish Danes in Denmark, Jutland").iter().map(|m| m.word).eq([
        CountryWord::Nationality,
        CountryWord::Nationality,
        CountryWord::Country,
    ]));
    assert_eq!(find_countries("Texas")[0].word, CountryWord::Region);
}

#[test]
fn a_thing_a_language_or_another_people_is_no_nationality() {
    check(
        NATION,
        &[
            ("We had French fries, Swiss cheese and Turkish\ndelight.", &[]),
            ("an Indian summer", &[]),
            ("African American, Native Americans, a Latin American, West Indians", &[]),
            ("It is written in English. The French word is short.", &[]),
            ("She speaks Dutch and Spanish-speaking friends", &[]),
            ("the Welsh-language channel", &[]),
            ("he spoke Greek, and in German", &[]),
            // A noun follows, so it is not the language.
            ("in English towns, in French", &["English GB"]),
            ("in Australian and Canadian", &["Australian AU", "Canadian CA"]),
        ],
    );
}

#[test]
fn the_country_of_an_entity_is_that_of_its_whole_name() {
    let country = |text: &str, name: &str| {
        let at = text.find(name).unwrap() as u32;
        country_of(text, Span::new(at, at + name.len() as u32)).map(|c| c.as_str().to_string())
    };
    for (text, name, want) in [
        ("in Florida", "Florida", Some("US")),
        ("the U.S. team", "U.S.", Some("US")),
        ("in the United Kingdom", "the United Kingdom", Some("GB")),
        ("The Netherlands", "The Netherlands", Some("NL")),
        ("Mexico City", "Mexico City", None),
        ("Ontario, California", "Ontario", None),
        ("Armenia, Colombia", "Armenia", Some("AM")),
        ("Australian", "Australian", None),
        ("Boston", "Boston", None),
        ("é, the", "é", None),
    ] {
        assert_eq!(country(text, name).as_deref(), want, "{text}");
    }
    assert_eq!(country_of_nationality("Australians").unwrap().as_str(), "AU");
    assert!(country_of_nationality("Australia").is_none());
    assert!(country_of_nationality("").is_none());
}

#[test]
fn a_text_of_any_script_is_read_to_its_end() {
    for text in
        ["", "É", "東京 Australia 東京", "ا Australia\u{301}", "\u{301}Norway", "🇦🇺 Australia 🇦🇺", "St.", "United "]
    {
        for m in find_countries(text) {
            assert!(text.is_char_boundary(m.span.start as usize) && text.is_char_boundary(m.span.end as usize));
        }
    }
    check(PLACE, &[("東京 Australia 東京", &["Australia AU"]), ("İ Norway", &["Norway NO"])]);
}

/// Cases that one word or one line break decides.
#[test]
fn the_edges_of_the_rules() {
    let long = " ".repeat(70);
    check(
        PLACE,
        &[
            // A function word with a capital is no part of a longer name.
            ("In In Norway", &["Norway NO"]),
            ("A Tale About Norway", &["Norway NO"]),
            // `bank of` and `lake of` are words here.
            ("on the left bank of France", &["France FR"]),
            ("the university of Norway", &["Norway NO"]),
            // A blank line ends a name, and so does a wide gap.
            ("Norway\n\nTelecom", &["Norway NO"]),
            (&format!("New{long}Zealand"), &[]),
            ("New  \n  Zealand", &["New  \n  Zealand NZ"]),
        ],
    );
    check(NATION, &[("They Polish the table.", &["Polish PL"]), ("Polish the table.", &[])]);
    // Four letters in capitals can be initials, five are a heading.
    check(PLACE, &[("the ACME INDIA desk", &["INDIA IN"])]);
    check(INSIDE, &[("the ACME OMAN desk", &["OMAN OM"])]);
}

#[test]
fn georgia_after_a_name_is_the_state_or_the_country() {
    let codes = |text: &str| -> Vec<String> { found(text).iter().map(|f| format!("{} {}", f.0, f.1)).collect() };
    // A town and its state, which the region vote counts for their country.
    assert!(codes("They came from Peru, Georgia.").is_empty());
    let towns = |text: &str| -> Vec<String> { Reading::of(text).towns().map(|t| t.1.to_string()).collect() };
    assert_eq!(towns("They came from Peru, Georgia."), ["US", "US"]);
    assert!(towns("Canada, Georgia and Peru sent crews.").is_empty());
    assert_eq!(codes("Canada, Georgia and Texas sent crews.")[0], "Canada CA");
}

#[test]
fn a_person_a_city_and_a_town_are_told_apart() {
    check(
        PLACE,
        &[
            // A city, or a state after a first name, starts no person.
            ("Florence Italy is warm.", &["Italy IT"]),
            ("Austin Texas is warm.", &["Texas US"]),
            // `in` shows the country whose name a person has.
            ("They live in Holland.", &["Holland NL"]),
            ("a list of Mexico, Texas, Arizona and Utah", &["Mexico MX", "Texas US", "Arizona US", "Utah US"]),
        ],
    );
    let both = found("Emma Holland left. Holland said so. She lives in Holland.");
    assert_eq!(both.iter().map(|f| f.2).collect::<Vec<_>>(), [BARE, BARE, PLACE]);
    check(NATION, &[("We are French\n\nFries are sold.", &["French FR"]), ("We sell French\nfries.", &[])]);
    // The people are no second sign of the state, and Tbilisi is no city of
    // it.
    let towns = |text: &str| Reading::of(text).towns().count();
    assert_eq!(towns("A Georgian won in Atlanta, Georgia."), 1);
    assert_eq!(towns("The Georgian mansion in Atlanta, Georgia."), 1);
    assert_eq!(towns("The Georgian mansion in Tbilisi, Georgia."), 0);
}

#[test]
fn each_word_names_its_country() {
    let rows = [
        ("an Argentine ship", "AR"),
        ("a Malian ship", "ML"),
        ("a Malawian ship", "MW"),
        ("a Dane", "DK"),
        ("two Danes", "DK"),
        ("the Niger delta", "NE"),
        ("a Nigerien ship", "NE"),
        ("a Nigerian ship", "NG"),
        ("in Palestine", "PS"),
        ("in Burma", "MM"),
        ("in Bavaria", "DE"),
        ("in Tuscany", "IT"),
        ("in Catalonia", "ES"),
        ("in Normandy", "FR"),
        ("in Flanders", "BE"),
    ];
    for (text, country) in rows {
        let found = found(text);
        assert_eq!((found.len(), found.first().map(|f| f.1.as_str())), (1, Some(country)), "{text}");
    }
    assert!(found("in Victoria").is_empty(), "a first name and a city of Canada too");
}
