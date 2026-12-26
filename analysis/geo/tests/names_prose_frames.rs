//! Large cities in the places that texts put them: addresses, fields, tables,
//! headlines, sentences broken over lines and sentences of other languages.
//! The rules that read a name as a person's or an organisation's must leave
//! every one of them a place, and where they do not, the city still comes
//! with a low score.

use turbo_geo::{BundledGazetteer, NameFinder, NameKind, NameScratch, PLACE_SCORE};
use turbo_glossary::ImageBuf;

/// Cities that are neither words nor first names.
const CITIES: [&str; 20] = [
    "London",
    "Boston",
    "Paris",
    "Oslo",
    "Dublin",
    "Liverpool",
    "Cairo",
    "New York",
    "San Diego",
    "Berlin",
    "Madrid",
    "Toronto",
    "Chicago",
    "Seattle",
    "Hamburg",
    "Barcelona",
    "Amsterdam",
    "Jakarta",
    "Tokyo",
    "S\u{e3}o Paulo",
];

/// Smaller places, the names of which a text gives to people as well.
const SMALL: [&str; 6] = ["Warwick", "Dover", "Bergen", "Graz", "Galway", "Trondheim"];

/// Texts with `{C}` for the city. A place of any size is found in them.
const ANY_PLACE: [&str; 78] = [
    // Addresses.
    "1 Science Dr\n{C}, MA 02118",
    "450 Harbor Dr. {C} 60611",
    "12 Harbor Dr {C}",
    "9 Gov. Printz Blvd {C}",
    "12 Park Lane {C}",
    "Penny Lane {C}",
    "77 Queen St\n{C} 90210",
    "1 University Ave\r\n{C}",
    "Office of the Governor\n{C}",
    "Royal Courts of Justice\n{C}",
    "Department of Justice {C}",
    "Office of the Governor {C}",
    "Station Master\n{C}",
    "Trinity College\n{C}",
    "Attn: Mr. Smith\n{C}",
    "PO Box 9\n{C}\nEngland",
    // Fields and tables.
    "City: {C}   School: Eton",
    "City: {C} Company: Acme",
    "City: {C}\nCompany: Acme",
    "Office: {C}\nCollege: none",
    "Where: {C}\r\nTimes: 9 to 5",
    "From: {C} To: Rome",
    "City={C}; School=Eton",
    "{C}\tCompany: Acme",
    "{C}\tUniversity\t1811",
    "{C}   University   1811",
    "2\t{C}\tSchool of Economics",
    "Name\tCity\nJack\t{C}",
    "| Mary | {C} | 3 |",
    "Jack   {C}   12",
    "1. {C}\n2. Rome",
    "* {C}\n* Times",
    // Headlines and datelines.
    "{C}, Jan. 5 - Trade fell.",
    "{C} (Reuters) - Trade fell.",
    "Flood Closes {C} Roads",
    "{C}: What To See",
    "Old {C} Bridge Opens",
    "Welcome To {C}",
    // Sentences.
    "He lives in {C}.",
    "We like {C} a lot.",
    "My flight leaves {C} at 9.",
    "{C}, not Rome, won.",
    "In {C} Ford Motor Company announced a deal.",
    "From {C} Siemens Ltd ships parts.",
    "Near {C} Northwestern University opened a campus.",
    "Hope {C} stays dry.",
    "Will {C} win?",
    "In May {C} is full of roses.",
    "{C}'s streets are wide.",
    // Broken over lines.
    "We went to {C}\nCompany policy changed since.",
    "He lives in {C}\nUniversity fees rose again.",
    "He left {C}\nCollege was over.",
    "We walked through {C}\nExchange rates were bad.",
    "Flying to {C}\nTimes were good.",
    "He wrote to the Captain\n{C} was far.",
    // After a word that is a title or a first name elsewhere.
    "Burger King {C} opened. {C} queues were long.",
    "Consulate General {C}",
    "Notre-Dame {C}",
    "Camden {C} is loud.",
    "Hampstead Heath {C}",
    "Trinity {C}",
    "Radio {C} plays jazz.",
    "Hotel Victoria {C}",
    "Dell {C} hires.",
    "The Brooklyn {C} bus is late. {C} is cold.",
    "Major {C} airports closed.",
    // Other languages.
    "Von {C} bis Rom.",
    "Una {C} m\u{e1}s abierta. {C} crece.",
    "Esta {C} no es la misma.",
    "Era {C}, no Roma.",
    "Les {C} d'hier.",
    "Mai {C} ne dort.",
    "Nya {C} v\u{e4}ntar.",
    "Tre {C} o Roma.",
    "Hospital General {C}",
    // Cities in a row.
    "{C} Rome Naples",
    "Sydney {C} Rome",
    "Charlotte {C} flights",
];

/// Where a name of one word is most often a person's, and has a low score.
const PERSON: [&str; 8] = [
    "Mr. {C} spoke.",
    "Then Lady {C} rose.",
    "Miss {C} Flights? Read This",
    // The city after a shop, a museum or a person.
    "Tiffany {C} is shut.",
    "Elizabeth Arden {C}",
    "The Whitney {C} show",
    "I told Jack {C} was cold.",
    // `Ada` is a word of Indonesian.
    "Ada {C} di peta.",
];

/// Where the name is most often the start of an organisation's.
const ORGANISATION: [&str; 8] = [
    "the {C} Symphony Orchestra",
    "She reads the {C} Times.",
    "He teaches at {C} University.",
    "{C} School Closed By Snow",
    "{C} Company Fined",
    "Destination {C} Institute none",
    "A week in {C}\nPost offices were closed.",
    "all the way to {C}\nJournal entries stop there.",
];

/// Names that ships and inns have, before a city.
const KING: [&str; 3] = ["Queen Mary {C}", "The Lord Nelson {C} inn", "Prince Charles {C}"];

/// A large city after a first name, which many hotels, shops and firms have:
/// a person's name there, and a place wherever else the text has it.
const FIRST_NAME: [&str; 7] = [
    "The Hilton {C} opened in May. {C} grows. {C} has rain.",
    "{C} is big. The Marina {C} opened in May. {C} has rain.",
    "Lloyd {C} pays well. {C} grows.",
    "We ate at Wendy {C}. {C} grows.",
    "Tiffany {C} is shut.\n{C} has rain.",
    "Jack {C} wrote it. {C} is big.",
    // `Boss` is no first name.
    "Hugo Boss {C}, Ralph Lauren {C}",
];

/// How often `city` is among the names with a score of `min` or more.
fn found(finder: &NameFinder<'_>, frame: &str, city: &str, min: f64) -> (usize, String) {
    let text = frame.replace("{C}", city);
    let mut found = Vec::new();
    finder.find_in_prose(&text, &mut NameScratch::new(), &mut found);
    found.retain(|m| m.kind == NameKind::Location && m.score >= min);
    (found.iter().filter(|m| &text[m.span.range()] == city).count(), text)
}

#[test]
fn a_city_is_found_wherever_texts_put_it() {
    let image = ImageBuf::copy_from(&BundledGazetteer::get().name_image().unwrap());
    let finder = NameFinder::from_bytes(image.bytes()).unwrap();
    let mut lost = Vec::new();
    let any = ANY_PLACE.iter().flat_map(|f| CITIES.iter().chain(&SMALL).map(move |c| (*f, *c)));
    let large = KING.iter().flat_map(|f| CITIES.iter().map(move |c| (*f, *c)));
    for (frame, city) in any.chain(large) {
        let (n, text) = found(&finder, frame, city, PLACE_SCORE);
        if n != frame.matches("{C}").count() {
            lost.push(text);
        }
    }
    for (frame, city) in
        FIRST_NAME.iter().flat_map(|f| CITIES.iter().filter(|c| !c.contains(' ')).map(move |c| (*f, *c)))
    {
        let (n, text) = found(&finder, frame, city, PLACE_SCORE);
        if n + 1 != frame.matches("{C}").count() || found(&finder, frame, city, 0.0).0 != n + 1 {
            lost.push(text);
        }
    }
    assert!(lost.is_empty(), "{} texts lose a city: {lost:#?}", lost.len());
    let persons =
        PERSON.iter().flat_map(|f| CITIES.iter().filter(|c| !c.contains(' ')).chain(&SMALL).map(move |c| (*f, *c)));
    let organisations = ORGANISATION.iter().flat_map(|f| CITIES.iter().chain(&SMALL).map(move |c| (*f, *c)));
    let small = KING.iter().flat_map(|f| SMALL.iter().map(move |c| (*f, *c)));
    for (frame, city) in persons.chain(organisations).chain(small) {
        let (n, text) = found(&finder, frame, city, PLACE_SCORE);
        assert_eq!(n, 0, "{text:?}");
        // It is not lost.
        let (n, text) = found(&finder, frame, city, 0.0);
        assert_eq!(n, frame.matches("{C}").count(), "{text:?}");
    }
}

/// Cities whose names are first names too.
const FIRST_NAMES: [&str; 7] = ["Austin", "Jackson", "Florence", "Charlotte", "Lincoln", "Alexandria", "Victoria"];

/// Routes, and choices of places, that a sentence goes on after.
const ROUTE: [&str; 10] = [
    "The train from Rome to {C} takes two hours.",
    "She drove from Boston to {C} in a day.",
    "From Dallas to {C} it is far.",
    "The road from Dallas to {C} is closed.",
    "A ticket from Paris to {C} costs a lot.",
    "Shipments from New York to {C} doubled.",
    "The road from Dallas to {C}, Texas, is closed.",
    "He came from Rome to {C} and left.",
    "Hotels in Dallas or {C} are full.",
    "Lady Austin rose. The bus from Rome to {C} was late.",
];

/// After `and`, and before what somebody has, the name may be a person's.
const NO_ROUTE: [&str; 4] = [
    "She lives in Boston and {C} lives in Rome.",
    "Boston and {C} went home.",
    "They came from London to {C}'s house.",
    "They came from London to {C}\u{2019}s house.",
];

#[test]
fn a_route_ends_with_a_city_that_is_a_first_name_too() {
    let image = ImageBuf::copy_from(&BundledGazetteer::get().name_image().unwrap());
    let finder = NameFinder::from_bytes(image.bytes()).unwrap();
    for (frames, want) in [(&ROUTE[..], 1), (&NO_ROUTE[..], 0)] {
        for (frame, city) in frames.iter().flat_map(|f| FIRST_NAMES.map(|c| (*f, c))) {
            let text = frame.replace("{C}", city);
            let mut found = Vec::new();
            finder.find_in_prose(&text, &mut NameScratch::new(), &mut found);
            let at = frame.find("{C}").unwrap() as u32;
            let places = found.iter().filter(|m| m.kind == NameKind::Location && m.span.start == at);
            assert_eq!(places.filter(|m| m.score >= PLACE_SCORE).count(), want, "{text:?}");
        }
    }
}
