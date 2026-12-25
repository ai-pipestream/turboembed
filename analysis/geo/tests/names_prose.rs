//! The place names of running text ([`NamePolicy::Prose`]): names that a
//! text writes and uses as places, not the words, first names and letters
//! the gazetteer's keys also spell.

use turbo_analysis::{Analyzer, Document, Key, Provenance, Spans, ViewId};
use turbo_analysis_layers::{Entities, Tokens};
use turbo_geo::{
    BundledGazetteer, EntryParts, FEATURE_CLASS_CITY, GazetteerEntry, GeoPoint, InMemoryGazetteer, NameAnnotator,
    NameFinder, NameKind, NameMatch, NamePolicy, NameScratch, PLACE_SCORE,
};
use turbo_glossary::ImageBuf;

fn bundled() -> NameFinder<'static> {
    static IMAGE: std::sync::OnceLock<ImageBuf> = std::sync::OnceLock::new();
    let image = IMAGE.get_or_init(|| ImageBuf::copy_from(&BundledGazetteer::get().name_image().unwrap()));
    NameFinder::from_bytes(image.bytes()).unwrap()
}

fn places(text: &str) -> Vec<&str> {
    let mut found = Vec::new();
    bundled().find_in_prose(text, &mut NameScratch::new(), &mut found);
    found.iter().filter(|m| m.score >= PLACE_SCORE).map(|m| &text[m.span.range()]).collect()
}

#[track_caller]
fn check(rows: &[(&str, &[&str])]) {
    for (text, want) in rows {
        assert_eq!(places(text), *want, "{text:?}");
    }
}

#[test]
fn words_in_lower_case_and_single_letters_are_no_places() {
    check(&[
        ("It was a nice day for reading.", &[]),
        ("The same young man held his tongue.", &[]),
        ("The buyer's price, 20 C, and vitamin K or H.", &[]),
        ("He paid 5 F, 3 M and 2 S.", &[]),
        ("Le matin, le train part.", &[]),
    ]);
}

#[test]
fn places_are_found_as_a_text_writes_them() {
    check(&[
        ("From Calcutta he sailed to Hong Kong and Yokohama.", &["Calcutta", "Hong Kong", "Yokohama"]),
        ("Paris is lovely in the spring.", &["Paris"]),
        ("SAN FRANCISCO -- The mayor said", &["SAN FRANCISCO"]),
        (
            "Rio de Janeiro, São Paulo, Zürich and Coeur d'Alene",
            &["Rio de Janeiro", "São Paulo", "Zürich", "Coeur d'Alene"],
        ),
        ("London-based, in Oslo harbour", &["London", "Oslo"]),
        ("(Osaka) \"Kyoto\" Ulm", &["Osaka", "Kyoto", "Ulm"]),
    ]);
}

#[test]
fn a_line_without_capitals_has_places_with_evidence() {
    check(&[
        ("i moved to austin, texas last year.", &["austin"]),
        ("we flew from london to paris and then took a train to berlin.", &["london", "paris", "berlin"]),
        ("my sister lives in new york now.", &["new york"]),
        ("new york", &["new york"]),
        ("in oslo", &["oslo"]),
        ("we saw oslo, zürich and houston on the way to são paulo", &["são paulo"]),
        ("offices in boston, austin and houston", &["boston", "austin", "houston"]),
        ("she wrote in houston’s heat, in zürich's rain", &["houston", "zürich"]),
        ("the city of alice; reading, pennsylvania and nice (france)", &["alice", "reading", "nice"]),
        ("in long beach", &["long beach"]),
        // The line counts, not the text, and a letter without case is none.
        ("Ann: Where to?\nbob: i moved to oslo\nANN: to Oslo?", &["oslo", "Oslo"]),
        ("東京 から in oslo", &["oslo"]),
    ]);
}

#[test]
fn a_word_in_a_line_without_capitals_is_no_place() {
    check(&[
        ("in nice weather, from reading and in mobile homes", &[]),
        ("her skills in reading and the police", &[]),
        ("a long beach, the long beach, a new york minute", &[]),
        ("the male residents, a mobile police unit", &[]),
        ("paris is lovely. alice went to florence", &[]),
        ("in oslo and alice went home", &["oslo"]),
        ("the new york times, the boston globe, new york university", &[]),
        ("at columbia university, from dover high school, on the new york stock exchange", &[]),
        ("the end, in the middle, or me", &[]),
        ("vive en la victoria, en el centro", &[]),
        // A line in lower case of a text that writes capitals elsewhere.
        ("It was late.\nin nice weather, reading\nIn Nice.", &["Nice"]),
        // One capital, and the writer marks names.
        ("I moved to austin and flew to paris in nice weather.", &[]),
    ]);
}

#[test]
fn a_name_of_ordinary_words_needs_evidence_in_a_line_without_capitals() {
    check(&[
        // A paragraph with hard line breaks has such lines in any text.
        (
            "He walked for hours and then\nsat down by the little rock near the\nbowling green, where the port said\n\
             nothing of ships. Later he went home.",
            &[],
        ),
        ("officials at the port said the ship was late.", &[]),
        ("the captain in port said that it was late.", &[]),
        ("the swift current took him under the southern cross.", &[]),
        ("we fished the trout river and the pine creek behind the west bend.", &[]),
        ("their winter haven has the grand rapids of the river", &[]),
        ("my tho was that it would rain", &[]),
        ("dio el paso; le chant des moines", &[]),
        ("i live in little rock", &["little rock"]),
        ("flights to grand rapids, a hotel in el paso", &["grand rapids", "el paso"]),
        ("she grew up in new haven’s suburbs, not in port said, egypt", &["new haven", "port said"]),
        ("little rock, arkansas is hot", &["little rock"]),
        ("moved from oslo to bowling green", &["oslo", "bowling green"]),
        // Nobody writes these for anything else.
        ("i love salt lake city and baton rouge", &["salt lake city", "baton rouge"]),
        // With capitals it is a name.
        ("Little Rock is hot. Port Said is hotter.", &["Little Rock", "Port Said"]),
    ]);
}

#[test]
fn a_word_of_another_language_needs_english_around_it_in_a_line_without_capitals() {
    check(&[
        ("em nome da empresa, in nome della legge, en salto alto", &[]),
        ("vive en paro; en amarillo; en lille by", &[]),
        ("nueve de julio, treinta y tres años, une eau claire, la casa grande", &[]),
        ("prince george was born. alice springs up. victoria falls asleep.", &[]),
        ("vive en la paz, y en las cruces", &[]),
        ("i live in la paz, near le havre, and work in la crosse", &["la paz", "le havre", "la crosse"]),
        ("i moved to prince george; in lille, from amarillo", &["prince george", "lille", "amarillo"]),
    ]);
}

#[test]
fn a_place_is_found_before_its_possessive() {
    check(&[
        ("Oslo's harbour and São Paulo’s parks", &["Oslo", "São Paulo"]),
        ("HONG KONG'S trams, St. John's, and Paris's cafés", &["HONG KONG", "St. John's", "Paris"]),
        ("Alice's cat, the man's hat, and C's rules", &[]),
        ("in Florence's museums", &["Florence"]),
        ("'s Oslo 's", &["Oslo"]),
    ]);
}

/// A match key folds other letters to `s` too (`ś`, `ş`, `š`, an `s` under
/// a combining mark), and they take more bytes than it. They are no
/// possessive, and the name before a real one ends where the text ends it.
#[test]
fn a_letter_that_folds_to_s_is_no_possessive() {
    for mark in ["'", "\u{2019}"] {
        for s in ["\u{15b}", "\u{15f}", "\u{161}", "\u{15a}", "s\u{308}", "\u{17f}"] {
            for name in ["Oslo", "Paris", "S\u{e3}o Paulo", "Reading"] {
                let text = format!("They walked to {name}{mark}{s} harbour, in {name}{mark}s rain.");
                assert_eq!(places(&text), [name], "{text:?}");
            }
        }
    }
}

#[test]
fn a_common_word_or_first_name_is_a_place_only_with_evidence() {
    check(&[
        ("Nice to meet you. Reading is fun. Mobile phones are banned.", &[]),
        ("Alice looked at Florence, and Mary told David.", &[]),
        ("They live in Nice, near Reading.", &["Nice", "Reading"]),
        ("The train from Florence was late.", &["Florence"]),
        ("Reading, MA 01867 and Mobile, Alabama", &["Reading", "Mobile"]),
        ("Florence, Italy; Nice, France; Reading, UK", &["Florence", "Nice", "Reading"]),
        ("RICHMOND, VIRGINIA", &["RICHMOND", "VIRGINIA"]),
        ("Alice, Mary and Florence", &[]),
        ("Victoria, MADE in haste", &[]),
        ("Austin, Al said", &[]),
        ("He moved to Austin and said to Victoria: go to Mary.", &["Austin"]),
        ("I flew to Boston, Austin and Phoenix.", &["Boston", "Austin", "Phoenix"]),
        ("Austin, Phoenix or Boston; Alice and Mary", &["Austin", "Phoenix", "Boston"]),
        ("We drove from Nice to Reading.", &["Nice", "Reading"]),
        ("Boston. Austin said no. (Boston) Austin", &["Boston", "Boston"]),
        // A comma alone is no list.
        ("In London, Alice went home. In Paris, Mary was late.", &["London", "Paris"]),
        ("Back in Boston, Austin's brother called.", &["Boston"]),
        ("Offices: London, Austin.", &["London", "Austin"]),
        ("London, Austin\nBoston", &["London", "Austin", "Boston"]),
    ]);
}

#[test]
fn the_words_around_a_name_show_a_place() {
    check(&[
        ("the city of Denver", &["Denver"]),
        ("The port of Houston and the streets of Florence", &["Houston", "Florence"]),
        ("Sofia is the capital of Bulgaria.", &["Sofia"]),
        ("Alice is a city in Texas.", &["Alice"]),
        ("The city of Alice is in Texas.", &["Alice"]),
        ("Shanghai is the largest city in China.", &["Shanghai"]),
        ("Phoenix was one of the fastest-growing cities", &["Phoenix"]),
        ("Denver (Colorado)", &["Denver"]),
        ("Florence (Italy) and Florence (South Carolina, USA)", &["Florence", "Florence"]),
        ("The Phoenix police said so. The Austin area grew.", &["Phoenix", "Austin"]),
        ("Houston police said so.", &["Houston"]),
        ("Welcome to Dallas!", &["Dallas"]),
        ("They landed at Houston. She arrived at\nCharlotte.", &["Houston", "Charlotte"]),
        ("Zoë fuhr nach Zürich; the mayor of Liege, née Côté, left.", &["Zürich", "Liege"]),
    ]);
}

#[test]
fn a_form_that_people_stand_in_counts_for_a_name_that_is_no_first_name() {
    check(&[
        ("He went to Shanghai.", &["Shanghai"]),
        ("We visited Shanghai last year.", &["Shanghai"]),
        ("They met at Phoenix and came to Dallas", &["Phoenix", "Dallas"]),
        ("Visit Cologne, Geneva or Bologna.", &["Cologne", "Geneva", "Bologna"]),
        ("She went to Alice and whispered. We visited Charlotte. They met at Florence", &[]),
        ("He went to Powell's and to Powell’s, and looked at Powell.", &[]),
        // Names of the list that are family names, and no words.
        ("He visited Castro in jail. He went to Hughes and asked. They met at Thompson.", &[]),
        ("He lives in Thompson.", &["Thompson"]),
        // The name goes on.
        ("at Mobile World Congress, went to Man United, works at Price Waterhouse, met at Bath & Body Works", &[]),
        ("They fired at Reading. Stones at Phoenix. She is good at Reading and writing.", &[]),
        // Shown as a place once, a large city is one in the whole text.
        (
            "Houston is hot. She lives in Houston. Austin laughed. He moved to Austin.",
            &["Houston", "Houston", "Austin"],
        ),
    ]);
}

#[test]
fn a_first_name_that_is_a_word_of_another_language_is_still_one() {
    check(&[
        ("He visited Leo. He went to Leo and then home. She sat at Leo’s desk.", &[]),
        ("They met at Gay and came to Van.", &[]),
        ("Boston and Leo went home.", &["Boston"]),
        ("Leo (Burkina Faso), and in Van", &["Leo", "Van"]),
        // The words among them that are no first names.
        ("We stayed at Essen for two days. He went to Hue.", &["Essen", "Hue"]),
    ]);
}

#[test]
fn a_name_without_evidence_stays_out() {
    check(&[
        ("Florence and Charlotte went home.", &[]),
        ("Charlotte said she was tired.", &[]),
        ("I saw Austin at the party.", &[]),
        ("Sydney hosted the games. Houston has a large port.", &[]),
        ("Reading police reports is dull. Male residents left.", &[]),
        ("Alice is a small town girl. Florence is the pride of the city.", &[]),
        ("Victoria (St. James) and the hand of Alice", &[]),
        ("He threw it at Alice, and Mary landed at Alice's feet.", &[]),
        // A list ends where the sentence goes on.
        ("Boston and Alice went home.", &["Boston"]),
        // Two cities, or two family names: the text does not tell.
        ("Mecca and Medina", &[]),
    ]);
}

#[test]
fn words_of_other_languages_need_evidence_too() {
    check(&[
        ("Hun er sød. Man kan ikke. Como é que foi? Jos haluat.", &[]),
        ("Das Essen am Ende. Die Länder im Nord Stream.", &[]),
        ("Sie wohnt in Essen und fuhr nach Bremen.", &["Essen", "Bremen"]),
        ("Elle habite à Nice, il vit en Santiago", &["Nice", "Santiago"]),
    ]);
}

#[test]
fn a_word_the_text_also_writes_in_lower_case_is_no_place_where_a_sentence_starts() {
    // `tak`, `medan`, `bol` and `surat` are cities, and words.
    check(&[
        ("Tak for det. Mange tak!", &[]),
        ("Hon läste medan han sov. Medan han sov, regnade det.", &[]),
        ("Bol raz jeden. Kto to bol?", &[]),
        ("Sebuah surat datang.\n\nSurat itu panjang.", &[]),
        // Inside a sentence the capital is a name's.
        ("Hon läste medan han reste till Medan i går.", &["Medan"]),
        // Without the word in lower case, nothing says it is one.
        ("Medan is a city on Sumatra.", &["Medan"]),
    ]);
}

#[test]
fn a_place_that_starts_the_name_of_an_organisation_is_none_by_itself() {
    check(&[
        ("The New York Times reported it on Monday.", &[]),
        ("She reads the Boston Globe and the London Evening Post.", &[]),
        ("At Columbia University, Dover High School and Dover Area High School", &[]),
        ("the New York Stock Exchange’s rules, Boston Globe's readers", &[]),
        ("The Boston Symphony Orchestra, Zürich Energy Research Associates, Oslo Shipping Ltd", &[]),
        ("SAN FRANCISCO CHRONICLE", &[]),
        ("He wrote to the Seattle\nTimes", &[]),
        // The names inside the refused one are none either.
        ("the San Diego Evening Tribune", &[]),
        // In a list with places too.
        ("From Paris, London University and Oslo", &["Paris", "Oslo"]),
        ("Boston Globe", &[]),
    ]);
}

#[test]
fn a_capital_after_a_place_does_not_make_an_organisation() {
    check(&[
        ("New York City, Hong Kong Island and Marion County", &["New York", "Hong Kong"]),
        ("the Boston Post Office, London School Road", &["Boston", "London"]),
        ("London Post office closed. The Boston School building burned.", &["London", "Boston"]),
        ("in the New York City Times index", &["New York"]),
        ("London Mayor Backs Times", &["London"]),
        ("They left Paris. Times were hard in Oslo; University fees rose.", &["Paris", "Oslo"]),
        ("in Boston times were hard", &["Boston"]),
        ("London\n\nTimes and places", &["London"]),
        // No common word gives the name of a team away.
        ("the Chicago Bulls", &["Chicago"]),
    ]);
}

#[test]
fn over_a_line_break_an_organisation_goes_on_only_in_a_sentence() {
    check(&[
        ("City: Boston\nCompany: Acme Tools\nLocation: London\nUniversity: Imperial", &["Boston", "London"]),
        ("City: Boston\r\nTimes: 9 to 5", &["Boston"]),
        ("Madrid\nUniversity of Alcala", &["Madrid"]),
        ("12 Long Street, Boston\nUniversity of the Arts", &["Boston"]),
        ("| Zürich\nInstitute | 1902", &["Zürich"]),
        ("He moved to Chicago\nSchool starts on Monday.", &["Chicago"]),
        ("office: in oslo\ncompany: acme\nwe moved to oslo\nschool starts on monday", &["oslo", "oslo"]),
        ("We read it in the New York\nTimes last week.", &[]),
        ("They met at Oxford\n    University. The Boston Symphony\nOrchestra played.", &[]),
        ("We were in London\nUniversity Press rooms.", &[]),
        ("He lives in London\nUniversity fees rose again.", &["London"]),
        ("He was born in Boston\nCollege was hard for him.", &["Boston"]),
        ("We walked through London\nExchange rates were bad. Off to Paris\nTimes were good.", &["London", "Paris"]),
        ("we read it in the new york\ntimes last week.", &[]),
    ]);
}

#[test]
fn an_organisation_ends_where_its_field_does() {
    check(&[
        ("City: London   School: Eton", &["London"]),
        ("City: London Company: Acme", &["London"]),
        (
            "Boston\tCompany: Acme\nOslo\tUniversity\t1811\n2\tLondon\tSchool of Economics",
            &["Boston", "Oslo", "London"],
        ),
        ("London Times: the paper", &[]),
        // The name of the next field has more words.
        ("City: Boston Post code: 02118; Town: London Post code W1K 1QA", &["Boston", "London"]),
        ("City: London Company name: Acme", &["London"]),
        ("City: Boston School district: 5", &["Boston"]),
        ("City: London University attended last: Eton", &["London"]),
        ("City of birth of the applicant: Boston Company: Acme", &["Boston"]),
        ("Address: 12 High St, London Post code: W1", &["London"]),
        ("We moved to London\nPost code: W1. He left London\nTimes open: 9 to 5", &["London", "London"]),
        ("City: London Company name in full: Acme", &["London"]),
        ("City: London University\nName: Eton", &[]),
        ("in london post code w1. a job in boston post office", &["london", "boston"]),
        // A sentence that a colon comes in later has an organisation.
        ("the London Times said last week that: no", &[]),
        ("in the London\nTimes last week: no", &[]),
        ("City: London University of the Arts in 1999: no", &[]),
    ]);
}

#[test]
fn a_place_after_a_preposition_leaves_the_next_name_to_itself() {
    check(&[
        ("In Detroit Ford Motor Company announced a deal.", &["Detroit"]),
        ("Yesterday in Tokyo Sony Corp. said profit rose.", &["Tokyo"]),
        ("in Paris Columbia University students met", &["Paris"]),
        ("in London University rooms, in the Boston Symphony Orchestra", &[]),
    ]);
}

#[test]
fn a_name_after_a_title_or_a_first_name_is_a_persons() {
    check(&[
        ("Lady Warwick", &[]),
        ("Mr. Ogden and Mrs. Pendleton met Ms. Hanover, Sir Leicester and DR WINSLOW.", &[]),
        ("Captain Winslow’s ship, Vice-President Ogden's men, Mr. Jack Lawton", &[]),
        ("Jack Lawton and ELIZA WARWICK wrote to Zürich.", &["Zürich"]),
        // Wherever else the text has it, before and after.
        ("Warwick laughed. Lady Warwick rose, and Warwick’s hat fell; poor Warwick", &[]),
        // With evidence it is a place, and then the text has both.
        ("Lady Warwick lives in Warwick. Warwick is small.", &["Warwick", "Warwick"]),
        ("Lady Warwick went from Oslo to Warwick", &["Oslo", "Warwick"]),
    ]);
}

/// `Dr` is a street, too, and an office has the title of the person in it.
#[test]
fn a_title_that_ends_a_longer_name_or_its_line_makes_no_person() {
    check(&[
        ("12 Harbor Dr\nBoston, MA. The Boston team shipped it. Boston is cold.", &["Boston", "Boston", "Boston"]),
        ("450 Harbor Dr. Warwick; 9 Dr Dover; Notre-Dame Paris", &["Warwick", "Dover", "Paris"]),
        ("Office of the Governor\nWarwick, RI 02886", &["Warwick"]),
        ("Ministry of Justice\r\nOslo, Norway", &["Oslo"]),
        ("Burger King Warwick opened. Warwick queues were long.", &["Warwick", "Warwick"]),
        // A state or a country after the name says more than a title.
        ("Mr. Warwick, RI", &["Warwick"]),
        ("Dr. Warwick, MA 02118; Jack Lawton, Oklahoma", &["Warwick", "Lawton"]),
        // A degree, and the next person.
        ("Jack Ogden, MD, spoke first. Ogden is a surgeon. Dr. Eliza Lawton, MA 1990, did not.", &[]),
        ("Eliza Pendleton, PA; Mr. Lawton, MS (1990)", &[]),
        ("Eliza Warwick, Georgia and I left.", &[]),
        // A ship, and a doctor of a text in capitals.
        ("MS Oslo sailed. DR OSLO SPOKE.", &["Oslo"]),
        // The fields of a table.
        ("Dr\tOslo\nJack\tWarwick\nMary   Dover", &["Oslo", "Warwick", "Dover"]),
    ]);
}

#[test]
fn a_first_name_that_is_a_word_or_ends_a_longer_name_makes_no_person() {
    check(&[
        ("12 Park Lane Warwick; Hampstead Heath Dover, Trinity Galway", &["Warwick", "Dover", "Galway"]),
        ("Von Bergen fuhr er weiter. Bergen ist schön.", &["Bergen", "Bergen"]),
        ("Una Zaragoza más abierta. Zaragoza crece.", &["Zaragoza", "Zaragoza"]),
        ("Hotel Jack Warwick is full.", &["Warwick"]),
        // More first names, or a word that starts the sentence.
        ("Then John Edward Lawton spoke. Poor Eliza Pendleton!", &[]),
    ]);
}

#[test]
fn a_name_the_text_gives_to_a_person_comes_back_with_evidence() {
    check(&[(
        "Lady Warwick lives here. Then Warwick slept. He went to Warwick. She stayed at Warwick. We visited Warwick.",
        &["Warwick", "Warwick", "Warwick", "Warwick"],
    )]);
}

#[test]
fn a_word_that_is_no_title_or_first_name_leaves_the_place() {
    check(&[
        ("St. Oslo, the captain London knew, my lady Paris", &["Oslo", "London", "Paris"]),
        ("I met Jack. Warwick is far. He saw the Lady, Paris and Rome.", &["Warwick", "Paris", "Rome"]),
        ("Mr.\n\nOslo", &["Oslo"]),
        // First names that are words, months, countries or places.
        ("Will London win? Early Boston maps. In June Paris is full.", &["London", "Boston", "Paris"]),
        ("Atlanta, Georgia Boston, Virginia Ireland Dublin", &["Atlanta", "Boston", "Dublin"]),
        ("San Diego Boston Paris", &["San Diego", "Boston", "Paris"]),
        ("Warwick is far from Oslo.", &["Warwick", "Oslo"]),
    ]);
}

#[test]
fn a_place_after_a_city_that_is_a_first_name_too_is_no_person() {
    check(&[
        ("The Sydney Melbourne route is busy.", &["Melbourne"]),
        ("Cheap Dallas Chicago flights are rare. Chicago is windy.", &["Chicago", "Chicago"]),
        ("Houston Chicago Boston in one week.", &["Chicago", "Boston"]),
        ("Charlotte Atlanta flights were late.", &["Atlanta"]),
        ("Florence Rome Naples by train.", &["Rome", "Naples"]),
        ("Victoria Vancouver", &["Vancouver"]),
        ("Santiago Zürich Lima", &["Zürich", "Lima"]),
        // A first name that is no place, and a title, still make a person.
        ("Jack Lawton, Mrs. Florence Lawton, Lady Vancouver", &[]),
    ]);
}

#[test]
fn a_refused_name_leaves_the_names_beside_and_inside_it() {
    check(&[("Nice Paris, and in new York City", &["Paris"]), ("Same London fog", &["London"])]);
}

/// Every byte length of a text around a name, with letters of two, three
/// and four bytes on both sides.
#[test]
fn text_next_to_a_name_is_read_at_character_boundaries() {
    for before in ["", " ", "é ", "東 ", "😀 ", "à ", "x\u{301} ", "\u{FEFF}", "\r\n", "\n\n", "in\u{A0}"] {
        for after in ["", " ", ", é", ", 東京", ", 😀", ", MA", ", M\u{301}A", ",", ", ", "\u{301}", ", Côte d’Ivoire"]
        {
            for name in ["Reading", "Paris", "Medan"] {
                let text = format!("{before}{name}{after}");
                let found = places(&text);
                assert!(found.len() <= 1, "{text:?}: {found:?}");
                if name == "Paris" && !after.starts_with('\u{301}') {
                    assert_eq!(found, ["Paris"], "{text:?}");
                }
            }
        }
    }
}

/// Texts of random pieces: names, titles, the words the rules read, marks,
/// letters of one to four bytes and letters whose fold is shorter or longer
/// than they are. Nothing panics, and every name is a span of the text on
/// character boundaries. The places are in order without overlaps, and so
/// are the names around them, each with the whole of one place inside.
#[test]
fn random_texts_give_spans_of_the_text() {
    const PIECES: &str = "Oslo|oslo|OSLO|New York|new york|San Gabriel|Reading|reading|Nice|Alice|alice|Houston|houston|\
                          Shanghai|Warwick|warwick|S\u{e3}o Paulo|s\u{e3}o paulo|Z\u{fc}rich|Coeur d'Alene|Medan|medan|\
                          St. John's|Times|times|High School|University|Office|Press|of Art|School of|Bank of|E.|&|City|County|Mr.|Mrs|Lady|lady|Dr|Jack|jack|\
                          Eliza|in|In|to|at|of|the city|capital|moved|went|landed|welcome|visited|and|or|is a city|is the|\
                          largest|city|police|airport|MA|Texas|texas|(Colorado)|(|)|, |,|.|!|'s|\u{2019}s|'|\u{2019}|\
                          \u{2019}\u{15b}|'\u{15f}|-|\n|\n\n|\r\n|\t|\u{a0}|\u{200b}|\u{feff}|\u{301}|\u{130}|\u{131}|\
                          \u{17f}|\u{df}|\u{1e9e}|\u{fb01}|\u{212a}|\u{e9}|\u{c0}|\u{e0}|\u{6771}\u{4eac}|\u{1f600}|\
                          \u{10400}|\u{1d400}|20|C";
    let pieces: Vec<&str> = PIECES.split('|').collect();
    let mut state = 5074u64;
    let mut below = |n: usize| {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) % n as u64) as usize
    };
    let finder = bundled();
    let (mut scratch, mut found, mut text) = (NameScratch::new(), Vec::new(), String::new());
    let (mut places, mut longer) = (0, 0);
    for _ in 0..20_000 {
        text.clear();
        for _ in 0..1 + below(12) {
            text.push_str(pieces[below(pieces.len())]);
            text.push_str(["", " ", " ", " "][below(4)]);
        }
        found.clear();
        finder.find_in_prose(&text, &mut scratch, &mut found);
        assert!(found.is_sorted_by_key(|m| m.span), "{text:?}: {found:?}");
        for m in &found {
            assert!(m.span.start < m.span.end && text.get(m.span.range()).is_some(), "{text:?}: {found:?}");
        }
        let (inside, around): (Vec<&NameMatch>, Vec<&NameMatch>) =
            found.iter().partition(|m| m.kind == NameKind::Location);
        for names in [&inside, &around] {
            assert!(names.windows(2).all(|m| m[0].span.end <= m[1].span.start), "{text:?}: {found:?}");
        }
        for m in &around {
            let is_in = |p: &&&NameMatch| p.span.start < m.span.end && p.span.end > m.span.start;
            let mut touched = inside.iter().filter(is_in);
            assert!(touched.clone().any(|p| p.key == m.key), "{text:?}: {found:?}");
            assert!(touched.all(|p| p.span.start >= m.span.start && p.span.end <= m.span.end), "{text:?}: {found:?}");
        }
        places += inside.len();
        longer += around.len();
    }
    assert!(places > 5_000 && longer > 500, "{places} and {longer} names are too few to say much");
}

fn run(step: NameAnnotator, text: &str) -> (Vec<String>, u64) {
    use turbo_analysis::Annotator;
    let hash = step.config_hash();
    let (mut spans, mut types) = (Vec::new(), Vec::new());
    turbo_tokenize::word_tokens(text, turbo_tokenize::WordTokenizer::DEFAULT_MAX_TOKEN_LENGTH, &mut spans, &mut types);
    let mut token_spans = Spans::new(ViewId::SOURCE);
    for s in spans {
        token_spans.push(s);
    }
    let mut doc = Document::new(text);
    doc.add(&Key::DEFAULT, Tokens { spans: token_spans, sentence: None }, Provenance::by("test")).unwrap();
    let analyzer = Analyzer::builder().add(step).given(Key::<Tokens>::DEFAULT).build().unwrap();
    analyzer.run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
    let entities = doc.get::<Entities>().unwrap();
    (entities.spans.iter().map(|(_, s)| text[s.range()].to_string()).collect(), hash)
}

#[test]
fn the_step_reads_every_name_unless_it_is_told_to_read_prose() {
    let text = "It was a nice day for reading in Paris.";
    let (all, all_hash) = run(NameAnnotator::new(bundled()), text);
    assert_eq!(all, ["nice", "reading", "Paris"]);
    let (prose, prose_hash) = run(NameAnnotator::new(bundled()).with_policy(NamePolicy::Prose), text);
    assert_eq!(prose, ["Paris"]);
    assert_ne!(all_hash, prose_hash, "a graph names the policy that made it");
}

/// A script without capitals writes no name differently from a word, so
/// its names are read as they stand, two characters long or not.
#[test]
fn names_of_a_script_without_case_are_read_as_they_stand() {
    let entry = GazetteerEntry::new(EntryParts {
        source: "test".into(),
        record_id: "1".into(),
        name: "東京".into(),
        alternate_names: vec!["서울".into()],
        location: GeoPoint::new(35.7, 139.7).unwrap(),
        bounding_box: None,
        country_code: None,
        containment: Vec::new(),
        population: 1,
        feature_class: Some(FEATURE_CLASS_CITY.into()),
        attributes: Vec::new(),
    })
    .unwrap();
    let gazetteer = InMemoryGazetteer::from_entries(&[entry]).unwrap();
    let image = ImageBuf::copy_from(&gazetteer.name_image().unwrap());
    let finder = NameFinder::from_bytes(image.bytes()).unwrap();
    for text in ["東京 2020", "서울 여행"] {
        let (mut all, mut prose) = (Vec::new(), Vec::new());
        finder.find(text, &mut NameScratch::new(), &mut all);
        finder.find_in_prose(text, &mut NameScratch::new(), &mut prose);
        let names = |found: &[NameMatch]| found.iter().map(|m| (m.span, m.key)).collect::<Vec<_>>();
        assert_eq!(names(&all), names(&prose), "{text:?}");
        assert!(prose[0].score >= PLACE_SCORE && all[0].score == 0.0);
    }
}
