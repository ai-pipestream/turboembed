//! Street addresses as Swedish, Danish, Norwegian, Finnish, Polish and
//! Czech texts write them, and text that only looks like one. The house
//! numbers are made up, and the streets are common names of streets.

mod support;

use support::*;
use turbo_pii::{Extractor, Pack, PiiDetector, PiiKind};

/// The text with its address in brackets.
const NORDIC: [&str; 111] = [
    // Swedish.
    "Jag bor p\u{e5} [Storgatan 5].",
    "[Storgatan 5], 111 23 Stockholm",
    "[Sveav\u{e4}gen 44]",
    "Vi bor p\u{e5} [Drottninggatan 12 B] i Stockholm.",
    "[Drottninggatan 12B], 111 51 Stockholm",
    "[Norra Hamngatan 14], G\u{f6}teborg",
    "[Vasagatan 5 lgh 1102]",
    "[Storgatan 11-13] och [Kungsgatan 2]",
    "[Olof Palmes gata 5]",
    "[Folke Bernadottes v\u{e4}g 7]",
    "[Kyrkogr\u{e4}nden 3]",
    "[Stortorget 7], 111 29 Stockholm",
    "[Stortorget 7], SE-111 29 Stockholm",
    "Adress: [Stortorget 7]",
    "[Ringv\u{e4}gen 100]",
    "[STORGATAN 5], STOCKHOLM",
    "Butiken p\u{e5} [Storgatan 5] \u{e4}r st\u{e4}ngd.",
    // Danish.
    "[\u{d8}stergade 12], 1100 K\u{f8}benhavn K",
    "[\u{d8}stergade 12]",
    "Jeg bor p\u{e5} [N\u{f8}rrebrogade 14, 2. th].",
    "[N\u{f8}rrebrogade 14, st. tv], 2200 K\u{f8}benhavn N",
    "[N\u{f8}rrebrogade 14 1. mf]",
    "[Strandvejen 12]",
    "[Jagtvej 69 B]",
    "[Store Kongensgade 40]",
    "[Magstr\u{e6}de 7]",
    "[H.C. \u{d8}rsteds Vej 50]",
    "[Frederiksberg All\u{e9} 5], 1820 Frederiksberg",
    "[Nytorv 5], 1450 K\u{f8}benhavn K",
    // Norwegian.
    "Jeg bor i [Karl Johans gate 22].",
    "[Karl Johans gate 22]",
    "[Storgata 5], 0155 Oslo",
    "[Storgata 5]",
    "[Kirkeveien 3]",
    "[R\u{e5}dhusgaten 5 A]",
    "Kontoret i [Kongens gate 5] er stengt.",
    "[Kongens gate 5], 0153 Oslo",
    "Adresse: [Kongens gate 5]",
    "[St. Olavs gate 21], N-0165 Oslo",
    "[Olav Kyrres vei 5]",
    "[Ringveien 3], 0368 Oslo",
    // Every word of the name, not only the last.
    "[Vester Voldgade 12]",
    "[Vester Farimagsgade 5]",
    "[N\u{f8}rre Farimagsgade 13], 1364 K\u{f8}benhavn K",
    "[\u{d8}ster Farimagsgade 5]",
    "[S\u{f8}nder Boulevardsgade 5]",
    "[Birger Jarlsgatan 5]",
    "Kontoret p\u{e5} [Birger Jarlsgatan 5], Stockholm",
    "[S:t Eriksgatan 48]",
    "[Gl. Kongevej 60]",
    "[Kongens Nytorv 5], 1050 K\u{f8}benhavn K",
    "[Pieni Roobertinkatu 9]",
    "[Iso Roobertinkatu 9]",
    "[Karl Johansgate 22], 0159 Oslo",
    // A word that opens the sentence, or a name the street has no part in.
    "Bes\u{f6}k [Rosenlundsgatan 5].",
    "Adress [Rosenlundsgatan 5]",
    "Stockholm [Kungsgatan 5]",
    "Stockholm [Hornsgatan 5]",
    "birger [Jarlsgatan 5]",
    "NyBirger [Jarlsgatan 5]",
    "XS:t [Eriksgatan 5]",
    "[Paul ALL\u{c9} 5], 1820 Frederiksberg",
    "Fredag [Hornsgatan 5]",
    "Anna Svensson [Birger Jarlsgatan 5]",
    "Anna Berg [Storgatan 5]",
    "Vi [Vester Voldgade 12]",
    "ritad av [Storgatan 5]",
    // Words that go on with the sentence.
    "[Storgatan 5] tel 08-555 01 23",
    "[Storgatan 5] tlf. 22 55 01 23",
    "Vi ses p\u{e5} [Drottninggatan 5] klockan 10",
    "[Storgatan 5] v\u{e5}n 3",
    "Butikken i [Storgata 5] \u{e5}pner",
    "Butiken p\u{e5} [Storgatan 5] \u{f6}ppnar kl 10",
    "[\u{d8}stergade 12] \u{e5}bner i dag",
    "[H\u{e4}meenkatu 5] puh. 09 555 0123",
    "[H\u{e4}meenkatu 5] klo 10",
    // Postal codes in the other ways to write them.
    "[Stortorget 1], 9008 Troms\u{f8}",
    "[Stortorget 7], 11129 Stockholm",
    "[R\u{e5}dhuspladsen 1], 1550 K\u{f8}benhavn V",
    "[Kungstr\u{e4}dg\u{e5}rdsplatsen 5], 11147 Stockholm",
    // A letter that is part of the next word is none of the address.
    "[Storgatan 12] B-ing\u{e5}ngen",
    "[Storgatan 12] I huset finns en butik",
    "[Marx vei 5]",
    "[Franz vei 5]",
    // Endings that other words have too, with a sign of an address.
    "[Vasagata 5]",
    "[Olav Duuns veg 5]",
    "Vi bor i [Olavs veg 5].",
    "[Olavs veg 5], 7033 Trondheim",
    "[Mets\u{e4}l\u{e4}ntie 5]",
    "[Py\u{f6}r\u{e4}tie 5]",
    // Finnish.
    "[H\u{e4}meenkatu 12 A 4], 33100 Tampere",
    "[H\u{e4}meenkatu 12 A 4]",
    "Asun osoitteessa [Mannerheimintie 12 A 3].",
    "[Mannerheimintie 12 A 3]",
    "[Mannerheimintie 12]",
    "[H\u{e4}meentie 5]",
    "[Turuntie 5], 00100 Helsinki",
    "[Turuntie 5 B 12]",
    "Osoite: [Koulutie 5]",
    "[Koivukuja 5]",
    "[Mets\u{e4}polku 5 B]",
    "[Pohjoisesplanadi 5]",
    "[Kauppatori 5], 20100 Turku",
    "[It\u{e4}inen Pitk\u{e4}katu 5]",
    "Kauppa sijaitsee osoitteessa [H\u{e4}meenkatu 12] ja on auki.",
    // Offsets: a byte order mark and no-break spaces.
    "\u{feff}[\u{d8}stergade\u{a0}12],\u{a0}1100\u{a0}K\u{f8}benhavn\u{a0}K",
    "\u{feff}\u{c5}sa, [Sveav\u{e4}gen\u{a0}44\u{a0}B]\u{feff}",
    "\u{feff}P\u{e4}iv\u{e4}\u{e4}: [H\u{e4}meenkatu\u{202f}12\u{a0}A\u{a0}4]\u{201d}",
    // Two in one text, with a German and an English one.
    "[Lindenstra\u{df}e 5] und [Storgatan 5]",
    "[7 Savile Row] and [Karl Johans gate 22]",
    "[Karl Johans gate 22] and gate 22",
];

const SLAVIC: [&str; 58] = [
    // Polish.
    "[ul. Marsza\u{142}kowska 12], 00-590 Warszawa",
    "Mieszkam przy [ul. Marsza\u{142}kowskiej 12 m. 4].",
    "Adres: [ul. D\u{142}uga 7], 00-238 Warszawa.",
    "[ul. D\u{142}uga 7 m. 4]",
    "[ul. D\u{142}uga 7 lok. 4]",
    "[ul. D\u{142}uga 7/4]",
    "[ul. D\u{142}uga 7a/4], Krak\u{f3}w",
    "[ul.D\u{142}uga 7]",
    "[Ul. D\u{142}uga 7] jest zamkni\u{119}ta.",
    "[al. Jerozolimskie 44]",
    "[al. Jana Paw\u{142}a II 12]",
    "[pl. Zbawiciela 1]",
    "[pl. Zbawiciela 1 m. 5]",
    "[ul. 3 Maja 5]",
    "[ul. 11 Listopada 12]",
    "[ul. gen. Andersa 5]",
    "[ul. \u{15b}w. Jana 5]",
    "[ul. J. S\u{142}owackiego 5]",
    "Sklep przy [ulicy D\u{142}ugiej 7] w Krakowie",
    "[ulica D\u{142}uga 7]",
    "[Aleje Jerozolimskie 44]",
    "na [placu Zbawiciela 1]",
    "[ul. D\u{142}uga 7] i [ul. Kr\u{f3}tka 2]",
    // Every part of the name.
    "[ul. Plac Wolno\u{15b}ci 5]",
    "[ul. \u{17b}wirki i Wigury 5]",
    "[ul. Jana Henryka Marii D\u{105}browskiego 5]",
    "[ul. D\u{142}uga 7 mieszkanie 4]",
    "[ul. D\u{142}uga 1939], 00-238 Warszawa",
    "[ul. \u{17b}wirki i Wigury 5], 02-091 Warszawa",
    "[ul. 28 Czerwca 5]",
    "[ul. 27 Grudnia 5], Pozna\u{144}",
    // Words that go on with the sentence.
    "[ul. D\u{142}uga 7] tel. 22 555 01 23",
    "Spotkanie przy [ul. D\u{142}ugiej 7] o godzinie 10",
    "[ul. D\u{142}uga 7] kom. 601 555 012",
    "Adresa: [Vinohradsk\u{e1} 12] tel. 601 555 012",
    // Czech and Slovak.
    "[V\u{e1}clavsk\u{e9} n\u{e1}m\u{11b}st\u{ed} 1], 110 00 Praha",
    "[n\u{e1}m\u{11b}st\u{ed} M\u{ed}ru 5], 120 00 Praha 2",
    "[n\u{e1}m. M\u{ed}ru 5], 120 00 Praha 2",
    "[N\u{e1}rodn\u{ed} t\u{159}\u{ed}da 5], 110 00 Praha 1",
    "[Smetanovo n\u{e1}b\u{159}e\u{17e}\u{ed} 12], 110 00 Praha",
    "[Vinohradsk\u{e1} 12], 120 00 Praha 2",
    "[Vinohradsk\u{e1} 1234/12], 120 00 Praha 2",
    "[Karlova 5], 110 00 Praha 1",
    "Bydl\u{ed}m na adrese [Vinohradsk\u{e1} 12], Praha.",
    "Adresa: [V\u{e1}clavsk\u{e9} n\u{e1}m\u{11b}st\u{ed} 1]",
    // Names that start with a preposition, a short word for a square, and a postal code without its space.
    "[Na P\u{159}\u{ed}kop\u{11b} 12], 110 00 Praha 1",
    "[Pod Ka\u{161}tany 3], 160 00 Praha",
    "[U Lu\u{17e}ick\u{e9}ho semin\u{e1}\u{159}e 5], 118 00 Praha",
    "[V\u{e1}clavsk\u{e9} n\u{e1}m. 5], 110 00 Praha",
    "[HLAVN\u{c1} ULICA 12]",
    "[Hlavn\u{ed} ulici 12]",
    "[Vinohradsk\u{e1} 12], 12000 Praha 2",
    "[N\u{e1}rodn\u{ed} t\u{159}. 5], 110 00 Praha 1",
    "[ulice Hlavn\u{ed} 5], Brno",
    "v [ulici Hlavn\u{ed} 5]",
    "[Hlavn\u{e1} ulica 12], Bratislava",
    // Offsets.
    "\u{feff}\u{141}\u{f3}d\u{17a}, [ul.\u{a0}\u{17b}eromskiego\u{a0}5\u{a0}m.\u{a0}4]\u{201d}",
    "\u{feff}\u{158}\u{ed}p: [V\u{e1}clavsk\u{e9}\u{a0}n\u{e1}m\u{11b}st\u{ed}\u{a0}1],\u{a0}110 00\u{a0}Praha",
];

const NOT_FOUND: [&str; 145] = [
    // Counts, measures, times and years after a street.
    "P\u{e5} Storgatan 12 personer skadades",
    "Storgatan 30 km/h",
    "Storgatan 12.30",
    "Storgatan 12:30",
    "Storgatan 1950",
    "Storgatan 2010 och Kungsgatan 2011",
    "Storgatan 5%",
    "Storgatan 5 miljoner",
    "Storgatan 5 10 personer",
    "I N\u{f8}rregade 12 mennesker",
    "H\u{e4}meenkatu 12 henkil\u{f6}\u{e4}",
    "Stortorget 7",
    "Stortorget 5 personer",
    "ul. D\u{142}uga 7 os\u{f3}b",
    "ul. D\u{142}uga 1939",
    "ul. D\u{142}uga 7 m d\u{142}ugo\u{15b}ci",
    "ul. D\u{142}uga 12.30",
    "ul. D\u{142}uga 05",
    "ul. D\u{142}uga 5%",
    "H\u{e4}meenkatu 12 A 4,5",
    "Delta\u{2019}s vei 5",
    // Numbered roads and railways.
    "Riksv\u{e4}gen 40",
    "Riksv\u{e4}g 40",
    "L\u{e4}nsv\u{e4}g 222",
    "J\u{e4}rnv\u{e4}gen 5",
    "Motorv\u{e4}gen 4",
    "Hovedvej 11",
    "Motorvejen 5",
    "Ringvej 3",
    "Ring 3",
    "Riksvei 4",
    "Fylkesvei 120",
    "Maantie 40",
    "Valtatie 3",
    // The kind of street with no name.
    "Gatan 5",
    "V\u{e4}gen 5",
    "Vejen 12",
    "Gata 5",
    "Katu 5",
    "Tie 5",
    "En gata 5",
    "ulica 7",
    "ul. 7",
    "ul. 12, 5",
    "n\u{e1}m\u{11b}st\u{ed} 5",
    // Airport gates, and streets whose name ends in `gate`.
    "Gate 22",
    "gate 22",
    "The flight leaves from gate 22.",
    "At Gate 22",
    "Dallas gate 22",
    "Las Vegas gate 22",
    "Delta's gate 22",
    "United Airlines gate 22",
    "I am at Dulles gate 22 now.",
    "Watergate 2",
    "Bishopsgate 22",
    // Words of other languages in the same letters.
    "Vakantie 5",
    "Vakantie 2012",
    "Politie 12",
    "Editie 3",
    "Partie 3",
    "Garantie 5",
    "Sortie 5",
    "Katie 5",
    "Auntie 5",
    "Brigade 5",
    "Panzerbrigade 21",
    "Renegade 3",
    "Regata 5",
    "Fregata 5",
    "Masterplan 5",
    "Masterplan 5, 2010 Edition",
    "Business Plan 5, 1234 Main",
    "Norvegen 5",
    "Genvej 2",
    "Paul all\u{e9} 5",
    // Names of places and people, and words of trade, in the same letters.
    "Albirex Niigata 3",
    "Niigata 3, 12345 Berlin",
    "Niigata 2-1",
    "Yamagata 3",
    "Yuji Nagata 5",
    "Sant'Agata 3",
    "Sant\u{2019}Agata 3",
    "Qualit\u{e4}tsgarantie 10 Jahre",
    "Qualit\u{e4}tsgarantie 10",
    "Mobilit\u{e4}tsgarantie 5 Jahre",
    "K\u{f6}rperpartie 5",
    "H\u{e4}ngepartie 2",
    "Ges\u{e4}\u{df}partie 3",
    "Universit\u{e4}tspartie 3",
    "Garantie 24 A 3",
    "Vakantie 5 A 3",
    "Diplomatie 5 A 3",
    "Politie 5 A 3",
    "Editie 3 B 2",
    "Sortie 5 A 3",
    "Residentie 5 A 3",
    "K\u{e4}uferdemokratie 5",
    "Regierungsdelegata 3",
    "Colgate 5, 2010 Edition",
    "El tren se aleja Madrid 5",
    "Sainsburys veg 3 for 2",
    "Morrisons veg 5",
    "At Morrisons veg 5",
    "Genova 5, 100 20 Milano",
    "Moldova 5, 300 20 Chisinau",
    "V Praze 5, 150 00 Praha",
    "Praha 5, 150 00 Praha",
    // Abbreviations of other words.
    "Smith et al. Nature 5",
    "Smith et al. Science 12, 55",
    "pl. 12",
    "al. 5",
    "UL 94",
    "UL Listed 5",
    "goose, pl. geese 3",
    "cons\u{fa}ltese al. 5",
    // Czech without a postal code, and other names before a number.
    "Vinohradsk\u{e1} 12",
    "Bydl\u{ed} v Praze 5",
    "Praha 5",
    "Sparta 3, Slavia 2",
    "V\u{e1}clavsk\u{e9} n\u{e1}m\u{11b}st\u{ed} 1",
    "na n\u{e1}m. 5, 110 00 Praha",
    "ul. D\u{142}uga i 5",
    "N\u{e1}rodn\u{ed} 5",
    "Druh\u{e1} 12, 120 lid\u{ed}",
    "5. t\u{159}\u{ed}da 3",
    // Lower case, a hyphen, and digits that go on.
    "p\u{e5} storgatan 5",
    "E4-v\u{e4}gen 10",
    "Storgatan-5",
    "Storgatan 12345",
    "Storgatan 05",
    "Storgatan 5/6/2010",
    "ul. D\u{142}uga 7/9/2010",
    "ul. D\u{142}uga 12345",
    "ul. D\u{142}uga, 7 dni",
    // A year, and postal codes of other countries.
    "ul. D\u{142}uga 1999, 12345 Berlin",
    "Karlova 5, 12345 Berlin",
    "D\u{142}uga 7 Maja 5",
    "ul. d\u{142}uga 7",
    "Storgatan",
    "Karl Johans gate",
    "Mannerheimintie",
    "12",
    "12 A 4",
    "33100 Tampere",
];

fn streets() -> PiiDetector {
    only(Extractor::UsAddress, &[PiiKind::StreetAddress])
}

#[track_caller]
fn assert_addresses(sources: &[&str]) {
    let d = streets();
    let mut wrong = Vec::new();
    for source in sources {
        let text = source.replace(['[', ']'], "");
        let want: Vec<&str> = source.split('[').skip(1).map(|s| s.split(']').next().unwrap()).collect();
        let found = covered(&d, &text);
        if found != want {
            wrong.push((source, found.join(" | ")));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn swedish_danish_norwegian_and_finnish_addresses() {
    assert_addresses(&NORDIC);
    assert_addresses(&["[Erik Dahlbergsgatan 5]", "[Carl Gustaf Ekmansgatan 5]", "[Magnus Ladul\u{e5}sgatan 5]"]);
    for name in ["Johans", "Gustavs", "Gustafs"] {
        assert_addresses(&[&format!("[Karl {name}gatan 5]"), &format!("[Carl {name}gatan 5]")]);
    }
}

#[test]
fn polish_and_czech_addresses() {
    assert_addresses(&SLAVIC);
}

#[test]
fn numbers_after_a_name_that_are_no_house() {
    let d = streets();
    let wrong: Vec<_> = NOT_FOUND.iter().map(|text| (text, covered(&d, text))).filter(|(_, c)| !c.is_empty()).collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// One line for each ending, and for each word before it that keeps an
/// address from being one. The endings of the last group need the postal
/// code.
#[test]
fn every_ending_and_every_word_that_is_no_street() {
    let d = streets();
    let check = |text: &str, want: &[&str]| assert_eq!(covered(&d, text), want, "{text}");
    for name in [
        "Storgatan",
        "Sveav\u{e4}gen",
        "Kyrkogr\u{e4}nden",
        "Kyrkogr\u{e4}nd",
        "\u{d8}stergade",
        "Strandvejen",
        "Jagtvej",
        "Magstr\u{e6}de",
        "Storgata",
        "R\u{e5}dhusgaten",
        "Kirkeveien",
        "Kyrkjevegen",
        "H\u{e4}meenkatu",
        "Koivukuja",
        "Mets\u{e4}polku",
        "Pohjoisesplanadi",
        "Helsingintie",
    ] {
        check(&format!("{name} 5"), &[&format!("{name} 5")]);
    }
    for (name, code) in [
        ("Ekv\u{e4}g", "111 23 Stockholm"),
        ("Stortorget", "111 23 Stockholm"),
        ("Stortorg", "111 23 Stockholm"),
        ("J\u{e4}rntorgsplatsen", "413 04 G\u{f6}teborg"),
        ("Mosebacksplan", "111 23 Stockholm"),
        ("Skogsstigen", "111 23 Stockholm"),
        ("Skogsbacken", "111 23 Stockholm"),
        ("Strandall\u{e9}n", "111 23 Stockholm"),
        ("Slottsgate", "0157 Oslo"),
        ("Ringvei", "0368 Oslo"),
        ("R\u{e5}dhusplads", "1550 K\u{f8}benhavn"),
        ("R\u{e5}dhuspladsen", "1550 K\u{f8}benhavn"),
        ("Universitetsplass", "0164 Oslo"),
        ("Amagertorv", "1160 K\u{f8}benhavn"),
        ("Gammeltorvet", "1457 K\u{f8}benhavn"),
        ("Skogsbakken", "0368 Oslo"),
        ("Kauppatori", "20100 Turku"),
        ("Merisatamanranta", "00150 Helsinki"),
        ("Rautatienaukio", "00100 Helsinki"),
    ] {
        check(&format!("{name} 5"), &[]);
        check(&format!("{name} 5, {code}"), &[&format!("{name} 5")]);
    }
    for text in [
        "Riksv\u{e4}gen 40",
        "L\u{e4}nsv\u{e4}gen 222",
        "Europav\u{e4}gen 6",
        "Motorv\u{e4}gen 4",
        "J\u{e4}rnv\u{e4}gen 5",
        "Huvudv\u{e4}gen 5",
        "Hovedvejen 11",
        "Jernvejen 5",
        "Fylkesveien 120",
        "Omfartsvejen 5",
        "Udvej 3",
        "Omvej 3",
        "Genvej 2",
        "Norvegen 5",
        "Brigade 5",
        "Renegade 3",
        "Regata 5",
        "Fregata 5",
        "Fragata 5",
        "Delegata 5",
        "Moottorikatu 5",
        "Rautakatu 5",
        "Maantie 40 B 2",
        "Valtatie 3 B 2",
    ] {
        check(text, &[]);
    }
}

#[test]
fn every_word_in_front_of_a_name() {
    let d = streets();
    let check = |text: &str| assert_eq!(covered(&d, text), [text]);
    for word in [
        "Norra",
        "S\u{f6}dra",
        "\u{d6}stra",
        "V\u{e4}stra",
        "Stora",
        "Lilla",
        "Gamla",
        "Nya",
        "\u{d6}vre",
        "Nedre",
        "Sankt",
        "Nordre",
        "S\u{f8}ndre",
        "\u{d8}stre",
        "Vestre",
        "\u{d8}vre",
        "Store",
        "Lille",
        "Gammel",
        "Gamle",
        "Ny",
        "It\u{e4}inen",
        "L\u{e4}ntinen",
        "Pohjoinen",
        "Etel\u{e4}inen",
        "Iso",
        "Vanha",
        "N\u{f8}rre",
        "Vester",
        "\u{d8}ster",
        "S\u{f8}nder",
        "Kongens",
        "Kungens",
        "Dronningens",
        "Sct",
        "Skt",
        "St",
        "Pieni",
        "Suuri",
        "Gl.",
        "Ndr.",
        "Sdr.",
        "St.",
        "Sct.",
        "Skt.",
        "N.",
        "S.",
        "V.",
        "\u{d8}.",
        "S:t",
    ] {
        check(&format!("{word} Strandgatan 5"));
    }
    // Titles and months in Polish names.
    for word in ["\u{15b}w", "gen", "ks", "p\u{142}k", "mjr", "kpt", "dr", "prof", "kard", "bp", "abp", "marsz"] {
        check(&format!("ul. {word}. Andersa 5"));
    }
    for month in [
        "Stycznia",
        "Lutego",
        "Marca",
        "Kwietnia",
        "Maja",
        "Czerwca",
        "Lipca",
        "Sierpnia",
        "Wrze\u{15b}nia",
        "Pa\u{17a}dziernika",
        "Listopada",
        "Grudnia",
    ] {
        check(&format!("ul. 3 {month} 5"));
    }
    // Czech names, which need the postal code, and names that are no street.
    let coded = |name: &str| covered(&d, &format!("{name} 5, 110 00 Praha 1")).concat();
    for word in ["Na", "Nad", "Pod", "U", "K", "Ke", "Za", "P\u{159}ed", "Mezi"] {
        assert_eq!(coded(&format!("{word} Vinohrady")), format!("{word} Vinohrady 5"));
    }
    assert_eq!(coded("Karlova"), "Karlova 5");
    for name in ["Genova", "Padova", "Mantova", "Moldova", "Cordova", "Casanova", "Villanova", "Kosova"] {
        assert!(coded(name).is_empty(), "{name}");
    }
}

/// The names of streets in Spanish and Italian may end like Nordic ones.
#[test]
fn a_romance_name_that_ends_like_a_northern_one_is_whole() {
    assert_addresses(&[
        "[Via Sant'Agata 5], 00184 Roma",
        "[Via Agata 5], 00184 Roma",
        "[Calle Fragata 5], 28042 Madrid",
        "[Rua Regata, 5]",
        "[Viale Genova 5], 20100 Milano",
    ]);
}

#[test]
fn an_address_and_a_phone_in_one_line() {
    let text = "Storgatan 5, 111 23 Stockholm, tel. 08-555 01 23; ul. D\u{142}uga 7 m. 4, tel. 22 555 01 23";
    let d = pack(Pack::AllStructured);
    let found: Vec<_> = kinds(&d, text).into_iter().zip(covered(&d, text)).collect();
    assert_eq!(
        found,
        [
            ("street-address", "Storgatan 5"),
            ("phone", "08-555 01 23"),
            ("street-address", "ul. D\u{142}uga 7 m. 4"),
            ("phone", "22 555 01 23"),
        ]
    );
}
