//! Street addresses as German, Dutch, French, Spanish, Portuguese and
//! Italian texts write them, and text that only looks like one. The
//! addresses are of public buildings, squares and stations, or made up.

mod support;

use support::*;
use turbo_pii::{Extractor, PiiDetector};

/// The text with its address in brackets.
const FOUND: [&str; 71] = [
    // German and Dutch: the name ends in the kind of street, then the number.
    "[Lindenstra\u{df}e 5], 10969 Berlin",
    "[Hauptstr. 12], 80331 M\u{fc}nchen",
    "Er wohnt in der [Lindenstra\u{df}e 5] seit 2010.",
    "In der [Hauptstrasse 7a] brannte es.",
    "[Karl-Marx-Stra\u{df}e 11-13], Hof",
    "Die [Berliner Stra\u{df}e 22] ist verkauft.",
    "[Alte Gasse 3]",
    "[Sch\u{f6}nhauser Allee 36], 10435 Berlin",
    "[Neue Str. 9], 88299 Leutkirch",
    "[Marktplatz 3], 80331 M\u{fc}nchen",
    "[Feldweg 12], 3012 Bern",
    "[Landstra\u{df}e 4], 60313 Frankfurt",
    "\u{feff}[Lindenstra\u{df}e 5]\nBerlin",
    "[Herengracht 168] te Amsterdam",
    "[Kerkstraat 5b], 1017 GA Amsterdam",
    "[Stationsplein 9], 1012 AB Amsterdam",
    "[Beethovenlaan 40]",
    // French: the number first.
    "[12 rue de la Paix], 75002 Paris",
    "Il habite au [12, rue de la Paix] \u{e0} Paris.",
    "[12 bis rue Victor Hugo]",
    "[42 boulevard Jourdan] dans le 14e",
    "[8 avenue des Champs-\u{c9}lys\u{e9}es]",
    "[5 rue d'Al\u{e9}sia] et [7 rue de l'\u{c9}glise]",
    "[3 rue de la gare], 67000 Strasbourg",
    "[25-31 rue de la Tour]",
    "[12 rue Saint Joseph]--75002 Paris",
    "[17 quai Malaquais]",
    "[2 place de la Concorde]",
    "[4 cours Mirabeau], 13100 Aix",
    "[7 Rue du Faubourg Saint-Honor\u{e9}]",
    // Spanish, Portuguese and Italian: kind, name, number.
    "[Calle Mayor 15], 28013 Madrid",
    "Vive en la [calle Mayor 15] en Madrid.",
    "[Calle de Alcal\u{e1}, 42]",
    "[C/ Mayor 15], 28013 Madrid",
    "[C/Mayor, 15]",
    "[Avenida de la Constituci\u{f3}n, 3], Sevilla",
    "[Avda. Diagonal 477], hoy y",
    "[Calle Mayor, n.\u{ba} 15]",
    "[Calle Mayor n\u{fa}mero 15]",
    "[Plaza Mayor 1], 28012 Madrid",
    "en la [Plaza Mayor 1] y la calle",
    "[Paseo del Prado, 8]",
    "[Rua Augusta, 100], Lisboa",
    "[Rua Bar\u{e3}o do Rio Branco, 28], centro",
    "[avenida Princesa Isabel, 342])",
    "[Av. Marqu\u{ea}s de S\u{e3}o Vicente, 1589].",
    "[Rua das Flores, n\u{ba} 146], no Centro",
    "[Via Roma 12], 00184 Roma",
    "Abito in [Via Garibaldi 5].",
    "[Via Garibaldi, 5]",
    "[Viale Europa 22]",
    "[Piazza del Duomo, 1] a Milano",
    "[Corso Italia, 5]",
    "[Via Quattro Novembre, 4]",
    // Two in one text, and the English ones as before.
    "[Hauptstr. 12] und [12 rue de la Paix]",
    "[7 Savile Row], London",
    "[10 Downing Street], London",
    // An English name before its number.
    "[Baker Street 221B]",
    "Sherlock Holmes, [Baker Street 221B], London",
    "He lives at [Baker Street 221B] with Watson.",
    "Visit [Baker Street 221B].",
    "Stra\u{df}e \u{feff}[Abbey Road 50], London",
    "([Upper Park Lane 12-14])",
    // A German name that starts with a preposition.
    "[Unter den Linden 77]",
    "Hotel Adlon, [Unter den Linden 77], 10117 Berlin",
    "Er wohnt [Unter den Linden 77] in Berlin.",
    "Das Haus [Unter den Linden 6a] ist alt.",
    "[An der Alster 12], 20099 Hamburg",
    "[Am Markt 3], 04109 Leipzig",
    "[Auf dem Berg 5], 50667 K\u{f6}ln",
    "[Zur Post 1], 80331 M\u{fc}nchen",
];

const NOT_FOUND: [&str; 81] = [
    // Ranks, courts and roads with a number for a name.
    "Platz 2 in England, Platz 5",
    "auf Listenplatz 3 der Partei",
    "Startplatz 2 und Arbeitsplatz 12",
    "die Bundesstra\u{df}e 176, durch die Stadt",
    "Landesstra\u{df}e 331 (K\u{f6}nigswinter)",
    "Landstra\u{df}e 460 und Staatsstra\u{df}e 2111",
    "Pr\u{e4}fekturstra\u{df}e 18 nach Takasaki",
    "Die Stra\u{df}e 96 ist gesperrt.",
    "Rijksweg 33 tegen de avond",
    "Ausweg 2",
    "Ring 56",
    // A count, a year, a time or a measure after the name.
    "In der Hauptstra\u{df}e 12 Menschen verletzt",
    "die Hauptstra\u{df}e 1990 gebaut",
    "In der Hauptstra\u{df}e 30 km/h",
    "Auf der Hauptstra\u{df}e 12.30 Uhr",
    "Auf der Hauptstra\u{df}e 12:30 Uhr",
    "Lindenstra\u{df}e, 5 Personen",
    "Ajax verslaan 2-0",
    "Plein 1940, oog in oog",
    "5e place du classement",
    "18e place de la Coupe",
    "la 3 place",
    "En 1998, rue de Rivoli",
    "En 1998 avenue Foch",
    "12 cours de Fran\u{e7}ais",
    "deux ou 3 rues de Paris",
    "12 rue",
    "une avenue de 12 m\u{e8}tres",
    "10 route vers Paris",
    "Plaza de Catalunya, 19.00.",
    "En la Plaza Mayor, 15 personas esperaban.",
    "En la Plaza Mayor 15 de mayo",
    "La calle Mayor en 2010",
    "la calle Mayor 2010",
    "Calle 13",
    "una calle con 40 casas",
    "Avenida Diagonal: 12",
    "Rua 552 e Rua 539",
    "a rua reuniu 37 mil atletas",
    "Pra\u{e7}a da Liberdade, \u{e0}s 11h.",
    "Rua Cal\u{f3}geras esquina com 26 de Agosto",
    "In Piazza Duomo, 300 persone",
    "Via Roma, 3 morti",
    "via Windows 10",
    "Via Windows 10",
    "Via Gate 12 to London",
    "Corso di laurea 2",
    "Plaza Hotel 12",
    "C 15",
    "The Plaza 12",
    "Largo 5",
    // Names in English text.
    "Bach's Avenue 5 premiere",
    "Room 5, rue the day",
    "In 12 avenue games",
    "Chapter 5 Allee",
    "Street 5",
    "Stra\u{df}e",
    "12",
    // Films, counts, years and prices after an English street.
    "A Nightmare on Elm Street 2.",
    "Elm Street 3",
    "Main Street 11 years ago",
    "Wall Street 2008",
    "Wall Street 2008.",
    "Wall Street 35%",
    "Wall Street 12.30",
    "Wall Street 24/7",
    "the street 221B",
    "The Street 22.",
    "Google Drive 12.",
    "United Way 2000",
    // Prepositions that start no street.
    "In der Formel 1 fuhr er",
    "In der Gruppe 3, am Ende",
    "Unter den Top 10",
    "Unter den Linden",
    "Unter den Linden 12 B\u{e4}ume",
    "Unter den Linden 1945",
    "Unter den Linden 2 km",
    "Am Gate 12",
    "Im Jahr 2005",
    "Auf Platz 3",
    "An der Alster 12",
];

fn streets() -> PiiDetector {
    only(Extractor::UsAddress, &[turbo_pii::PiiKind::StreetAddress])
}

#[test]
fn street_addresses_in_six_more_languages() {
    let d = streets();
    for source in FOUND {
        let text = source.replace(['[', ']'], "");
        let want: Vec<&str> = source.split('[').skip(1).map(|s| s.split(']').next().unwrap()).collect();
        assert_eq!(covered(&d, &text), want, "{source}");
    }
    let wrong: Vec<_> = NOT_FOUND.iter().map(|text| (text, covered(&d, text))).filter(|(_, c)| !c.is_empty()).collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The letter of the manual's lesson on personal data.
#[test]
fn the_letter_to_the_temple_has_six_pieces() {
    let text = "Dear Sir, my servant left his shoes at the temple on Malabar Hill in Bombay. If you find them, \
                please call +44 20 7946 0958 or write to fogg@example.com. The booking number is 4111 1111 1111 1112. \
                You can charge the postage to card 4111 1111 1111 1111, or take it from IBAN GB82 WEST 1234 5698 7654 32. \
                My passport number is 123456789. Phileas Fogg, 7 Savile Row, London";
    let d = wide();
    let found: Vec<_> = kinds(&d, text).into_iter().zip(covered(&d, text)).collect();
    assert_eq!(
        found,
        [
            ("phone", "+44 20 7946 0958"),
            ("email", "fogg@example.com"),
            ("card", "4111 1111 1111 1111"),
            ("iban", "GB82 WEST 1234 5698 7654 32"),
            ("passport-number", "123456789"),
            ("street-address", "7 Savile Row"),
        ]
    );
}
