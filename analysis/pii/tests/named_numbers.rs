//! What a sentence calls a number: words for a person's number (`CPR`,
//! `BSN`, `PESEL`) next to a number of another kind, and a phone right after
//! a person's number.
//!
//! No number belongs to a person. The numbers of persons are the public
//! examples `tests/persons.rs` lists, `943 476 5919` is the NHS's own test
//! number, `529.982.247-25` and `86095742719` are examples in descriptions
//! of the CPF and the Steuer-ID, `021000021` is a bank's published routing
//! number, `601 555 014` is a made-up phone whose last digit was changed so
//! that it passes the check of a SIREN, and the other phones and the parcel
//! number are made up.

mod support;

use support::*;

/// The kind and the text of each mention, with every rule on.
fn found(text: &str) -> Vec<(String, &str)> {
    let rows = rows(&wide(), text).into_iter();
    rows.map(|(start, end, kind, _)| (kind.to_owned(), &text[start as usize..end as usize])).collect()
}

fn assert_each(cases: &[(&str, &[(&str, &str)])]) {
    let wrong: Vec<_> = cases
        .iter()
        .map(|&(text, want)| (text, found(text), want))
        .filter(|(_, got, want)| !got.iter().map(|(k, t)| (k.as_str(), *t)).eq(want.iter().copied()))
        .collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn the_nearest_word_says_what_a_number_is() {
    assert_each(&[
        ("Patient had CPR, NHS number 943 476 5919.", &[("uk-nhs", "943 476 5919")]),
        ("Paramedics gave CPR. NHS number: 943 476 5919", &[("uk-nhs", "943 476 5919")]),
        ("Jane Doe, RN, BSN, NHS no 943 476 5919", &[("uk-nhs", "943 476 5919")]),
        ("Staff BSN routing number 021000021", &[("aba-routing", "021000021")]),
        ("CPR kit, UPS tracking 986578788855", &[("tracking-number", "986578788855")]),
        ("BSN und Steuer-ID 86095742719", &[("de-steuer-id", "86095742719")]),
        ("PESEL e CPF 529.982.247-25", &[("br-cpf", "529.982.247-25")]),
        ("CPR and SIREN 601 555 014", &[("fr-siren", "601 555 014")]),
        // The word for a person's number is the nearest.
        ("NHS and CPR 070761-4285", &[("dk-cpr", "070761-4285")]),
        ("Tracking and BSN 111222333", &[("nl-bsn", "111222333")]),
        // A label after the number counts where none is before it.
        ("943 476 5919 (NHS number), CPR given", &[("uk-nhs", "943 476 5919")]),
    ]);
}

/// The word is the only one near, but the digits have another length or no
/// birth date.
#[test]
fn digits_that_cannot_be_the_named_number_keep_their_kind() {
    assert_each(&[
        ("Patient had CPR 943 476 5919", &[("uk-nhs", "943 476 5919"), ("phone", "943 476 5919")]),
        ("Vol\u{e1}m z rodn\u{e9}ho m\u{11b}sta, routing 021000021", &[("aba-routing", "021000021")]),
        ("Vol\u{e1}m z rodn\u{e9}ho m\u{11b}sta 021000021", &[("aba-routing", "021000021")]),
        ("BSN staff 021000021", &[("aba-routing", "021000021")]),
        ("Rodn\u{e9} \u{10d}\u{ed}slo 021000021", &[("aba-routing", "021000021")]),
        ("CPR kit 986578788855", &[("tracking-number", "986578788855")]),
        ("PESEL 86095742719", &[("de-steuer-id", "86095742719")]),
        ("CPR training 212555-0143", &[("phone", "212555-0143")]),
    ]);
}

/// A word for an order or an invoice in the northern languages, Polish and
/// Czech keeps digits from being the number of a person, and takes no phone
/// away.
#[test]
fn numbers_of_orders_and_invoices() {
    let d = wide();
    assert_eq!(kinds(&d, "Kod 811228-9874"), ["se-personnummer"]);
    for word in [
        "Faktura",
        "Numer faktury",
        "Fakturanummer",
        "Zam\u{f3}wienie",
        "Ordernummer",
        "Ordre",
        "Ordrenummer",
        "Objedn\u{e1}vka",
    ] {
        assert_none(&d, &format!("{word} 811228-9874"));
        assert_eq!(kinds(&d, &format!("{word} 812 555 0142")), ["phone"], "{word}");
    }
}

/// The digits have the length and the date of the number that one word names,
/// and the check of the one that the other names. An NHS number is found as if
/// there were no word for a person's number, and the nearest word says whether
/// the digits are a person's number too.
#[test]
fn the_nearest_word_decides_where_both_fit() {
    let d = wide();
    let found = |before: &str, kind: &str| {
        let texts = (0..20_000).step_by(7).map(|n| format!("{before} 07076{n:05}"));
        texts.filter(|text| kinds(&d, text).contains(&kind)).count()
    };
    let labelled = found("NHS no", "uk-nhs");
    assert!(labelled > 100, "{labelled}");
    assert_eq!(found("CPR given, NHS no", "uk-nhs"), labelled);
    assert_eq!(found("NHS patient, CPR", "uk-nhs"), labelled);
    assert_eq!(found("CPR given, NHS no", "dk-cpr"), 0);
    assert!(found("NHS patient, CPR", "dk-cpr") > 1000);
}

#[test]
fn a_phone_after_the_number_of_a_person() {
    assert_each(&[
        (
            "Anna Svensson 811228-9874, tel 070-123 45 67",
            &[("se-personnummer", "811228-9874"), ("phone", "070-123 45 67")],
        ),
        (
            "Anna Svensson 811228-9874\ntel 070-123 45 67",
            &[("se-personnummer", "811228-9874"), ("phone", "070-123 45 67")],
        ),
        (
            "Anna Svensson 811228-9874 (tel 070-123 45 67)",
            &[("se-personnummer", "811228-9874"), ("phone", "070-123 45 67")],
        ),
        ("Pacient 736028/5163, tel. 601 555 012", &[("cz-rodne-cislo", "736028/5163"), ("phone", "601 555 012")]),
        ("Pasient 15044560191, tlf. 22 55 01 23", &[("no-fodselsnummer", "15044560191"), ("phone", "22 55 01 23")]),
        // The label in parentheses is that of the number before it.
        ("44051401359 (PESEL), tel. 601 555 012", &[("pl-pesel", "44051401359"), ("phone", "601 555 012")]),
        ("44051401359, PESEL, tel. 22 555 01 23", &[("pl-pesel", "44051401359"), ("phone", "22 555 01 23")]),
        ("44051401359 (PESEL) 4411 5512", &[("pl-pesel", "44051401359")]),
        ("8112289874 (personnummer) 4411 5512", &[("se-personnummer", "8112289874")]),
        (
            "8112289874, personnummer, tel. 22 555 01 23",
            &[("se-personnummer", "8112289874"), ("phone", "22 555 01 23")],
        ),
        // The word is that of the phone before the person's number.
        (
            "Tel 070-123 45 67, Anna Svensson 811228-9874",
            &[("phone", "070-123 45 67"), ("se-personnummer", "811228-9874")],
        ),
        ("Contact: Anna Svensson 811228-9874", &[("se-personnummer", "811228-9874")]),
        // The phone word is that of the digits themselves.
        ("811228-9874 (telefon)", &[("phone", "811228-9874")]),
    ]);
}

/// Another number may follow after a space.
#[test]
fn a_number_right_after_the_number_of_a_person() {
    assert_each(&[
        ("CPR 070761-4285 2100 K\u{f8}benhavn", &[("dk-cpr", "070761-4285")]),
        ("811228-9874 811228-9874", &[("se-personnummer", "811228-9874"), ("se-personnummer", "811228-9874")]),
        ("Personnummer 811228-9874 08-555 01 23", &[("se-personnummer", "811228-9874")]),
        // Groups of a longer number.
        ("BSN 111 222 333 444", &[]),
        ("Personnummer 811228 9874 12", &[]),
    ]);
}

/// A label, a value and its kind: numbers and addresses that need no word of
/// the languages added last.
const OTHERS: [(&str, &str, &str); 27] = [
    ("NHS number", "943 476 5919", "uk-nhs"),
    ("routing number", "021000021", "aba-routing"),
    ("UPS tracking", "986578788855", "tracking-number"),
    ("CPF", "529.982.247-25", "br-cpf"),
    ("Steuer-ID", "86095742719", "de-steuer-id"),
    ("SIREN", "601 555 014", "fr-siren"),
    ("IBAN", "DE89 3704 0044 0532 0130 00", "iban"),
    ("card", "4111 1111 1111 1111", "card"),
    ("SSN", "078-05-1120", "us-ssn"),
    ("Passport number", "123456789", "passport-number"),
    ("Phone", "(212) 555-0123", "phone"),
    ("Tel", "020 7946 0958", "phone"),
    ("Phone", "+45 32 55 01 23", "phone"),
    ("Address", "12 Main Street", "street-address"),
    ("Visit", "Baker Street 221B", "street-address"),
    ("Adresse", "Hauptstra\u{df}e 5", "street-address"),
    ("Adresse", "Unter den Linden 77", "street-address"),
    ("Adres", "Prinsengracht 263", "street-address"),
    ("adresse", "12 rue de la Paix", "street-address"),
    ("Direcci\u{f3}n", "Calle Mayor 5", "street-address"),
    // Names that end like a northern or a Czech one.
    ("Direcci\u{f3}n", "Calle Fragata 5", "street-address"),
    ("Morada", "Rua Fragata, 100", "street-address"),
    ("Morada", "Travessa Nova 5", "street-address"),
    ("Adre\u{e7}a", "Carrer Agata 5", "street-address"),
    ("Indirizzo", "Viale Genova 5", "street-address"),
    ("Indirizzo", "Vicolo Villanova 3", "street-address"),
    ("Indirizzo", "Viale Sant'Agata 5", "street-address"),
];

/// Sentences around them that hold the new words and numbers. `{L}` is the
/// label and `{V}` the value.
const AROUND: [&str; 26] = [
    "{L}: {V}",
    "Patient had CPR, {L} {V}.",
    "Paramedics gave CPR. {L}: {V}",
    "Jane Doe, RN, BSN, {L} {V}",
    "Staff BSN {L} {V}",
    "PESEL e {L} {V}",
    "Vol\u{e1}m z rodn\u{e9}ho m\u{11b}sta, {L} {V}",
    "Samordningsnummer och {L} {V}",
    "Tel. 22 555 01 23, {L} {V}",
    "Tfn 08-555 01 23, {L} {V}",
    "Mob. 601 555 012. {L}: {V}",
    "{L} {V}, tlf. 22 55 01 23",
    "{L} {V} (CPR-nummer 070761-4285)",
    "Personnummer 811228-9874 och {L} {V}",
    "Rodn\u{e9} \u{10d}\u{ed}slo 736028/5163, {L} {V}",
    "{L} {V}, BSN 111222333",
    "Henkil\u{f6}tunnus 131052-308T, {L} {V}",
    "Codice fiscale RSSMRA85T10A562S, {L} {V}",
    "Passnummer 12345678, {L} {V}",
    "\u{10c}\u{ed}slo pasu 12345678, {L} {V}",
    "Zam\u{f3}wienie nr 4411, {L} {V}",
    "Ordrenummer 12, {L} {V}",
    "Adres: ul. D\u{142}uga 7, {L} {V}",
    "Birger Jarlsgatan 5, {L} {V}",
    "Na P\u{159}\u{ed}kop\u{11b} 12, 110 00 Praha 1, {L} {V}",
    "{L} {V}, Stortorget 7, 111 29 Stockholm",
];

#[test]
fn other_numbers_and_addresses_next_to_the_new_words() {
    let d = wide();
    let mut lost = Vec::new();
    for around in AROUND {
        for (label, value, kind) in OTHERS {
            let text = around.replace("{L}", label).replace("{V}", value);
            let from = text.find(value).unwrap() as u32;
            let want = (from, from + value.len() as u32, kind);
            if !rows(&d, &text).iter().any(|(start, end, kind, _)| (*start, *end, *kind) == want) {
                lost.push((kind, text));
            }
        }
    }
    assert!(lost.is_empty(), "{lost:#?}");
}
