//! Phones of eight and nine digits, which only a word for a phone right
//! before them tells from other numbers, and numbers of persons in the
//! layout of a phone.
//!
//! No number belongs to a person: the phones are made up. The numbers of
//! persons are the public examples `tests/persons.rs` lists, some with a
//! wrong check digit, or have a day 32 or a month 13. `601 555 014` and
//! `222555016` are phones whose last digit was changed so that they pass the
//! check of a SIREN and of a routing number.

mod support;

use support::*;
use turbo_pii::{Extractor, LabelPolicy, Pack, PiiDetector, PiiKind};

const PHONES: [&str; 82] = [
    // Poland and the Czech Republic: nine digits.
    "Tel. 22 555 01 23",
    "Telefon: 601 555 012",
    "tel. kom. 601 555 012",
    "Telefon kom\u{f3}rkowy: 601-555-012",
    "Numer telefonu: 601 555 012",
    "M\u{f3}j numer telefonu to 22 555 01 23.",
    "Zadzwo\u{144} do mnie: 601 555 012.",
    "Tel. (22) 555 01 23",
    "Tel. 12 555 01 23",
    "tel.: 22 5550123",
    "Telefon 601555012",
    "Faks 22 555 01 24",
    "Moje telefonn\u{ed} \u{10d}\u{ed}slo je 601 555 012.",
    "\u{10c}\u{ed}slo telefonu: 222 555 012",
    "Mobil: 601 555 012",
    "Volejte na \u{10d}\u{ed}slo 601 555 012.",
    "Telefon: 601 555 012 (Praha)",
    "Tel. 22 555 0123",
    "Tlf.\u{202f}22 55 01 23",
    "Telefon: 601 555 012, 777 555 013",
    // Denmark and Norway: eight.
    "Mit telefonnummer er 32 55 01 23.",
    "Telefon: 32 55 01 23",
    "Tlf. 32 55 01 23",
    "Tlf. 3255 0123",
    "Tlf. 32550123",
    "Tlf. 32-55-01-23",
    "Tlf: 22 55 01 23",
    "Mobil: 412 34 567",
    "Ring meg p\u{e5} mobil 412 34 567!",
    "Telefonnummeret mitt er 22 55 01 23.",
    "Telefon 800 12 345",
    // `20` or `19` where a date has its year, but no date.
    "Tlf. 20123456",
    "Tlf. 2012 3456",
    "Tlf. 22192035",
    // Shortened words, and `nr` after a full stop.
    "Tlf.nr. 22 55 01 23",
    "Tlf.nr.: 32 55 01 23",
    "Tel.nr. 22 555 01 23",
    "Telefonnr. 22 55 01 23",
    "Tlfnr. 22 55 01 23",
    "TELEFONNR. 22 55 01 23",
    "Mobilnr. 412 34 567",
    "Tfn 08-555 01 23",
    "Tfn: 08-12 34 56",
    "Mob.: 601 555 012",
    "mob. 412 34 567",
    "Gsm 09 555 0123",
    "GSM: 601 555 010",
    // Round numbers in pairs, and a freephone number like opening hours.
    "Tel. 20 00 24 00",
    "Tlf. 2200 2305",
    "Moja kom\u{f3}rka: 601 555 012",
    "Zadzwo\u{144} na kom\u{f3}rk\u{119} 601 555 012",
    // Finland and Sweden: a trunk zero.
    "Puh. 09 555 0123",
    "Puh. (09) 555 0123",
    "Puhelin 095550123",
    "Puhelinnumeroni on 09 555 0123.",
    "Telefon: 08-555 01 23",
    "Telefon 08-12 34 56",
    "Tel 031-12 34 56",
    // Groups of a date or of hours, with other digits.
    "Tel 05-32-2024",
    "Tel 05-13 20 24",
    "Tel 08-00 16 10",
    "Tel 08 60 16 00",
    "Tel 08-30 07 15",
    "Puh. 0800 1600",
    "Mitt telefonnummer \u{e4}r 0470-123 45.",
    // Spain, Portugal, Belgium and Germany.
    "Tel\u{e9}fono: 612 345 678",
    "Mi m\u{f3}vil es 612 34 56 78.",
    "Tel. 91 234 56 78",
    "Telefone: 21 123 45 67",
    "Telefon 030 123456",
    "Telefoon: 02 555 01 23",
    // English, for a number with groups.
    "Call me on 22 55 01 23.",
    // The word after them belongs to the amount that follows it.
    "Tlf. 22 55 01 23 kr 50",
    "Tlf. 22 55 01 23 Kr. 200 pr. time",
    "Tel. 601 555 012 EUR 50",
    "Tel. 601 555 012 SEK\u{a0}200",
    "Tel. 601 555 012 kr.50",
    "Tlf. 22 55 01 23 km 5",
    // Offsets after letters outside ASCII and a byte order mark.
    "\u{feff}\u{17b}\u{f3}\u{142}\u{107}, tel.\u{a0}22 555 01 23",
    "\u{feff}P\u{e4}iv\u{e4}\u{e4}, puh.\u{a0}09 555 0123",
    "\u{feff}Bl\u{e5}b\u{e6}r, tlf.\u{a0}22 55 01 23\u{feff}",
    "\u{feff}\u{10c}\u{ed}slo telefonu:\u{a0}601 555 012\u{201c}",
];

const NOT_PHONES: [&str; 88] = [
    // No word for a phone right before them.
    "22 555 01 23",
    "601 555 012",
    "32 55 01 23",
    "Kod 601 555 012",
    "Zam\u{f3}wienie 601 555 012",
    "601 555 012 (telefon)",
    "Kontakt 601 555 012",
    "Contact 601 555 012",
    "Telefon zosta\u{142} sprzedany za 601 555 012",
    "Telefon. Ordrenummer 22 55 01 23",
    "Telefon og 22 55 01 23",
    "Mobilisering 22 55 01 23",
    // Dates, years, opening hours and amounts.
    "Telefon 20240315",
    "Telefon 15032024",
    "Telefon 15-03-2024",
    "Telefon 2024-03-15",
    "Telefon 03152024",
    "Telefon 20192020",
    "Telefon 2019 2020",
    "Telefon 2024 0315",
    "Call me on 05-03-2024.",
    "Fax 01-02-2024",
    "Tel: 01-02-2024",
    "Tel: 09-30-1998",
    "Telefon 03 05 2024",
    "Zadzwo\u{144} 05-03-2024",
    "Puh. 09 12 2023",
    "Telefon 2019-2020",
    "Telefon 09-12 13-15",
    "Telefon 08-16 09-14",
    "Tel. 08 00 16 00",
    "Tel. 08-00 16-30",
    "Tel. 07 30 16 45",
    "Tel. 08-00-16-00",
    "Tel. 0800-1600",
    "Tel. 0930-1745",
    "Telefon 200 000 000",
    "Telefon 1 234 567",
    "Telefon 601 555 012,50",
    "Telefon 601 555.012",
    // Radio bands, and a crowd.
    "GSM 1800 1900",
    "GSM 900 1800",
    "A mob of 22 55 01 23",
    // Longer numbers, and pieces of one.
    "Tel. 0 555 01 23",
    "Telefon 22 55 01 23\t45",
    "Telefon 1234 5678 9012 3456",
    "Tel. 22 555 01 23-7",
    "Tel. A7-601-555-012",
    // Pairs with two separators.
    "Tlf. 22 55-01-23",
    // Opening hours from ten in the evening or later.
    "Tel. 2000-2400",
    "Telefon 2000 2200",
    // A tax file number in Australia, weights of paper and radio bands.
    "TFN 865414089",
    "TFN: 865 414 089",
    "Paper weights, GSM: 200 250 300",
    "80 gsm 212 245 301",
    "GSM 2100 1900",
    // Groups that belong to no phone, a time of a computer and a date.
    "Telefon 005550123",
    "Tlf. 22 55 (01) 23 45",
    "Tlf. +22 55 01 23",
    "Telefon 601555012x",
    "Tlf. 1735600000",
    "Tlf. 2024 05 12 14",
    "GSM 4155 550 123",
    "200 gsm 212 245 301",
    // Something is counted.
    "Telefon 2400 1080 Pixel",
    "Telefon 300 400 500 Euro",
    "Telefon 250 000 001 kr",
    "Tel. 601 555 012 kg",
    "Telefon 300\u{a0}400\u{a0}500\u{a0}Euro",
    "Telefon 300 400 500\u{202f}Euro",
    "Telefon 300 400 500 kr.",
    "Telefon 300 400 500 kr. pr. 5 stk",
    // Names that start with such a word cost the phone.
    "Tel. 601 555 012 MB Transport",
    // An amount.
    "Telefon 601 555 012,500",
    "Tel. 601 555 012,50",
    "Tel. 601 555 012.5",
    // Groups no plan writes.
    "Tel. 6 0 1 5 5 5 0 1",
    "Tel. 601 5550 12",
    "Tel. 6015 55012",
    "Tel. 00 555 01 23",
    "Telefon 123 456 789",
    "Telefon 12 34 56 78",
    "Tlf. 12345678",
    "Telefon 123456789",
    // Nine digits together after an English word are a mistyped number.
    "Call 202555014",
    "My number is 202555014",
    "Fax 202555014",
    "Phone 25550143",
];

/// The digits in the text, from the first to the last of the first number.
fn first_number(text: &str) -> &str {
    let start = text.find(|c: char| c.is_ascii_digit()).unwrap();
    let start = start - usize::from(text[..start].ends_with('('));
    let rest = &text[start..];
    let len = rest
        .char_indices()
        .take_while(|(_, c)| c.is_ascii_digit() || matches!(c, ' ' | '-' | '(' | ')'))
        .filter(|(_, c)| c.is_ascii_digit())
        .last()
        .unwrap()
        .0;
    &rest[..=len]
}

fn phones() -> PiiDetector {
    only(Extractor::Cursor, &[PiiKind::Phone])
}

#[test]
fn eight_and_nine_digits_right_after_a_word_for_a_phone() {
    let wrong: Vec<_> = PHONES
        .iter()
        .map(|text| (text, covered(&phones(), text)))
        .filter(|(text, found)| *found != [first_number(text)])
        .collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn eight_and_nine_digits_that_are_no_phone() {
    let wrong: Vec<_> =
        NOT_PHONES.iter().map(|text| (text, covered(&phones(), text))).filter(|(_, c)| !c.is_empty()).collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn two_phones_on_one_line() {
    for (text, want) in [
        ("Tel. 22 555 01 23 GSM 601 555 012", ["22 555 01 23", "601 555 012"]),
        ("Puh. 09 555 0123 GSM 041 234 567", ["09 555 0123", "041 234 567"]),
        ("Tlf. (22 55 01 23), mob. (412 34 567)", ["22 55 01 23", "412 34 567"]),
        ("Tlf. 22 55 01 23 05/12/24, mob. 412 34 567", ["22 55 01 23", "412 34 567"]),
        ("Tlf. 22 55 01 23 05.12.24, mob. 412 34 567", ["22 55 01 23", "412 34 567"]),
        ("Tlf. 22 55 41 23 05-12-24, mob. 412 34 567", ["22 55 41 23", "412 34 567"]),
        ("Tlf. 02079460958, tfn 020 7946 0958", ["02079460958", "020 7946 0958"]),
        // The parenthesis that no other closes is none of the number's.
        ("Tel. (22 555 01 23, mob. 412 34 567", ["22 555 01 23", "412 34 567"]),
        // Seven digits after the comma are the next cell of a table.
        ("Tel. 601 555 012,1234567, mob. 412 34 567", ["601 555 012", "412 34 567"]),
        ("Room 5 GSM 601 555 012, mob. 412 34 567", ["601 555 012", "412 34 567"]),
        ("Tfn 0701234567, tlf. 4155 550 123", ["0701234567", "4155 550 123"]),
    ] {
        assert_eq!(covered(&phones(), text), want, "{text}");
    }
    // The house number is no weight of paper.
    let d = wide();
    assert_eq!(covered(&d, "ul. D\u{142}uga 5 GSM 601 555 012"), ["ul. D\u{142}uga 5", "601 555 012"]);
    assert_eq!(covered(&d, "ul. D\u{142}uga 15 GSM 601 555 012"), ["ul. D\u{142}uga 15", "601 555 012"]);
}

#[test]
fn a_short_phone_has_an_extension_and_a_label() {
    let d = wide();
    assert_eq!(covered(&d, "Tlf. 22 55 01 23 ext. 45"), ["22 55 01 23", "45"]);
    let labelled = phones().with_label_policy(PiiKind::Phone, LabelPolicy::Required);
    assert_eq!(covered(&labelled, "Tlf. 22 55 01 23"), ["22 55 01 23"]);
    // `gsm` is no label of the kind.
    assert_eq!(covered(&phones(), "GSM: 601 555 012"), ["601 555 012"]);
    assert_none(&labelled, "GSM: 601 555 012");
}

#[test]
fn nine_digits_that_pass_a_check_keep_the_kind_of_that_check() {
    // Nine digits that pass the Luhn check of a SIREN.
    assert_eq!(kinds(&wide(), "601 555 014"), ["fr-siren"]);
    assert_eq!(kinds(&wide(), "Telefon: 601 555 014"), ["fr-siren"]);
    assert_eq!(kinds(&phones(), "Telefon: 601 555 014"), ["phone"]);
    assert_eq!(kinds(&pack(Pack::EuIdentity), "SIREN 601 555 014"), ["fr-siren"]);
    // Nine digits that pass the check of a routing number.
    assert_eq!(kinds(&pack(Pack::Payment), "222555016"), ["aba-routing"]);
    assert_eq!(kinds(&wide(), "Telefon: 222555016"), ["aba-routing"]);
    assert_eq!(kinds(&phones(), "Telefon: 222555016"), ["phone"]);
    assert_eq!(kinds(&pack(Pack::Payment), "Routing number 222555016"), ["aba-routing"]);
}

/// The number of a person is no phone, with any word before it and any words
/// between.
#[test]
fn the_number_of_a_person_is_no_phone() {
    let d = wide();
    for (text, kind) in [
        ("Mit CPR-nummer er 070761-4285.", "dk-cpr"),
        ("CPR 070761-4285", "dk-cpr"),
        ("CPR-nr. 070761 4285", "dk-cpr"),
        ("070761-4285 (CPR)", "dk-cpr"),
        ("Mitt personnummer \u{e4}r 640823-3234.", "se-personnummer"),
        ("Henkil\u{f6}tunnus (uusi) 070761-4285, CPR", "dk-cpr"),
        ("CPR (Danish SSN) 070761-4285", "dk-cpr"),
    ] {
        assert_eq!(kinds(&d, text), [kind], "{text}");
    }
    let text = "Telefon 22 55 01 23, mit CPR-nummer 070761-4285";
    assert_eq!(kinds(&d, text), ["phone", "dk-cpr"]);
    // A phone word nearer to the number, a word for a number of another
    // length, or a wrong check digit or date: a phone as without the word.
    for text in [
        "BSN 070761-4285",
        "CPR og telefon: 070761-4285",
        "Mit nummer er 070761-4285.",
        "CPR 1234, telefon 320 161 4285",
        "Personnummer: 640823-3235",
        "CPR 320161-4285",
        "Mit CPR-nummer er 320161-4285.",
    ] {
        assert_eq!(kinds(&d, text), ["phone"], "{text}");
    }
    // Other layouts stay a phone after the word.
    assert_eq!(covered(&phones(), "CPR-kontoret 08-555 010 23"), ["08-555 010 23"]);
}
