//! Development examples for telling numbers of the same length apart:
//! phones from other digit groups, passports by country, and IMEIs from
//! payment cards. They were written for these rules and are not held out;
//! the held-out documents are in `external_prose.rs` and are scored there.
//!
//! No number belongs to a person. Phones are from ranges the regulators
//! keep for fiction where they publish one (`555-01xx`, Ofcom's drama
//! numbers, ACMA, ARCEP and the Bundesnetzagentur) and made up elsewhere;
//! IMEIs, cards, NHS numbers and ISBNs are published test or example
//! values.

mod support;

use support::*;
use turbo_pii::{Extractor, Pack, PiiKind};

/// Text with its gold marked in place: `[phone|202-555-0143]`.
fn marked(source: &str) -> Labelled {
    let (mut text, mut labels, mut rest) = (String::new(), Vec::new(), source);
    while let Some((plain, tail)) = rest.split_once('[') {
        let (kind, tail) = tail.split_once('|').expect("a kind");
        let (value, tail) = tail.split_once(']').expect("a closing bracket");
        text.push_str(plain);
        let start = text.len() as u32;
        text.push_str(value);
        let kind = PiiKind::parse(kind).expect("a built-in kind").builtin_name().unwrap();
        labels.push((start, text.len() as u32, kind));
        rest = tail;
    }
    text.push_str(rest);
    Labelled { text, labels }
}

/// Phones of ten or eleven digits with no phone word near them.
const PHONES: [&str; 29] = [
    "Office [phone|202-555-0143] or [phone|(202) 555-0187].",
    "Ask for Ms. Lee at [phone|1-800-555-0199] before noon.",
    "Reach the desk on [phone|1 (312) 555-0123] or [phone|312 5550123].",
    "The room number is 415 and the desk is on [phone|415 555 0123].",
    "Front desk: [phone|202-555-0123] [phone|202-555-0144]",
    "London [phone|020 7946 0958], Leeds [phone|0113 496 0123].",
    "The surgery is on [phone|01632 960001].",
    "Ask at the clinic, NHS [phone|0300 123 4567], about the letter.",
    "Paris [phone|01 99 00 12 34] or [phone|06 39 98 12 34].",
    "Berlin [phone|030 23125 123], Koeln [phone|0221-4710 123].",
    "Sydney [phone|02 5550 1234], Perth [phone|(08) 5550 1234].",
    "Amsterdam [phone|020 123 4567].",
    "Tokyo [phone|03-5550-1234], mobile line [phone|090-5550-1234].",
    "Mexico City [phone|55 5550 1234].",
    "Sao Paulo [phone|11 95550-1234], [phone|(11) 9 5555-1234] and [phone|(11) 5550-1234].",
    "Mumbai [phone|98765 43210].",
    "Beijing [phone|010 5550 1234] or [phone|138 0055 1234].",
    "Moscow [phone|495 555-01-23] or [phone|8 495 555-01-23].",
    "Istanbul [phone|0212 555 01 23].",
    "Bogota [phone|300 123 4567].",
    // Mobile prefixes that no North American area code can have.
    "Milano [phone|391 234 5678], Roma [phone|393-123-4567].",
    "Torino [phone|(392) 555 0123] or [phone|397 555 0123].",
    "Medellin [phone|311 234 5678], Cali [phone|(311) 555-0123].",
    // A phone word near the number allows other groupings.
    "Phone: [phone|4155 550 123]",
    "tel [phone|123-456-7890]",
    "Fax [phone|3012 555 012] for the form.",
    "Mobile [phone|32 0123 4567].",
    "[phone|44 555 012 34] (telephone)",
    "Phone [phone|202-555-0143], NHS [uk-nhs|943 476 5919].",
];

/// Digit groups that are no phone.
const NOT_PHONES: [&str; 27] = [
    // Identifiers a label names, mistyped or not.
    "NHS 943 476 5918 was mistyped.",
    "NHS number: 943 476 5917",
    "NHS no. 401 023 2138 has a wrong check digit.",
    "NHS number [uk-nhs|401 023 2137]",
    // Book numbers: publisher, title and one check digit.
    "ISBN 978-3-16-148410-0",
    "ISBN 978 3 16 148410 0",
    "ISBN 0-306-40615-2 and 978-0-306-40615-7",
    "The book 1-86197-876-6 is out of print.",
    // Account and parcel numbers printed in fours, with a shorter rest.
    "IBAN GB82 WEST 1234 5698 7654 33 was refused.",
    "IBAN FR76 3000 6000 0112 3456 7890 180 was refused.",
    "Parcel 9400 1000 0000 0000 0000 01 was misread.",
    "Amex 3782 822463 10006 was refused.",
    // A calendar date and a time.
    "Logged 2024-03-15 10:42 and 2024-03-15 11 as well.",
    // Hardware addresses and other joined tokens.
    "Bridge 02-11-22-33-44-55-66-77 is down.",
    "Port 5E-06-10-20-30-40-B7 is up.",
    "Part A1-202-555-0143 and part 202-555-0143-77 ship today.",
    // Single digits, as in a worked sum or a drawing.
    "The products are 2 0 6 0 1 0 14 2 and 6.",
    "Path 1 0 0 1 1 0-2 1 1 0 0 1.",
    "Scores 4 1 5 5 5 5 0 1 2 3.",
    // Area codes that no North American number can have.
    "Batch 100 200 3000 and batch 911 200 3000.",
    "Range 990 100 2000 to 899-100-2000.",
    // Other groupings with no phone word near them.
    "Order 12 345 678 901 and order 123 4567 890.",
    "Ref 1234567 890 and ref 12345 678901.",
    // Without separators ten digits were never a phone.
    "Ticket 2025550143.",
    // A phone word, but the digits are something else.
    "Phone log of 2024-03-15 10 calls.",
    "Mobile sums 1 2 3 4 5 6 7 8 9 0.",
    "Telephone order 5500 1234 5678 90.",
];

const PASSPORTS: [&str; 17] = [
    "US passport number [us-passport|538194027]",
    "U.S. passport no. [us-passport|X38194027]",
    "U.S.A. passport [us-passport|538194027]",
    "United States passport card [us-passport|C03005988]",
    "American passport: [us-passport|538194027]",
    "Passport (US): [us-passport|538194027]",
    "[us-passport|538194027] (US passport)",
    "Passport number [passport-number|538194027]",
    "passport no. [passport-number|X38194027]",
    "UK passport number [passport-number|538194027]",
    "British passport [passport-number|538194027]",
    "Chinese passport [passport-number|E38194027]",
    "[passport-number|538194027] (passport)",
    // The pronoun is no country.
    "Please send us passport number [passport-number|538194027].",
    "She told us: passport [passport-number|538194027].",
    "The booking 538194027 has no passport yet and no label.",
    "US order 538194027.",
];

const DEVICES_AND_CARDS: [&str; 17] = [
    "Serial 490154203237518 with no label.",
    "Serial 356938035643809 with no label.",
    "Serial 35-693803-564380-9 with no label.",
    "IMEI: [imei|490154203237518]",
    "IMEI code [imei|49-015420-323751-8]",
    "IMEI number: [imei|356938035643809]",
    "IMEI no [imei|35-693803-564380-9]",
    // An IMEI that starts like an American Express number.
    "IMEI [imei|378282246310005]",
    // Published card test numbers, one per network and length.
    "Card [card|378282246310005] and [card|3714 496353 98431].",
    "Card [card|4111 1111 1111 1111] and [card|4222222222222].",
    "Card [card|5555555555554444] and [card|2223003122003222].",
    "Card [card|30569309025904] and [card|38520000023237].",
    "Card [card|3530111333300000] and [card|6011111111111117].",
    "Card [card|6759649826438453] and [card|493600000000000126].",
    // Fifteen and fourteen digits that pass Luhn and that no card has.
    "Serial 555555555555557 and serial 20160305112234.",
    "Serial 411111111111116 and serial 411100000000000123.",
    "Serial 41111111111113.",
];

/// Numbers whose label is not directly in front of them.
const LABELLED_FROM_AFAR: [&str; 44] = [
    "My number is [phone|123-456-7890].",
    "Contact: [phone|123-456-7890]",
    "Contact number [phone|123-456-7890]",
    "My account number is 123-456-7890.",
    "My case number is 123-456-7890.",
    "My IMEI is [imei|490154203237518].",
    "The IMEI of the phone is [imei|490154203237518].",
    "My phone has the IMEI [imei|356938035643809].",
    "IMEI is [imei|356938035643809] and my card is [card|4111 1111 1111 1111].",
    "IMEI no. [imei|49-015420-323751-8]",
    "IMEI 1: [imei|490154203237518], IMEI 2: [imei|356938035643809]",
    "IMEI1 [imei|490154203237518]",
    "[imei|490154203237518] is the IMEI of my phone.",
    "[imei|490154203237518] (IMEI)",
    "Die IMEI meines Handys lautet [imei|490154203237518].",
    "L\u{2019}IMEI du t\u{e9}l\u{e9}phone est [imei|490154203237518].",
    "The IMEI on the SIM card tray is [imei|490154203237518].",
    // A phone with two SIM cards has two, under one label.
    "IMEI [imei|356938035643809] / [imei|490154203237518]",
    "IMEIs: [imei|356938035643809], [imei|49-015420-323751-8] and [imei|490154203237518]",
    "IMEI [imei|490154203237518], Amex [card|378282246310005]",
    "IMEI [imei|490154203237518], [card|378282246310005]",
    "IMEI [imei|490154203237518], [card|4111 1111 1111 1111]",
    "Serial 356938035643809, 490154203237518",
    // The American Express number is the card's, whatever stands near it.
    "The IMEI is [imei|490154203237518], the card is [card|378282246310005].",
    "Amex [card|378282246310005] and IMEI [imei|490154203237518].",
    "The IMEI is on file. Charge [card|378282246310005] please.",
    "[card|378282246310005] paid for IMEI [imei|490154203237518].",
    // A label far off, in another sentence or of another number.
    "The IMEI is lost. Serial 490154203237518 is not.",
    "IMEI [imei|490154203237518]. Serial 356938035643809.",
    // Phone words other than `phone`, `tel` and `fax`.
    "Call [phone|123-456-7890] today.",
    "Helpline [phone|1800 123 456], toll-free [phone|1 800 123 456]",
    "Telefon: [phone|4155 550 123]",
    "Rufnummer [phone|1512 345 678], Telefonnummer [phone|1512 345 678]",
    "T\u{e9}l\u{e9}phone : [phone|199 001 2346]",
    "Num\u{e9}ro de t\u{e9}l\u{e9}phone : [phone|612 34 56 78 90]",
    "Mi tel\u{e9}fono es [phone|993 123 4567].",
    "Mi m\u{f3}vil es [phone|998 123 4568].",
    "Il mio cellulare \u{e8} [phone|391 2345678].",
    "Telefone [phone|2134 567 890]",
    // A payment card test number of an unusual length, named as a card.
    "Card [card|34343434343434]",
    "My card number is [card|34343434343434].",
    "Carte bancaire [card|34343434343434], Kreditkarte [card|34343434343434]",
    "American Express: [card|34343434343434]",
    "Serial 34343434343434 has no label.",
];

/// Phones written one after the other, whose first digits together have
/// the length of a card and pass Luhn, and cards that look a little alike.
const PHONES_IN_A_ROW: [&str; 9] = [
    "[phone|202 555 0143] [phone|202 555 0187]",
    "[phone|202-555-0143] [phone|202-555-0187]",
    "[phone|512 555 0105] [phone|512 555 0114]",
    "[phone|1 202 555 0143] [phone|1 202 555 0187]",
    "[phone|98765 43210] [phone|98765 43210]",
    "Stra\u{df}e, caf\u{e9} \u{feff}[phone|202 555 0143] [phone|202 555 0187]",
    "[card|4111 1111 1111 1111] [card|5555 5555 5555 4444]",
    "[card|3782 822463 10005] and [card|2223 0031 2200 3222]",
    "Mir [card|2200 0000 0000 0004] or [card|2204 0000 0000 0000]",
];

/// Ten digits grouped 3-3-4 that pass the NHS check, with a word that says
/// which of the two they are.
const NHS_OR_PHONE: [&str; 20] = [
    "My NHS number is [uk-nhs|943 476 5919].",
    "The patient's NHS number, on every letter, is [uk-nhs|943-476-5919].",
    "[uk-nhs|943 476 5919] is my NHS number.",
    "[uk-nhs|943 476 5919] (NHS)",
    "Stra\u{df}e, caf\u{e9} \u{feff}NHS number is [uk-nhs|943 476 5919].",
    "Call [phone|333 123 4567].",
    "Call me on [phone|333-123-4567] tonight.",
    "Tel: [phone|943 476 5919]",
    "Il mio numero \u{e8} [phone|333 123 4567].",
    "Mi n\u{fa}mero es [phone|943 476 5919].",
    "Mobile: [phone|987 654 3210]",
    // The nearer word decides.
    "Phone [phone|202-555-0143], NHS number is [uk-nhs|943 476 5919].",
    "The NHS nurse has the phone [phone|943 476 5919].",
    "My NHS number is [uk-nhs|943 476 5919], call [phone|333 123 4567].",
    // A number that fails the check is a phone, unless NHS stands right
    // before it.
    "The NHS desk is on [phone|202 555 0143].",
    "NHS 943 476 5918 was mistyped.",
    // Other groups are no NHS number, and the word decides without
    // separators too.
    "NHS [phone|0300 123 4567]",
    "Tel [phone|9434765919]",
    "NHS [uk-nhs|9434765919]",
    "Serial [uk-nhs|9434765919]",
];

/// Ten or eleven digits the text calls an order, a booking, an invoice, a
/// ticket or a reference, and phones with such words near them.
const REFERENCES: [&str; 40] = [
    "Order 987 654 4321 shipped on 2024-01-02",
    "Order number 987 654 4321",
    "Your order number is 987-654-4321.",
    "order #987 654 4321",
    "Order no. 987 654 4321",
    "Booking number: 020 7946 0958",
    "Booking reference 987 654 4321",
    "Invoice 202-555-0143 is due.",
    "Invoice (202-555-0143)",
    "Ticket ID 987 654 4321",
    "Ref. 987 654 4321",
    "Reference: 987 654 4321",
    "Stra\u{df}e, caf\u{e9} \u{feff}Order 987 654 4321",
    "Bestellnummer 987 654 4321",
    "Rechnung Nr. 987 654 4321",
    "Num\u{e9}ro de commande : 987 654 4321",
    "La r\u{e9}f\u{e9}rence est 987 654 4321.",
    "Pedido n\u{fa}mero 987 654 4321",
    "Numero d'ordine 987 654 4321",
    // One in eleven of them passes the NHS check.
    "Order 987 654 3210 shipped.",
    // A phone word wins.
    "To book, call [phone|202-555-0143].",
    "Call about order [phone|987 654 4321].",
    "Order by phone: [phone|202-555-0143]",
    "Order [phone|202-555-0143] (phone)",
    "Reservation: 212-555-0123",
    "Reservation by phone: [phone|212-555-0123]",
    // The word belongs to something else.
    "To order [phone|1-800-555-0199]",
    "Ticket office [phone|202-555-0143]",
    "Bookings [phone|020 7946 0958]",
    "Booking [phone|020 7946 0958]",
    "We have your order. [phone|202-555-0143] is our desk.",
    "For your reference, [phone|202-555-0143] is our desk.",
    "Border [phone|202-555-0143]",
    "Order 12345, desk [phone|202-555-0143]",
    "Order [phone|+44 20 7946 0958]",
    // Only a phone is written this way.
    "Reservation [phone|(212) 555-0123]",
    "Order: [phone|1-800-555-0199]",
    "Ticket [phone|1 (312) 555-0123]",
    "Pedido [phone|(11) 5550-1234]",
    "Your order number is 987 654 4321, our number [phone|202-555-0143].",
];

fn counts(set: &[&str], kind: &str) -> (usize, usize, usize) {
    let c = measure(&set.iter().map(|s| marked(s)).collect::<Vec<_>>()).remove(kind).unwrap_or_default();
    eprintln!("{kind:<12} {:>4} {:>4} {:>4}", c.tp, c.fp, c.fn_);
    (c.tp, c.fp, c.fn_)
}

#[track_caller]
fn assert_all_right(set: &[&str], kinds: &[&str]) {
    let d = wide();
    for source in set {
        let want = marked(source);
        let found: Vec<_> = rows(&d, &want.text).into_iter().filter(|r| kinds.contains(&r.2)).collect();
        let found: Vec<_> = found.iter().map(|r| (r.0, r.1, r.2)).collect();
        let gold: Vec<_> = want.labels.into_iter().filter(|l| kinds.contains(&l.2)).collect();
        assert_eq!(found, gold, "{source}");
    }
}

#[test]
fn phones_are_laid_out_as_a_numbering_plan_writes_them() {
    eprintln!("kind         true false missed");
    counts(&[&PHONES[..], &NOT_PHONES[..]].concat(), "phone");
    assert_all_right(&PHONES, &["phone"]);
    assert_all_right(&NOT_PHONES, &["phone"]);
}

#[test]
fn a_passport_is_american_only_when_the_text_says_so() {
    counts(&PASSPORTS, "us-passport");
    counts(&PASSPORTS, "passport-number");
    assert_all_right(&PASSPORTS, &["us-passport", "passport-number"]);
}

#[test]
fn a_scanner_limited_to_one_passport_kind() {
    let us = only(Extractor::UsIdentity, &[PiiKind::UsPassport]);
    assert_none(&us, "Passport number 538194027");
    assert_eq!(kinds(&us, "US passport number 538194027"), ["us-passport"]);
    // A United States passport is a passport too.
    let any = only(Extractor::UsIdentity, &[PiiKind::PassportNumber]);
    assert_eq!(kinds(&any, "US passport number 538194027"), ["passport-number"]);
}

#[test]
fn a_device_number_is_not_a_payment_card() {
    counts(&DEVICES_AND_CARDS, "imei");
    counts(&DEVICES_AND_CARDS, "card");
    assert_all_right(&DEVICES_AND_CARDS, &["imei", "card"]);
    // The label decides even when the device kind is not asked for.
    assert_none(&pack(Pack::Payment), "IMEI 378282246310005");
}

#[test]
fn a_label_need_not_stand_right_before_its_number() {
    for kind in ["imei", "card", "phone"] {
        counts(&LABELLED_FROM_AFAR, kind);
    }
    assert_all_right(&LABELLED_FROM_AFAR, &["imei", "card", "phone"]);
    assert_none(&pack(Pack::Payment), "My IMEI is 490154203237518.");
}

#[test]
fn two_phones_in_a_row_are_no_card() {
    counts(&PHONES_IN_A_ROW, "card");
    counts(&PHONES_IN_A_ROW, "phone");
    assert_all_right(&PHONES_IN_A_ROW, &["phone", "card"]);
}

#[test]
fn a_word_near_ten_digits_says_whether_they_are_an_nhs_number_or_a_phone() {
    counts(&NHS_OR_PHONE, "uk-nhs");
    counts(&NHS_OR_PHONE, "phone");
    assert_all_right(&NHS_OR_PHONE, &["uk-nhs", "phone"]);
    // With no such word both are possible, and both are reported.
    assert_eq!(kinds(&wide(), "Patient 943 476 5919 today"), ["uk-nhs", "phone"]);
    // One scanner alone decides the same way.
    assert_none(&only(Extractor::EuIdentity, &[PiiKind::UkNhs]), "Call 333 123 4567.");
    assert_none(&only(Extractor::Cursor, &[PiiKind::Phone]), "My NHS number is 943 476 5919.");
}

#[test]
fn an_order_or_reference_number_is_no_phone() {
    counts(&REFERENCES, "phone");
    assert_all_right(&REFERENCES, &["phone", "uk-nhs"]);
}
