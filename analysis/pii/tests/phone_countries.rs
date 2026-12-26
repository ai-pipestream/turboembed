//! Phones as more than 50 countries write them at home, with no `+` and
//! no phone word near them, and digits that look like them and are none.
//!
//! No number belongs to a person. They come from the ranges the regulators
//! keep for fiction where they publish one (`555-01xx`, Ofcom's drama
//! numbers, ComReg, ACMA, ARCEP, the Bundesnetzagentur and PTS) and are made
//! up elsewhere.

mod support;

use support::*;
use turbo_pii::{Extractor, PiiDetector, PiiKind};

const LAYOUTS: [(&str, &[&str]); 53] = [
    (
        "United States",
        &["202-555-0143", "202 555 0143", "(202) 555-0143", "202 5550143", "1-800-555-0199", "1 (202) 555-0143"],
    ),
    ("Canada", &["416-555-0123", "(604) 555-0123", "1 416 555 0123"]),
    (
        "United Kingdom",
        &[
            "020 7946 0958",
            "0113 496 0123",
            "01632 960001",
            "01632 960 001",
            "07700 900123",
            "07700 900 123",
            "0808 157 0123",
            "(020) 7946 0958",
            "03069 990123",
        ],
    ),
    ("Ireland", &["020 910 1234", "020 915 5678", "(020) 910 1234"]),
    (
        "Australia",
        &[
            "(02) 5550 1234",
            "02 7010 1234",
            "0491 570 006",
            "0491 570 156",
            "1800 975 707",
            "1300 975 707",
            "1800 160 401",
            "1300 123 456",
            "1800 123 456",
            "13 00 12 34 56",
            "1300-975-707",
        ],
    ),
    ("New Zealand", &["021 555 0123", "0800 555 0123"]),
    ("France", &["01 99 00 12 34", "06 39 98 12 34", "02 61 91 12 34", "01-99-00-12-34"]),
    ("Belgium", &["0470 12 34 56", "0470 123 456"]),
    ("Netherlands", &["020 123 4567", "06 1234 5678", "06-12345678", "010-1234567"]),
    (
        "Germany",
        &[
            "030 23125 123",
            "0221 4710 123",
            "040 66969 123",
            "0171 3920012",
            "069 90009 123",
            "0171-3920012",
            "0171 392 00 12",
        ],
    ),
    ("Austria", &["0660 1234567", "0660 123 4567"]),
    ("Switzerland", &["044 555 01 23", "079 555 01 23"]),
    (
        "Italy",
        &[
            "06 5550 1234",
            "02 5550 1234",
            "391 234 5678",
            "391 2345678",
            "339 12 34 567",
            "339 1234567",
            "339 123 4567",
            "333 12 34 567",
        ],
    ),
    ("Sweden", &["08-465 004 12", "031-390 06 12", "070-174 06 12"]),
    ("Finland", &["050 555 0123", "040 123 4567"]),
    (
        "Greece",
        &[
            "210 123 4567",
            "21 0123 4567",
            "210 1234567",
            "694 123 4567",
            "6941 234567",
            "694 1234567",
            "697 1234567",
            "2310 123456",
            "2310 123 456",
            "6941 234 567",
            "211 123 4567",
            "211 1234567",
            "698 123 4567",
        ],
    ),
    ("Turkey", &["0212 555 01 23", "0532 555 01 23", "212 555 01 23", "532 555 0123"]),
    (
        "Russia",
        &[
            "495 555-01-23",
            "8 495 555-01-23",
            "495 555 0123",
            "8 (495) 555-01-23",
            "8 800 555-01-23",
            "8 900 555 0123",
            "(495) 555-01-23",
            "499 555 0123",
            "491 255 0123",
            "916 555 0123",
        ],
    ),
    ("Ukraine", &["044 555 01 23", "050 555 01 23", "050 555 0123"]),
    ("Romania", &["021 555 0123", "0721 555 012", "0721 123 456"]),
    ("Bulgaria", &["088 555 0123", "0888 123 456"]),
    ("Croatia", &["091 555 0123"]),
    ("Serbia", &["064 555 0123"]),
    ("Slovakia", &["0905 123 456"]),
    ("Poland", &[]),
    ("Israel", &["050-555-0123", "050 555 0123"]),
    ("Egypt", &["010 0555 0123", "0100 555 0123"]),
    ("South Africa", &["011 555 0123", "082 555 0123"]),
    ("Nigeria", &["0803 555 0123", "0803-555-0123"]),
    ("Kenya", &["0712 555012", "0712 555 012"]),
    ("Morocco", &["06 12 34 56 78", "0612 345678"]),
    (
        "India",
        &[
            "98765 43210",
            "9876 543 210",
            "9876 543210",
            "98765-43210",
            "987 654 3210",
            "998 123 4567",
            "798 123 4567",
            "022 5550 1234",
            "011-5550 1234",
            "98 7654 3210",
            "080 4123 4567",
        ],
    ),
    ("Pakistan", &["0300 5550123", "0300-5550123", "021 555 01234"]),
    ("Bangladesh", &["01712-345678", "01712 345678", "01712 345 678"]),
    ("Sri Lanka", &["071 555 0123", "071 555 01 23"]),
    ("China", &["138 0013 8000", "138-0055-1234", "010 5550 1234", "021 5550 1234"]),
    ("Japan", &["03-5550-1234", "090-5550-1234", "06-5550-1234", "0120-555-012", "03 5550 1234"]),
    ("South Korea", &["010-5550-1234", "02-5550-1234", "031-555-0123"]),
    ("Taiwan", &["0912 345 678", "02 5550 1234", "0912-345-678"]),
    ("Thailand", &["081 555 0123", "081-555-0123"]),
    ("Vietnam", &["0912 345 678", "091 234 5678", "024 5550 1234"]),
    ("Philippines", &["0917 555 0123", "0917-555-0123", "(02) 5550 1234"]),
    ("Malaysia", &["012-555 0123", "03-5550 1234"]),
    ("Indonesia", &["0812 555 012", "021 555 0123", "0812-555-0123"]),
    (
        "Mexico",
        &[
            "55 5550 1234",
            "222 123 4567",
            "81 5550 1234",
            "33 1234 5678",
            "998 123 4567",
            "993 123 4567",
            "(998) 123 4567",
            "664 123 4567",
            "(999) 123 4567",
        ],
    ),
    ("Brazil", &["11 95550-1234", "(11) 5550-1234", "(11) 95550-1234", "21 5550-1234", "(11) 9 5550-1234"]),
    ("Colombia", &["300 123 4567", "311 234 5678", "311 2345678", "601 555 0123", "300 1234567"]),
    ("Argentina", &["11 5550-1234", "011 5550-1234", "(011) 5550-1234", "0351 555-0123", "351 555-0123"]),
    ("Venezuela", &["0414-5550123", "0212-5550123"]),
    ("Ecuador", &["099 555 0123"]),
    ("Saudi Arabia", &["050 555 0123", "011 555 0123"]),
    ("United Arab Emirates", &["050 555 0123", "04 555 01234"]),
    ("Iran", &["0912 555 0123", "021 5550 1234"]),
];

/// Real layouts that are not found without a phone word, and why.
const MISSED: [&str; 10] = [
    // The NHS keeps 999 for test numbers in the same groups, and 990 and
    // 899 are batch and range numbers as well as area codes.
    "999 123 4567",
    "899 123 4567",
    "990 123 4567",
    // No separator.
    "9876543210",
    // Pairs and other small groups are columns of numbers more often.
    "55 55 50 12 34",
    "1300 12 34 56",
    "339 12 34 56 7",
    // Nine digits, or a slash between them.
    "22 555 01 23",
    "02-555-0123",
    "02/555 012 34",
];

/// Digits in the groups of the plans that are no phone.
const NOT_PHONES: [&str; 20] = [
    // The NHS test range.
    "999 000 0000 to 999 999 9999 are for tests.",
    "Batch 911 200 3000 and batch 990 100 2000.",
    // The tasks of a load average and the last process id.
    "load 1.30 2.21 3.05 4/6218 159054; no other clients",
    "load 1.30 2.21 3.05 10/2310 123456",
    // Columns of counts and lists of citations.
    "Rows 12 9876 543 210 7",
    "7000 8123 456 789",
    "Sources [ 13 00 14 15 16 17 26 ]",
    "id\t6941 234567\t12",
    "339 12 34 567 89",
    "13 28 21 29 18",
    "300 12 34 567",
    // A year and a rounded count.
    "In 1800 100 000 people lived there.",
    "By 1300 400 000 had left.",
    // Other first digits.
    "Lot 5746 281651 and lot 2026 123456.",
    "Lot 3889 713 853 and lot 1900 123 456.",
    "Lot 498 1234567.",
    // A longer identifier, and an order number.
    "Part A7-6941-234567 ships today.",
    "Order 9876 543210 shipped.",
    "NHS number 495 555 0123",
    // A Unix time.
    "Seen at 1698764800.",
];

/// Ten or eleven digits with no separator, which need a phone word right
/// before them.
const TOGETHER: [(&str, &[&str]); 22] = [
    ("Call 2025550143", &["2025550143"]),
    ("Please call me at 2025550143.", &["2025550143"]),
    ("Tel: 02079460958", &["02079460958"]),
    ("Tel. 02079460958", &["02079460958"]),
    ("Phone number: 12025550143", &["12025550143"]),
    ("My number is 2025550143.", &["2025550143"]),
    ("Stra\u{df}e, caf\u{e9} \u{feff}Telefon 03023125123", &["03023125123"]),
    ("T\u{e9}l\u{e9}phone : 0199001234", &["0199001234"]),
    ("Mobile 6941234567, fax 2310123456", &["6941234567", "2310123456"]),
    ("Call 1800975707", &["1800975707"]),
    // Only the first number has the word right before it.
    ("Call 2025550143 or 2025550187", &["2025550143"]),
    ("Call about order 2025550143", &[]),
    ("Contact 2025550143", &[]),
    ("Order 2025550143", &[]),
    ("2025550143 is a phone", &[]),
    ("Call 1698764800", &[]),
    ("Phone 2024031510", &[]),
    ("Phone 20240315101", &[]),
    ("Call 202555014", &[]),
    ("Call 202555014377", &[]),
    ("Call 2025550143-7", &[]),
    ("Call id 2025550143", &[]),
];

fn phones() -> PiiDetector {
    only(Extractor::Cursor, &[PiiKind::Phone])
}

/// The number in the middle of a sentence and at the start of one.
fn sentences(number: &str) -> [(String, usize); 2] {
    let front = "Reach the desk on ";
    [(format!("{front}{number} before noon."), front.len()), (format!("{number} is the office line."), 0)]
}

#[test]
fn phones_in_the_layouts_of_many_countries() {
    let d = phones();
    let mut lost = Vec::new();
    for (country, numbers) in LAYOUTS {
        for number in numbers {
            for (text, start) in sentences(number) {
                let found: Vec<_> = rows(&d, &text).iter().map(|r| (r.0 as usize, r.1 as usize)).collect();
                if found != [(start, start + number.len())] {
                    lost.push(format!("{country}: {text}"));
                }
            }
        }
    }
    assert!(lost.is_empty(), "{lost:#?}");
}

#[test]
fn layouts_that_are_not_found_without_a_phone_word() {
    for number in MISSED {
        for (text, _) in sentences(number) {
            assert_none(&phones(), &text);
        }
    }
    // The phone word brings back those with ten digits and no slash.
    for number in &MISSED[..7] {
        let text = format!("Tel: {number}");
        let want = if number.ends_with(" 7") { &number[..0] } else { number };
        assert_eq!(covered(&phones(), &text).concat(), want, "{text}");
    }
}

#[test]
fn numbers_in_the_groups_of_a_plan_that_are_no_phone() {
    let wrong: Vec<_> = NOT_PHONES.iter().map(|t| (t, covered(&phones(), t))).filter(|(_, c)| !c.is_empty()).collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn digits_with_no_separator_need_a_phone_word_right_before_them() {
    for (text, want) in TOGETHER {
        assert_eq!(covered(&phones(), text), want, "{text}");
    }
}
