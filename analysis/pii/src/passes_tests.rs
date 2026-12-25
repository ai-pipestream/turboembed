//! The second pass takes nothing away from the first: with it on, every hit of
//! the first pass is there with its span and kind, but for a phone whose digits
//! are those of a person's number. So no digit under a hit of the first pass is
//! under none.
//!
//! The lines are made by a seeded generator from two or three numbers with
//! their labels, in the layouts of sentences, lists and tables. `Hits::default`
//! is the switch: it holds the first pass alone.
//!
//! No number belongs to a person. The numbers of persons are the public
//! examples `tests/persons.rs` lists, `490154203237518` is the example of an
//! IMEI in the standard's descriptions, `943 476 5919` the NHS's own test
//! number, `078-05-1120` the number that was printed on a specimen card,
//! `4111 1111 1111 1111` a card for tests, `GB82 WEST 1234 5698 7654 32`,
//! `732 829 320`, `73282932000074`, `529.982.247-25` and `86095742719` are
//! examples in descriptions of the IBAN, the SIREN, the SIRET, the CPF and the
//! Steuer-ID, `021000021` is a bank's published routing number, `912-70-1234`,
//! `12-3456789`, the parcel's and the passport's numbers and the phones are made
//! up.

use std::collections::BTreeMap;

use turbo_analysis::ViewId;
use turbo_analysis_layers::{Pii, PiiCandidates, PiiKind};

use crate::detector::{Pack, PiiDetector};
use crate::hits::Hits;
use crate::scan::PERSON_NUMBERS;

/// Numbers, each with the words that name it.
const NUMBERS: [(&str, &[&str]); 37] = [
    ("01 99 00 12 34", &["T\u{e9}l.", "Phone", "Tel"]),
    ("(202) 555-0143", &["Phone", "Tel.", "Call"]),
    ("+44 20 7946 0958", &["Phone", "Tel."]),
    ("9434765919", &["Mobile", "Tlf."]),
    ("22 55 01 23", &["Tlf.", "Telefon", "Nr telefonu"]),
    ("601 555 012", &["Tel.", "Telefon", "GSM"]),
    ("08-555 01 23", &["Tfn", "Telefon"]),
    ("4111 1111 1111 1111", &["card", "Card no."]),
    ("GB82 WEST 1234 5698 7654 32", &["IBAN"]),
    ("078-05-1120", &["SSN"]),
    ("12-3456789", &["EIN"]),
    ("912-70-1234", &["ITIN"]),
    ("943 476 5919", &["NHS number", "NHS no.", "NHS"]),
    ("529.982.247-25", &["CPF"]),
    ("52998224725", &["CPF"]),
    ("732 829 320", &["SIREN"]),
    ("732829320", &["SIREN"]),
    ("73282932000074", &["SIRET"]),
    ("021000021", &["routing number", "ABA routing", "routing"]),
    ("490154203237518", &["IMEI"]),
    ("123456789", &["passport", "Passport no.", "Paszport", "Passnr."]),
    // Fourteen digits that pass Luhn's check, so a card with its word only. No
    // issuer has numbers that start with 2105.
    ("2105 070761-4285", &["Kortnummer", "Betalingskort", "Numer karty"]),
    ("0 111 222 333", &["BSN", "Tel."]),
    ("86 095 742 719", &["Steuer-ID"]),
    ("86095742719", &["Steuer-ID"]),
    ("986578788855", &["tracking number", "FedEx tracking"]),
    ("44051401359", &["PESEL"]),
    ("811228-9874", &["personnummer"]),
    ("8112289874", &["personnummer"]),
    ("070761-4285", &["CPR", "CPR-nummer"]),
    ("0707614285", &["CPR"]),
    ("15044560191", &["f\u{f8}dselsnummer", "personnummer"]),
    ("111222333", &["BSN"]),
    ("736028/5163", &["rodn\u{e9} \u{10d}\u{ed}slo"]),
    ("131052-308T", &["henkil\u{f6}tunnus", "hetu"]),
    // Its first two digits could be the last pair of a phone.
    ("12 Main Street", &["address", "adres"]),
    ("10", &["Room", "ul. D\u{142}uga", "Storgatan"]),
];

/// One number with its label.
const PAIRS: [&str; 13] =
    ["L N", "L: N", "L = N", "L (N)", "L is N", "N L", "N (L)", "N, L", "N is my L", "N - L", "L\nN", "L\tN", "N\tL"];
/// Between two such pairs.
const JOINTS: [&str; 15] =
    [", ", "; ", " / ", " or ", " and ", " ", "\n", "\t", " | ", ". ", " - ", ", and ", " og ", " (", ") "];
/// Between the cells of a table's head and of the row below it.
const CELLS: [&str; 6] = ["\t", ";", ",", " | ", " / ", ", "];
/// Words and dates that stand near the numbers and name none of them.
const NEAR: [&str; 16] = [
    "CPR",
    "BSN staff",
    "PESEL",
    "personnummer",
    "Tlf.",
    "passport",
    "NHS patient",
    "Kundenummer",
    "Serial",
    "Faktura",
    "order",
    "(bought 05/12/24)",
    "05/12/24",
    "2024",
    "10-11 pm",
    "(Danish SSN)",
];

/// What long words are made of: letters that `_` or `'` joins, digits, Thai with
/// its marks, and the two characters that are marks and letters both.
const LONG: [&str; 8] = ["a_", "7'", "1a", "0707614285_", "\u{e01}\u{e31}", "\u{301}", "\u{ff9e}", "\u{ff9f}"];

/// Marsaglia's xorshift with 64 bits, from a fixed seed.
struct Dice(u64);

impl Dice {
    fn roll(&mut self, sides: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 33) as usize % sides
    }

    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.roll(of.len())]
    }

    /// A word too long to be read again for every number, often with a run of
    /// marks in it that hide the letter after them from a slice that ends there.
    fn long(&mut self) -> String {
        let mut word = self.pick(&["", "", "passport", "IMEI", "1"]).to_owned();
        word += self.pick(&["", "'", ".", "_"]);
        word += &self.pick(&LONG).repeat(20 + self.roll(60));
        word += self.pick(&["", "", " ", "\u{301}", "_", "'"]);
        word + self.pick(&["", " ", "123456789 ", "490154203237518 ", "AB1234567 "])
    }

    /// A line with two or three different numbers.
    fn line(&mut self) -> String {
        let mut left = NUMBERS.to_vec();
        let count = 2 + self.roll(2);
        let named: Vec<(&str, &str)> = (0..count)
            .map(|_| {
                let (number, labels) = left.swap_remove(self.roll(left.len()));
                (number, self.pick(labels))
            })
            .collect();
        let mut line = String::new();
        if self.roll(8) == 0 {
            line += &self.long();
        }
        if self.roll(4) == 0 {
            line += self.pick(&NEAR);
            line += self.pick(&JOINTS);
        }
        if self.roll(3) == 0 {
            // `SIREN;Phone` over `732 829 320;01 99 00 12 34`, or beside it.
            let cell = self.pick(&CELLS);
            let column = |of: fn(&(&'static str, &'static str)) -> &'static str| {
                named.iter().map(of).collect::<Vec<_>>().join(cell)
            };
            line += &column(|n| n.1);
            line += self.pick(&["\n", ": ", "\n", " "]);
            line += &column(|n| n.0);
            return line;
        }
        for (i, (number, label)) in named.iter().enumerate() {
            if i > 0 {
                line += self.pick(&JOINTS);
            }
            for part in self.pick(&PAIRS).split_inclusive(['L', 'N']) {
                let (between, last) = part.split_at(part.len() - 1);
                line += between;
                match last {
                    "N" => {
                        if self.roll(12) == 0 {
                            line += self.pick(&NEAR);
                            line.push(' ');
                        }
                        line += number;
                    }
                    "L" => line += label,
                    end => line += end,
                }
            }
        }
        line
    }
}

/// Span and kind of every mention that the passes of `hits` find in `text`.
fn found(d: &PiiDetector, text: &str, mut hits: Hits) -> Vec<(u32, u32, PiiKind)> {
    let mut out = Pii::new(ViewId::SOURCE);
    let mut candidates = PiiCandidates::new(ViewId::SOURCE);
    d.find(text, d.custom_kinds(), &mut hits);
    d.resolve(text, hits, &mut out, &mut candidates);
    out.mentions().map(|m| (m.span.start, m.span.end, m.kind)).collect()
}

const LINES: usize = 20_000;
/// Fifty times U+FF9E, which is a mark and a letter both.
macro_rules! sounds {
    () => {
        concat!(sounds!(10), sounds!(10), sounds!(10), sounds!(10), sounds!(10))
    };
    (10) => {
        "\u{ff9e}\u{ff9e}\u{ff9e}\u{ff9e}\u{ff9e}\u{ff9e}\u{ff9e}\u{ff9e}\u{ff9e}\u{ff9e}"
    };
}
/// Lines that the generator hardly ever makes: a phone with the first digits of
/// something else right after it, and a number in a long word.
const CLOSE: [&str; 5] = [
    "Tlf. 22 55 01 23 12 Main Street",
    "Tfn 08-555 01 23 12 Main Street, address",
    "Nr telefonu 601 555 012 12 Main Street",
    // One word up to the blank. The base finds the second number of the first
    // line and the first one of the second.
    concat!("passport 1'", sounds!(), "\u{301}123456789 987654321"),
    concat!("passport'", sounds!(), "\u{301}AB1234567 123456789"),
];
/// The hits of the first pass in all of them.
const FIRST: [(&str, u32); 16] = [
    ("aba-routing", 1288),
    ("br-cpf", 2561),
    ("card", 1346),
    ("de-steuer-id", 2528),
    ("fr-siren", 1637),
    ("fr-siret", 1285),
    ("iban", 1317),
    ("imei", 906),
    ("passport-number", 641),
    ("phone", 9119),
    ("street-address", 1306),
    ("tracking-number", 1302),
    ("uk-nhs", 2224),
    ("us-ein", 1300),
    ("us-itin", 1285),
    ("us-ssn", 1298),
];
/// The kinds of which the second pass adds at least 30.
const ADDED: [&str; 11] = [
    "card",
    "cz-rodne-cislo",
    "dk-cpr",
    "fi-henkilotunnus",
    "nl-bsn",
    "no-fodselsnummer",
    "passport-number",
    "phone",
    "pl-pesel",
    "se-personnummer",
    "street-address",
];

#[test]
fn the_second_pass_takes_nothing_away_from_the_first() {
    let d = PiiDetector::pack(Pack::AllStructured);
    let mut dice = Dice(0x5075);
    let (mut first, mut added) = (BTreeMap::new(), BTreeMap::new());
    let mut lost = Vec::new();
    let close = CLOSE.iter().map(|line| line.to_string());
    for text in close.chain((0..LINES).map(|_| dice.line())) {
        let one = found(&d, &text, Hits::default());
        let both = found(&d, &text, Hits::for_both_passes());
        for hit in &one {
            *first.entry(hit.2.builtin_name().unwrap()).or_insert(0) += 1;
            let digits = |h: &(u32, u32, PiiKind)| {
                let covered = (h.0..h.1).filter(|&at| text.as_bytes()[at as usize].is_ascii_digit());
                covered.collect::<Vec<_>>()
            };
            let person = |b: &(u32, u32, PiiKind)| PERSON_NUMBERS.contains(b.2) && digits(b) == digits(hit);
            let may_go = hit.2 == PiiKind::Phone && !text[hit.0 as usize..].starts_with('+');
            if !both.contains(hit) && !(may_go && both.iter().any(person)) {
                lost.push((
                    text.clone(),
                    text[hit.0 as usize..hit.1 as usize].to_owned(),
                    hit.2.builtin_name().unwrap(),
                ));
            }
        }
        for hit in both.iter().filter(|hit| !one.contains(hit)) {
            *added.entry(hit.2.builtin_name().unwrap()).or_insert(0) += 1;
            // A phone of the second pass takes only digits that no other hit has.
            let apart = |b: &(u32, u32, PiiKind)| b == hit || b.1 <= hit.0 || hit.1 <= b.0;
            assert!(hit.2 != PiiKind::Phone || both.iter().all(apart), "{text:?}: {both:?}");
        }
    }
    assert!(lost.is_empty(), "{} lost: {:#?}", lost.len(), &lost[..lost.len().min(12)]);
    // What the crate found in these lines before it had a second pass.
    assert_eq!(first.into_iter().collect::<Vec<_>>(), FIRST);
    let kinds: Vec<_> = added.into_iter().filter(|&(_, n)| n >= 30).map(|(kind, _)| kind).collect();
    assert_eq!(kinds, ADDED);
}
