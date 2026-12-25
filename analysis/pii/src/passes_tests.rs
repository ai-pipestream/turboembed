//! The second pass takes nothing away from the first: with it on, every hit of
//! the first pass is there with its span and kind, but for a phone on whose
//! digits the number of a person stands.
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
const NUMBERS: [(&str, &[&str]); 34] = [
    ("01 99 00 12 34", &["T\u{e9}l.", "Phone", "Tel"]),
    ("(202) 555-0143", &["Phone", "Tel.", "Call"]),
    ("+44 20 7946 0958", &["Phone", "Tel."]),
    ("9434765919", &["Mobile", "Tlf."]),
    ("22 55 01 23", &["Tlf.", "Telefon"]),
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
    ("123456789", &["passport", "Passport no."]),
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
/// The hits of the first pass in them.
const FIRST: [(&str, u32); 15] = [
    ("aba-routing", 1481),
    ("br-cpf", 2737),
    ("card", 1451),
    ("de-steuer-id", 2856),
    ("fr-siren", 1688),
    ("fr-siret", 1341),
    ("iban", 1452),
    ("imei", 1005),
    ("passport-number", 1072),
    ("phone", 6894),
    ("tracking-number", 1425),
    ("uk-nhs", 2510),
    ("us-ein", 1353),
    ("us-itin", 1420),
    ("us-ssn", 1364),
];
/// The kinds of which the second pass adds at least 30.
const ADDED: [&str; 9] = [
    "cz-rodne-cislo",
    "dk-cpr",
    "fi-henkilotunnus",
    "nl-bsn",
    "no-fodselsnummer",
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
    for _ in 0..LINES {
        let text = dice.line();
        let one = found(&d, &text, Hits::default());
        let both = found(&d, &text, Hits::for_both_passes());
        for hit in &one {
            *first.entry(hit.2.builtin_name().unwrap()).or_insert(0) += 1;
            let person = |b: &&(u32, u32, PiiKind)| PERSON_NUMBERS.contains(b.2) && b.0 < hit.1 && hit.0 < b.1;
            if !both.contains(hit) && !(hit.2 == PiiKind::Phone && both.iter().any(|b| person(&b))) {
                lost.push((
                    text.clone(),
                    text[hit.0 as usize..hit.1 as usize].to_owned(),
                    hit.2.builtin_name().unwrap(),
                ));
            }
        }
        for hit in both.iter().filter(|hit| !one.contains(hit)) {
            *added.entry(hit.2.builtin_name().unwrap()).or_insert(0) += 1;
        }
    }
    assert!(lost.is_empty(), "{} lost: {:#?}", lost.len(), &lost[..lost.len().min(12)]);
    // What the crate found in these lines before it had a second pass.
    assert_eq!(first.into_iter().collect::<Vec<_>>(), FIRST);
    let kinds: Vec<_> = added.into_iter().filter(|&(_, n)| n >= 30).map(|(kind, _)| kind).collect();
    assert_eq!(kinds, ADDED);
}
