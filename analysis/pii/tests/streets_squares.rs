//! The Polish `pl.` of a square, which Hungarian writes for `például` ("for
//! example"): `pl. Boeing 747` in a Hungarian text is no address. The house
//! numbers are made up.

mod support;

use support::*;
use turbo_pii::{Extractor, PiiKind};

/// The text with its address in brackets: a square with a word that puts
/// something or somebody there, a word for an address, a flat or a postal
/// code.
const SQUARES: [&str; 23] = [
    "Biuro jest przy [pl. Zbawiciela 1].",
    "Spotkajmy si\u{119} na [pl. Bankowym 2] o godzinie 10",
    "Tramwaj jedzie z [pl. Defilad 1] do [pl. Unii Lubelskiej 2].",
    "Na [pl. Zbawiciela 1] jest kino.",
    "Adres: [pl. Wolno\u{15b}ci 7]",
    "Adres zamieszkania: [pl. Wolno\u{15b}ci 7]",
    "Adres firmy: [pl. Bankowy 3/5], Warszawa",
    "Nasz adres to [pl. Bankowy 2].",
    "Jan Kowalski, zam. [pl. Wolno\u{15b}ci 7]",
    "Siedziba: [pl. Bankowy 2], Warszawa",
    "[pl. Zbawiciela 1 m. 5]",
    "[pl. Zbawiciela 1], 00-590 Warszawa",
    "[Pl. Bankowy 3/5], 00-950 Warszawa",
    "[pl. Bankowy 3/5] 00-950 Warszawa",
    "00-950 Warszawa, [pl. Bankowy 3/5]",
    "Urz\u{105}d Miasta, 00-950 Warszawa, [pl. Bankowy 3/5], tel. 22 443 10 00",
    "41-100 Siemianowice \u{15a}l\u{105}skie, [pl. Wolno\u{15b}ci 7]",
    "Urz\u{105}d Miasta\n[pl. Bankowy 3/5]\n00-950 Warszawa",
    "Urz\u{105}d Miasta\r\n[pl. Bankowy 3/5],\r\n00-950 Warszawa",
    // The word in full, and the other kinds, need none of them.
    "[plac Zbawiciela 1]",
    "Kino Luna, [ul. D\u{142}uga 7]",
    "Kino Luna, [al. Jerozolimskie 44]",
    "[ul. Plac Wolno\u{15b}ci 5]",
];

/// `pl.` before a name and a number in Hungarian sentences, the first three
/// from Wikipedia, and a square that nothing else in the text shows: the
/// number of a model has a slash or a hyphen as that of a house has.
const EXAMPLES: [&str; 18] = [
    "a Boeing nagy rep\u{fc}l\u{151}g\u{e9}peivel (pl. Boeing 747) szemben",
    "m\u{e1}r elterjedtek voltak (pl. IBM 1130, HP 2100 sorozat)",
    "a korai processzorok, pl. Intel 4040 / 8080 / 8085",
    "Sok rendszeren (pl. Windows 10) m\u{171}k\u{f6}dik.",
    "T\u{f6}bb program, pl. Windows 10, t\u{e1}mogatja ezt.",
    "Ilyen pl. Apollo 11.",
    "Pl. Windows 10 a leg\u{fa}jabb.",
    "pl. Office 365\nWindows 10",
    "pl. Nokia 3310\n2000-ben jelent meg",
    "(pl. Boeing 737-800)",
    // No postal code: a longer number, and one on the line before.
    "A 2020-100 sorozat, pl. Intel 4040",
    "A 100-2020 sorozat, pl. Intel 4040",
    "00-950 Warszawa\nIlyen pl. Apollo 11.",
    "pl. Zbawiciela 1",
    "Kino Luna, pl. Zbawiciela 1",
    "Warszawa, pl. Bankowy 3/5",
    "Lehet t\u{f6}bb is, pl. Windows 8/10",
    "A c\u{ed}m m\u{e1}s, pl. Windows 10.",
];

fn streets() -> turbo_pii::PiiDetector {
    only(Extractor::UsAddress, &[PiiKind::StreetAddress])
}

#[test]
fn a_square_with_a_sign_of_an_address_is_one() {
    let d = streets();
    let mut wrong = Vec::new();
    for source in SQUARES {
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
fn an_example_in_hungarian_is_no_square() {
    let d = streets();
    let wrong: Vec<_> = EXAMPLES.iter().map(|text| (text, covered(&d, text))).filter(|(_, c)| !c.is_empty()).collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}
