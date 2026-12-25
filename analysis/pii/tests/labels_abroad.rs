//! The words for a passport, a card, a phone and an address in Polish,
//! Swedish, Danish, Norwegian, Finnish and Czech, in the forms a sentence
//! uses, and the words that look like them and mean something else.
//!
//! No number belongs to a person: passports and phones are made up, and
//! the cards are published test numbers.

mod support;

use support::*;
use turbo_analysis::Span;
use turbo_pii::window::has_kind_label;
use turbo_pii::{Extractor, Pack, PiiDetector, PiiKind};

/// The text with its number in brackets.
fn split(source: &str) -> (String, Vec<&str>) {
    let marked = source.split('[').skip(1).map(|s| s.split(']').next().unwrap()).collect();
    (source.replace(['[', ']'], ""), marked)
}

#[track_caller]
fn assert_marked(d: &PiiDetector, sources: &[&str]) {
    let wrong: Vec<_> = sources
        .iter()
        .filter_map(|source| {
            let (text, want) = split(source);
            let found: Vec<String> = covered(d, &text).into_iter().map(str::to_owned).collect();
            (found != want).then_some((source, found))
        })
        .collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

const PASSPORTS: [&str; 38] = [
    // Polish.
    "M\u{f3}j numer paszportu to [123456789].",
    "Numer mojego paszportu to [123456789].",
    "Paszport nr [123456789]",
    "PASZPORT: [AB1234567]",
    "Nr paszportu: [AB1234567]",
    "legitymuj\u{105}cy si\u{119} paszportem nr [AB1234567]",
    "[AB1234567] (paszport)",
    // Swedish.
    "Mitt passnummer \u{e4}r [123456789].",
    "Passnumret \u{e4}r [12345678].",
    "Pass nr [AA1234567]",
    "Passnr: [12345678]",
    "Passnr: [20123456]",
    "Passnr: [22192035]",
    // Danish.
    "Mit pasnummer er [123456789].",
    "Pasnummeret er [123456789].",
    "Pas nr. [123456789]",
    "Pasnr. [123456789]",
    // Norwegian.
    "Passnummeret mitt er [123456789].",
    "Passnummer: [ABC123456]",
    "Passnummeret er [12345678].",
    // Finnish.
    "Passini numero on [123456789].",
    "Passin numero: [AB1234567]",
    "Passinumeroni on [AB1234567].",
    "Passinumero [AB1234567]",
    // Czech.
    "\u{10c}\u{ed}slo m\u{e9}ho pasu je [123456789].",
    "\u{10c}\u{ed}slo pasu: [12345678]",
    "\u{10c}\u{ed}slo cestovn\u{ed}ho pasu [12345678]",
    "\u{10c}\u{ed}slo jeho pasu [12345678]",
    "cislo pasu [12345678]",
    "Cestovn\u{ed} pas [12345678]",
    "Pas \u{10d}. [12345678]",
    "Pas \u{10d}\u{ed}slo [12345678]",
    // Letters outside ASCII and a byte order mark before the word.
    "\u{feff}\u{17b}\u{f3}\u{142}\u{107}: paszport nr [AB1234567]",
    "\u{feff}\u{c5}sa, \u{d8}rsted: pasnummer [123456789]",
    "\u{feff}P\u{e4}iv\u{e4}\u{e4}, passin numero\u{a0}[AB1234567]",
    "\u{feff}\u{158}e\u{10d}: \u{10d}\u{ed}slo pasu\u{a0}[12345678]",
    // Eight digits, as Sweden, Norway and the Czech Republic had or have.
    "passport number [12345678]",
    "Reisepassnummer [12345678]",
];

const NO_PASSPORTS: [&str; 21] = [
    // `pas` and `pass` in French, Dutch, Polish, English and German.
    "Je ne sais pas 123456789",
    "Ce n'est pas AB1234567.",
    "Hij is pas 123456789 seconden oud.",
    "Prawy pas 123456789",
    // `pasu` is a belt or a lane in Polish.
    "Szeroko\u{15b}\u{107} pasu 12345678",
    "Do pasu 123456789 przyszyto",
    "a boarding pass 123456789",
    "Der Pass 123456789",
    // `passi` is Italian for steps, so it is no label (`Passi: ...`).
    "Ho fatto 123456789 passi.",
    // Eight digits that are a date, or that come before the word.
    "Passport 20240315",
    "passport 15032024",
    "passport 03152024",
    "12345678 passport",
    "Paszport 19991231",
    // The word is part of another one, or too far away.
    "Paszportowy 123456789",
    "Kompasnummer 123456789",
    "Paszport zgubiony, prosz\u{119} dzwoni\u{107} 123456789",
    // No shape of a passport.
    "Paszport 2024",
    "Pasnummer 1234567",
    "Passin numero 1234567890",
    "\u{10d}\u{ed}slo pasu 1234-5678",
];

#[test]
fn words_for_a_passport_in_six_more_languages() {
    let d = only(Extractor::UsIdentity, &[PiiKind::UsPassport, PiiKind::PassportNumber]);
    assert_marked(&d, &PASSPORTS);
    assert_marked(&d, &NO_PASSPORTS);
    for source in PASSPORTS {
        assert_eq!(kinds(&d, &split(source).0), ["passport-number"], "{source}");
    }
}

/// Fourteen digits no network issues, so only a word for a card names them.
const CARDS: [&str; 16] = [
    "Numer mojej karty to [34343434343434].",
    "Karta kredytowa: [34343434343434]",
    "Karta p\u{142}atnicza [34343434343434]",
    "Mitt kortnummer \u{e4}r [34343434343434].",
    "Kortnumret [34343434343434]",
    "Kreditkort: [34343434343434]",
    "Betalkort [34343434343434]",
    "Kortnummeret er [34343434343434].",
    "Betalingskort [34343434343434]",
    "Luottokortti [34343434343434]",
    "Luottokortin numero [34343434343434]",
    "\u{10c}\u{ed}slo karty je [34343434343434].",
    "Kreditn\u{ed} karta [34343434343434]",
    "Platebn\u{ed} karta: [34343434343434]",
    // `kort` is short, and `karta` a map or a menu.
    "Kort sagt 34343434343434",
    "Karta 34343434343434",
];

#[test]
fn words_for_a_card_in_six_more_languages() {
    assert_marked(&pack(Pack::Payment), &CARDS);
    // A word for a card parts an American Express number from `IMEI`.
    for word in ["kreditkort", "luottokortti", "karty"] {
        let text = format!("IMEI 490154203237518, {word} 378282246310005");
        assert_eq!(kinds(&wide(), &text), ["imei", "card"], "{text}");
    }
}

/// Ten or eleven digits in groups that no plan writes, so only a word for a
/// phone names them.
const PHONES: [&str; 34] = [
    "M\u{f3}j numer telefonu to [4155 550 123].",
    "Zadzwo\u{144} do mnie: [4155 550 123]",
    "Dzwo\u{144} pod [4155 550 123].",
    "Telefon kom\u{f3}rkowy [4155 550 123]",
    "Faks: [4155 550 123]",
    "Telefonnumret \u{e4}r [4155 550 123].",
    "Mobil: [4155 550 123]",
    "Mobilnumret [4155 550 123]",
    "Mobiltelefon [4155 550 123]",
    "Tlf. [4155 550 123]",
    "Telefonnummeret mitt er [4155 550 123].",
    "Mobilnummeret er [4155 550 123].",
    "Puhelin [4155 550 123]",
    "Puh. [4155 550 123]",
    "Puhelinnumeroni on [4155 550 123].",
    "Puhelinnumero: [4155 550 123]",
    "Matkapuhelin [4155 550 123]",
    "Moje telefonn\u{ed} \u{10d}\u{ed}slo je [4155 550 123].",
    "Volejte [4155 550 123].",
    "Zavolejte mi: [4155 550 123]",
    // Right before digits with no separator.
    "Tlf. [4155550123]",
    "Puhelinnumeroni on [0405550123].",
    "Ring p\u{e5} mobil [0705550123].",
    "Mitt telefonnummer \u{e4}r [0705550123].",
    "Telefonnummeret mitt er [4155550123].",
    "M\u{f3}j numer telefonu to [4155550123].",
    "Volejte na \u{10d}\u{ed}slo [4155550123].",
    "\u{feff}\u{141}\u{f3}d\u{17a}, faks\u{a0}[4155 550 123]",
    "\u{feff}Bl\u{e5}b\u{e6}r, tlf.\u{a0}[4155 550 123]",
    "Tfn [4155 550 123]",
    "Tlf.nr. [4155550123]",
    "Telefonnr [4155550123]",
    "Mobilnr. [0705550123]",
    // Words that only look like one.
    "Mobilisering 4155 550 123, puhdas 4155 550 123",
];

#[test]
fn words_for_a_phone_in_six_more_languages() {
    assert_marked(&only(Extractor::Cursor, &[PiiKind::Phone]), &PHONES);
}

#[test]
fn words_for_an_address_in_six_more_languages() {
    let labelled = |text: &str| {
        let at = text.find("12").unwrap() as u32;
        has_kind_label(text, Span::new(at, at + 2), PiiKind::StreetAddress)
    };
    for word in [
        "Adres",
        "pod adresem",
        "Adress",
        "Adressen",
        "Adresse",
        "Osoite",
        "Osoitteeni",
        "osoitteessa",
        "Adresa",
        "na adrese",
    ] {
        assert!(labelled(&format!("{word}: 12")), "{word}");
    }
    assert!(!labelled("Adresat: 12"));
}
