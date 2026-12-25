//! What a sentence calls a number: words for a person's number (`CPR`,
//! `BSN`, `PESEL`) next to a number of another kind, and a phone right after
//! a person's number.
//!
//! No number belongs to a person. The numbers of persons are the public
//! examples `tests/persons.rs` lists, `943 476 5919` is the NHS's own test
//! number, `529.982.247-25` and `86095742719` are examples in descriptions
//! of the CPF and the Steuer-ID, `021000021` is a bank's published routing
//! number, and the phones and the parcel number are made up.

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
        ("CPR kit 986578788855", &[("tracking-number", "986578788855")]),
        ("PESEL 86095742719", &[("de-steuer-id", "86095742719")]),
        ("CPR training 212555-0143", &[("phone", "212555-0143")]),
        ("CPR card no. 1001234567", &[]),
    ]);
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
