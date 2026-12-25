//! Which number a label belongs to when a sentence has two: a date, a phone or
//! another number near an IMEI or an NHS number, labels after their numbers,
//! two labels for two numbers, and a label that another one explains.
//!
//! No number belongs to a person. The numbers of persons are the public
//! examples `tests/persons.rs` lists, `490154203237518` is the example of an
//! IMEI in the standard's descriptions, `943 476 5919` the NHS's own test
//! number, `078-05-1120` the number that was printed on a specimen card,
//! `4111 1111 1111 1111` a card for tests, `732 829 320` and `529.982.247-25`
//! are examples in descriptions of the SIREN and the CPF, `86095742719` of
//! the Steuer-ID, `021000021` is a bank's published routing number,
//! `865414089` a made-up tax file number, and the phones and the passport
//! numbers are made up.

mod support;

use support::*;

/// `[kind:text]` marks what is found; the text is the source without the
/// marks.
fn assert_marked(sources: &[&str]) {
    let d = wide();
    let mut wrong = Vec::new();
    for source in sources {
        let (mut text, mut want) = (String::new(), Vec::new());
        for part in source.split('[') {
            let Some((mark, rest)) = part.split_once(']') else {
                text += part;
                continue;
            };
            let (kind, value) = mark.split_once(':').unwrap();
            want.push((text.len() as u32, (text.len() + value.len()) as u32, kind));
            text += value;
            text += rest;
        }
        let rows = rows(&d, &text);
        let found: Vec<_> = rows.iter().map(|(start, end, kind, _)| (*start, *end, *kind)).collect();
        if found != want {
            wrong.push((source, found));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_date_or_hours_near_an_imei_or_an_nhs_number() {
    assert_marked(&[
        "IMEI for [phone:01 99 00 12 34]: [imei:490154203237518]",
        "[imei:490154203237518] / 12 34 56 / IMEI",
        "NHS number, ward 12 34 56: [uk-nhs:943 476 5919]",
        "IMEI (bought 05/12/24): [imei:490154203237518]",
        "My IMEI, bought 05/12/24, is [imei:490154203237518]",
        "[imei:490154203237518] is my IMEI since 05-12-24",
        "The IMEI, noted 10-11 pm, is [imei:490154203237518]",
        "[imei:490154203237518] IMEI, tel [phone:01 99 00 12 34]",
        "[imei:490154203237518] (IMEI), [card:4111 1111 1111 1111]",
        "NHS number (dob 05/12/64): [uk-nhs:943 476 5919]",
        "[uk-nhs:943 476 5919] is my NHS number, born 05/12/64",
        "[uk-nhs:943 476 5919] is my NHS number, SSN [us-ssn:078-05-1120]",
    ]);
}

#[test]
fn a_date_or_hours_near_the_number_of_a_person() {
    assert_marked(&[
        "PESEL (ur. 05.12.64): [pl-pesel:44051401359]",
        "Personnummer, 31/12/64: [se-personnummer:8112289874]",
        "Personnummer, 05/12/64: [se-personnummer:8112289874]",
        "Personnummer, 1964-12-05: [se-personnummer:8112289874]",
        "Personnummer, 12-31-1964: [se-personnummer:8112289874]",
        "Personnummer, 10-11 pm: [se-personnummer:8112289874]",
        // No date: another number, whose label the word is.
        "Personnummer, 45/67/89: 8112289874",
        "Personnummer, 45\u{202f}67\u{202f}89: 8112289874",
        "8112289874, 412 34 567 personnummer",
    ]);
}

#[test]
fn labels_after_their_numbers() {
    assert_marked(&[
        // Eight words back and four words on.
        "Personnummer f\u{f6}r den nya kunden fr\u{e5}n f\u{f6}rra veckan: [se-personnummer:8112289874]",
        "[se-personnummer:8112289874] is your new personnummer",
        "8112289874 is your very new personnummer",
        "[passport-number:123456789] (passport), [pl-pesel:44051401359] (PESEL)",
        "[card:4111 1111 1111 1111] (card), [nl-bsn:111222333] (BSN)",
        "[card:4111 1111 1111 1111]\tcard\n[nl-bsn:111222333]\tBSN\n[pl-pesel:44051401359]\tPESEL",
        "[br-cpf:529.982.247-25] is my CPF, [pl-pesel:44051401359] is my PESEL",
        "[br-cpf:529.982.247-25] is my CPF. [pl-pesel:44051401359] is my PESEL",
        "[br-cpf:529.982.247-25] CPF - [pl-pesel:44051401359] PESEL",
        "[br-cpf:529.982.247-25] CPF / [dk-cpr:0707614285] CPR",
        // In parentheses after the number, a label comes before any other.
        "BSN degree, [dk-cpr:070761-4285] (CPR)",
        "PESEL [pl-pesel:44051401359] passport\n",
        // The line below is the head of the number after it.
        "[se-personnummer:811228-9874]\nTel.\n[phone:601 555 012]",
        // The label before the number is that of the one before it, but the
        // number has no other.
        "123 (personnummer), [se-personnummer:8112289874]",
        "[fi-henkilotunnus:131052-308T] (hetu) No: [dk-cpr:070761-4285] CPR",
        // Ten digits are a phone or an NHS number.
        "[phone:01 99 00 12 34] (T\u{e9}l.), [uk-nhs:943 476 5919] (NHS number)",
        "[phone:01 99 00 12 34] is my T\u{e9}l., [uk-nhs:943 476 5919] is my NHS number",
    ]);
}

#[test]
fn a_label_that_another_one_explains() {
    assert_marked(&[
        "PESEL (Polish SSN): [pl-pesel:44051401359]",
        "PESEL (tax id): [pl-pesel:44051401359]",
        "PESEL / passport: [pl-pesel:44051401359] / [passport-number:AB1234567]",
        "PESEL and passport: [pl-pesel:44051401359] and AB1234567",
        "PESEL\tCPF\n[pl-pesel:44051401359]\t[br-cpf:529.982.247-25]",
        "personnummer (Swedish social security number): [se-personnummer:8112289874]",
        "CPR (Danish SSN) [dk-cpr:070761-4285]",
        // With a comma, or after the parentheses, the second word is the
        // number's own.
        "PESEL (new) passport: 44051401359",
        "PESEL (my passport 44051401359",
        "PESEL, passport: 44051401359",
    ]);
}

/// After a word for another number, digits together that only a label tells
/// from others are none of a person. Others keep their kind.
#[test]
fn the_word_for_another_number_is_nearer() {
    let d = wide();
    for word in ["card no.", "SSN", "ITIN", "EIN", "SIREN", "SIRET", "NIR", "CPF", "CNPJ", "NHS no.", "passport"] {
        let text = format!("CPR given, {word} 0707614285");
        assert!(!kinds(&d, &text).contains(&"dk-cpr"), "{text}");
        let text = format!("CPR given, {word} 15044560191");
        assert!(kinds(&d, &text).contains(&"no-fodselsnummer"), "{text}");
        // A foreigner's number needs its own word.
        let text = format!("CPR given, {word} 402115/5160");
        assert!(!kinds(&d, &text).contains(&"cz-rodne-cislo"), "{text}");
    }
    assert_marked(&["F\u{f8}dselsnummer [de-steuer-id:86095742719]"]);
}

#[test]
fn a_company_or_bank_number_next_to_a_phone() {
    assert_marked(&[
        "[phone:01 99 00 12 34]\tT\u{e9}l.\n[fr-siren:732 829 320]\tSIREN",
        "Tel.\n[aba-routing:021000021] is the routing number",
        "[phone:01 99 00 12 34] t\u{e9}l.\n[aba-routing:021000021] is my routing number, PESEL [pl-pesel:44051401359]",
        "SIREN, t\u{e9}l\u{e9}phone : [fr-siren:732 829 320], [phone:01 99 00 12 34]",
        "[aba-routing:021000021] (routing), tel. [phone:222555016]",
        "SIREN, t\u{e9}l\u{e9}phone : [phone:601 555 012]",
        "My number is [phone:9434765919]",
        // The label is that of the next number, or the digits fail its check.
        "T\u{e9}l. [phone:732 829 320], SIREN 552 100 55",
        "Routing dept, tel. [phone:601 555 012]",
    ]);
}

/// Phone words of languages without NHS numbers do not turn one into a phone.
#[test]
fn a_northern_phone_word_leaves_an_nhs_number() {
    let d = wide();
    for text in ["NHS and Tlf.: 9434765919 and 22 55 01 23", "NHS\tTlf.\n943 476 5919\t22 55 01 23"] {
        assert!(kinds(&d, text).contains(&"uk-nhs"), "{text}");
    }
}

/// Words for the number of a thing keep digits from being a person's, and a
/// phone or a tax number after them is found as before.
#[test]
fn numbers_of_things() {
    let d = wide();
    for word in [
        "Serial",
        "Serial number",
        "Part no.",
        "Batch",
        "Lot",
        "SKU",
        "ISBN",
        "Token",
        "Version",
        "Build",
        "Model",
        "Serienummer",
        "Serienr.",
        "Artikelnummer",
        "Artikelnr",
        "Varenummer",
        "Varenr.",
        "Kundnummer",
        "Kundnr",
        "Kundenummer",
        "Kundenr.",
        "Fakturanr",
        "Ordernr",
        "Ordrenr.",
        "Versjon",
        "Asiakasnumero",
        "Tilausnumero",
        "Laskunumero",
    ] {
        for number in ["811228-9874", "15044560191", "736028/5163"] {
            assert_none(&d, &format!("{word} {number}"));
        }
        assert_eq!(kinds(&d, &format!("{word} 070761-4285")), ["phone"], "{word}");
        // From `tests/data/person-checks.tsv`, never given to a person.
        assert_eq!(kinds(&d, &format!("{word} 070942-55605")), ["phone"], "{word}");
        assert_eq!(kinds(&d, &format!("{word} 529.982.247-25")), ["br-cpf"], "{word}");
    }
    assert_marked(&["Personnummer, serial 811228-9874", "Serial (personnummer) [se-personnummer:811228-9874]"]);
}
