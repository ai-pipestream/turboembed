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

use turbo_analysis::ViewId;
use turbo_analysis_layers::{PiiDisposition, PiiKind, RejectReason};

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
        // The first pass reads one word for a number, and `IMEI` stands before
        // the card too.
        "490154203237518 (IMEI), [card:4111 1111 1111 1111]",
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
        "Personnummer (f. 05.12.64): [se-personnummer:8112289874]",
        "Personnummer. [se-personnummer:8112289874]",
        "Personnummer, 2064-12-05: [se-personnummer:8112289874]",
        "Personnummer, 05/12/64 14 30: [se-personnummer:8112289874]",
        // A date and another number.
        "Personnummer, 05/12/64 123 45: 8112289874",
        // No date: another number, whose label the word is.
        "Personnummer, (02) 34 56: 8112289874",
        "Personnummer, 45/67/89: 8112289874",
        "Personnummer, 45\u{202f}67\u{202f}89: 8112289874",
        "Personnummer, 45\u{a0}67\u{a0}89: 8112289874",
        "Personnummer, 05/12/4511: 8112289874",
        // Another sentence.
        "Personnummer saknas\n\nNytt 8112289874",
        "Personnummer saknas; nytt 8112289874",
        "Personnummer saknas! Nytt 8112289874",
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
        "[passport-number:123456789] passport; [pl-pesel:44051401359] PESEL",
        "[passport-number:123456789] passport | [pl-pesel:44051401359] PESEL",
        "[passport-number:123456789] (passport from the Republic of Poland), [pl-pesel:44051401359] (PESEL)",
        "[passport-number:123456789] (passport from the Republic of Poland), [se-personnummer:8112289874] is my personnummer",
        "[passport-number:123456789]\tpassport\t[se-personnummer:8112289874]\tpersonnummer",
        // A word that does not close the parentheses comes after the one in front.
        "CPR [dk-cpr:0707614285] (NHS patient, ward B)",
        "personnummer;namn;[se-personnummer:8112289874]",
        // The word in the parentheses is the first number's.
        "(15044560191 phone) [br-cpf:529.982.247-25]",
        "[es-dni:12345678Z] (card), [se-personnummer:8112289874] is my personnummer",
        "[se-personnummer:8112289874] is my personnummer and passport [passport-number:123456789]",
        "[se-personnummer:8112289874] was given (see personnummer), tel. [phone:08-555 01 23]",
        // `app2you` is no number that the label could belong to.
        "app2you\tpersonnummer, [se-personnummer:8112289874] telefon",
        // In parentheses after the number, a label comes before any other.
        "BSN degree, [dk-cpr:070761-4285] (CPR)",
        "Passport given, [dk-cpr:0707614285] (CPR)",
        "PESEL [pl-pesel:44051401359] passport\n",
        // The line below is the head of the number after it.
        "[se-personnummer:811228-9874]\nTel.\n[phone:601 555 012]",
        // The label before the number is that of the one before it, but the
        // number has no other.
        "123 (personnummer), [se-personnummer:8112289874]",
        "[fi-henkilotunnus:131052-308T] (hetu) No: [dk-cpr:070761-4285] CPR",
        // Both phones are the first pass's, which reads `T\u{e9}l.` for the second.
        "[phone:01 99 00 12 34] (T\u{e9}l.), [phone:943 476 5919] (NHS number)",
        "[phone:01 99 00 12 34] is my T\u{e9}l., [phone:943 476 5919] is my NHS number",
    ]);
}

#[test]
fn a_label_that_another_one_explains() {
    assert_marked(&[
        "PESEL (Polish SSN): [pl-pesel:44051401359]",
        "PESEL (tax id): [pl-pesel:44051401359]",
        "personnummer (my new Swedish SSN): [se-personnummer:8112289874]",
        "PESEL / passport: [pl-pesel:44051401359] / [passport-number:AB1234567]",
        "PESEL | passport: [pl-pesel:44051401359]",
        "personnummer\tpassport: [se-personnummer:8112289874]",
        "PESEL and passport: [pl-pesel:44051401359] and AB1234567",
        "PESEL\tCPF\n[pl-pesel:44051401359]\t[br-cpf:529.982.247-25]",
        "personnummer (Swedish social security number): [se-personnummer:8112289874]",
        "CPR (Danish SSN) [dk-cpr:070761-4285]",
        // With a comma, or after the parentheses, the second word is the
        // number's own.
        "PESEL (new) passport: 44051401359",
        "CPR card no. 0707614285",
        "PESEL (my passport 44051401359",
        "PESEL, passport: 44051401359",
    ]);
}

#[test]
fn two_labels_and_a_word_that_joins_them() {
    let d = wide();
    for word in ["and", "och", "og", "ja", "i", "a", "und", "en", "e", "et"] {
        assert_eq!(kinds(&d, &format!("PESEL {word} passport: 44051401359")), ["pl-pesel"], "{word}");
    }
    assert_none(&d, "PESEL from passport: 44051401359");
}

/// The first number of a row belongs to the first cell of the row above.
#[test]
fn the_first_column_of_a_table() {
    assert_marked(&[
        "pesel,passport\n[pl-pesel:44051401359],AB1234567",
        "personnummer,passport\n[se-personnummer:8112289874],AA1234567",
        "\"numer PESEL pacjenta\",\"paszport\"\n\"[pl-pesel:44051401359]\",\"[passport-number:AB1234567]\"",
        "PESEL;Passport\n[pl-pesel:44051401359];[passport-number:AB1234567]",
        "PESEL | Passport\n[pl-pesel:44051401359] | [passport-number:AB1234567]",
        "personnummer | first name | last name | home town | passport\n[se-personnummer:8112289874] | Anna | Berg | Lund",
        "CPR\tTelefon\n[dk-cpr:0707614285]\t22 55 01 23",
        // The digits are no number of that kind, or no first cell.
        "PESEL,passport\n44051401358,AB1234567",
        "The personnummer of a patient is in the head of the letter, passport\n8112289874,AA1234567",
        "PESEL,name\n[se-personnummer:811228-9874],Anna",
    ]);
}

/// Labels that the words of the second pass may not take from a number.
#[test]
fn the_older_kinds_keep_their_labels() {
    assert_marked(&[
        "05/12/24 [us-ssn:078-05-1120] or Tlf. [phone:22 55 01 23]",
        "05/12/24 [aba-routing:021000021] routing, tlf. [phone:22 55 01 23]",
        "Tlf. 2024 [phone:01 99 00 12 34]",
        "Tlf. [phone:22 55 01 23] [phone:(202) 555-0143]",
        "Tlf. = [phone:22 55 01 23] [phone:(202) 555-0143]",
        "Patient had CPR, NHS number [uk-nhs:943 476 5919].",
        "Staff BSN routing number [aba-routing:021000021]",
        "CPR kit, UPS tracking [tracking-number:986578788855]",
        "PESEL e CPF [br-cpf:529.982.247-25]",
        "CPR, passport: [dk-cpr:070761-4285]",
        "[fi-henkilotunnus:131052-308T] is my hetu: [dk-cpr:070761-4285] is my CPR",
        "Cpr.nr. [dk-cpr:070761-4285], ext. [phone-extension:1234]",
        "Rodn\u{e9} \u{10d}\u{ed}slo [cz-rodne-cislo:736028/5163] [phone:01 99 00 12 34]",
        "Tlf. [phone:22 55 41 23] [fr-siren:732 829 320]",
        "Tlf. 22 [fr-siren:732 829 320]",
        "Telefon [phone:601 555 012] (Euro)",
        "Tlf. [phone:22 55 41 23] [street-address:12 Main Street]",
    ]);
}

/// A phone goes only where a person's number has all its digits. What the phone
/// covers of others stays under it.
#[test]
fn a_phone_with_more_digits_than_the_number_stays() {
    let d = wide();
    for (text, want) in [
        ("BSN 0 111 222 333", vec![("phone", "0 111 222 333")]),
        ("BSN 06 111 222 333", vec![("phone", "06 111 222 333")]),
        ("736028/5163 22 55 01 23 (Telefon)", vec![("cz-rodne-cislo", "736028/5163"), ("phone", "5163 22 55 01")]),
        (
            "Rodn\u{e9} \u{10d}\u{ed}slo 736028/5163 01 99 00 12 34 (T\u{e9}l.)",
            vec![("cz-rodne-cislo", "736028/5163"), ("phone", "5163 01 99 00")],
        ),
        ("CPR (0707614285)", vec![("dk-cpr", "0707614285")]),
        // A card or a street that a word of the second pass finds hides neither.
        ("Kortnummer, kundenr, CPR: 2105 070761-4285", vec![("card", "2105 070761-4285"), ("dk-cpr", "070761-4285")]),
        ("Kortnummer 2105 070761-4285", vec![("card", "2105 070761-4285"), ("phone", "070761-4285")]),
        (
            "CPR-070761-4285-\u{d8}stergade 12",
            vec![("street-address", "CPR-070761-4285-\u{d8}stergade 12"), ("dk-cpr", "070761-4285")],
        ),
    ] {
        let rows = rows(&d, text);
        let found = rows.iter().map(|&(start, end, kind, _)| (kind, &text[start as usize..end as usize]));
        assert_eq!(found.collect::<Vec<_>>(), want, "{text}");
    }
}

/// The phone that gives way is still a row of the candidates.
#[test]
fn a_phone_that_gives_way_keeps_its_row() {
    let (_, candidates) = wide().layer_with_candidates("CPR 070761-4285", ViewId::SOURCE);
    let phone = candidates.candidates().find(|c| c.kind == PiiKind::Phone).unwrap();
    assert_eq!(phone.disposition, PiiDisposition::RejectedByRule { reason: RejectReason::RulePrecedence });
}

/// A label counts from any distance over blanks and lines to fill in, and past
/// a long word: a token, or a sentence of Thai.
#[test]
fn a_label_far_off_over_blanks() {
    let d = wide();
    for blank in ["_", " ", "\u{3000}", "\u{a0}", "."] {
        for n in [45, 129, 400] {
            let text = format!("IMEI is {} 490154203237518", blank.repeat(n));
            assert_eq!(kinds(&d, &text), ["imei"], "{blank:?} {n}");
            let text = format!("PESEL {} 44051401359", blank.repeat(n));
            assert_eq!(kinds(&d, &text), ["pl-pesel"], "{blank:?} {n}");
        }
    }
    for word in ["a".repeat(100), "a".repeat(5000), "\u{e01}".repeat(48), "a_".repeat(400)] {
        assert_eq!(kinds(&d, &format!("IMEI {word} 490154203237518")), ["imei"]);
        assert_eq!(kinds(&d, &format!("PESEL {word} 44051401359")), ["pl-pesel"]);
        assert_eq!(kinds(&d, &format!("490154203237518 {word} IMEI")), ["imei"]);
    }
}

/// After a word for another number, digits together that only a label tells
/// from others are none of a person. Others keep their kind.
#[test]
fn the_word_for_another_number_is_nearer() {
    let d = wide();
    for word in [
        "card no.",
        "SSN",
        "ITIN",
        "EIN",
        "SIREN",
        "SIRET",
        "NIR",
        "CPF",
        "CNPJ",
        "NHS no.",
        "passport",
        "routing",
        "tracking number",
        "Steuer-ID",
    ] {
        let text = format!("CPR given, {word} 0707614285");
        assert!(!kinds(&d, &text).contains(&"dk-cpr"), "{text}");
        let text = format!("CPR given, {word} 15044560191");
        assert!(kinds(&d, &text).contains(&"no-fodselsnummer"), "{text}");
        assert_none(&d, &format!("Personnummer, the {word} 8112289874"));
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
        // Nine digits that pass the check of the first pass keep that kind.
        "[aba-routing:021000021] (routing), tel. [aba-routing:222555016]",
        "SIREN;T\u{e9}l\u{e9}phone\n[fr-siren:732 829 320];[phone:01 99 00 12 34]",
        "ABA routing;Telefon\n[aba-routing:021000021];22 55 01 23",
        "SIREN. T\u{e9}l\u{e9}phone : [fr-siren:732 829 320]",
        "SIREN, t\u{e9}l\u{e9}phone : [phone:601 555 012]",
        "My number is [phone:9434765919]",
        "T\u{e9}l. [fr-siren:732 829 320], SIREN 552 100 55",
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
    // The number has a word of its own too.
    assert_marked(&[
        "Kundenummer [dk-cpr:070761-4285] (CPR)",
        "Serial [dk-cpr:070761-4285] (CPR)",
        "CPR / kundenr.: [dk-cpr:070761-4285]",
        "Kundnummer [se-personnummer:811228-9874] (personnummer)",
        "Personnummer/kundnummer: [se-personnummer:811228-9874]",
        "Part [pl-pesel:44051401359] (PESEL)",
        "Serial (personnummer) [se-personnummer:811228-9874]",
        "Personnummer, serial 811228-9874",
    ]);
}

/// The cells of a comma file. Up to three digits after a comma are decimals.
#[test]
fn the_next_cell_ends_a_number() {
    assert_marked(&[
        "pesel,telefon\n[pl-pesel:44051401359],601555012",
        "pesel,telefon\n[pl-pesel:44051401359],601 555 012",
        "pesel,data\n[pl-pesel:44051401359],2024-12-05",
        "pesel,kwota\n[pl-pesel:44051401359],1500",
        "pesel,kod\n[pl-pesel:44051401359],00-950",
        "pesel,kwota\n44051401359,150",
        "telefon,pesel\n601555012,[pl-pesel:44051401359]",
        "nr,personnummer\n1,[se-personnummer:8112289874]",
        "[se-personnummer:811228-9874],2024-12-05",
        "2024-12-05,[se-personnummer:811228-9874]",
        "[dk-cpr:070761-4285],2100 (CPR)",
        "hetu,kunta\n[fi-henkilotunnus:131052-308T],91",
        "f\u{f8}dselsnummer,tlf\n[no-fodselsnummer:15044560191],22550123",
        "[dk-cpr:070761-4285],34 (CPR)",
        "BSN 111222333,50",
        "BSN 111222333,500",
        "BSN 1,111 222 333",
        "PESEL 44051401359,5",
        "PESEL 44051401359.5",
    ]);
}

/// The word near a number decides between two checks that it passes. These
/// digits are a Danish date and serial number, and pass the Finnish check.
#[test]
fn the_word_decides_between_two_checks() {
    let d = wide();
    // Made up: no Finnish number has a serial number of 7811 written with four
    // digits, and serial 7811 is for people born from 1900 to 1999.
    for text in ["CPR 131203-7811", "Mit CPR-nummer er 131203-7811", "131203-7811 (CPR)"] {
        assert_eq!(kinds(&d, text), ["dk-cpr"], "{text}");
    }
    assert_eq!(kinds(&d, "Hetu 131203-7811"), ["fi-henkilotunnus"]);
}
