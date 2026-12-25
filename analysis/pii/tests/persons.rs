//! Numbers a register gives a person: PESEL, personnummer, CPR,
//! fødselsnummer, henkilötunnus, BSN, codice fiscale and rodné číslo.
//!
//! No number here is that of a person. `44051401359`, `811228-9874`,
//! `640823-3234`, `070761-4285`, `131052-308T`, `111222333`,
//! `RSSMRA85T10A562S` (the specimen name Mario Rossi) and `736028/5163` are
//! the examples that public descriptions of the schemes print. The others
//! are made up: a changed digit, a date no calendar has, a Finnish serial
//! number from 900, which is given out for a stay in hospital only,
//! `15044560191` and `55044560185`, whose year and serial number Norway never
//! gives out together (500 to 899 are for births before 1900 and after 1999),
//! a birth in 1901 (`010101/999`, `010361+9870`), which no living person
//! has, one from 2040 on (`402115/5160`), or `ABCDEF16D44C000C`, where `ABC` has
//! its vowel in front, as no surname's three letters do.

mod support;

use support::*;
use turbo_pii::checksum::persons as check;
use turbo_pii::{Extractor, LabelPolicy, Pack, PiiConfidence, PiiDetector, PiiKind};

const KINDS: [PiiKind; 8] = [
    PiiKind::PlPesel,
    PiiKind::SePersonnummer,
    PiiKind::DkCpr,
    PiiKind::NoFodselsnummer,
    PiiKind::FiHenkilotunnus,
    PiiKind::NlBsn,
    PiiKind::ItCodiceFiscale,
    PiiKind::CzRodneCislo,
];

fn persons() -> PiiDetector {
    only(Extractor::EuIdentity, &KINDS)
}

/// The kind, the text covered and the normalized form of each mention.
fn found(d: &PiiDetector, text: &str) -> Vec<(String, String, String)> {
    rows(d, text)
        .into_iter()
        .map(|(start, end, kind, value)| (kind.to_owned(), text[start as usize..end as usize].to_owned(), value))
        .collect()
}

#[test]
fn every_kind_in_a_sentence_of_its_language() {
    for (text, kind, covered, value) in [
        ("M\u{f3}j PESEL to 44051401359.", "pl-pesel", "44051401359", "44051401359"),
        ("PESEL (numer ewidencyjny): 44051401359", "pl-pesel", "44051401359", "44051401359"),
        ("Pasient 15044560191, Oslo", "no-fodselsnummer", "15044560191", "15044560191"),
        ("Mitt personnummer \u{e4}r 811228-9874.", "se-personnummer", "811228-9874", "8112289874"),
        ("Personnummer: 19811228-9874", "se-personnummer", "19811228-9874", "8112289874"),
        ("Personnummer 198112289874", "se-personnummer", "198112289874", "8112289874"),
        ("Personnummer 8112289874", "se-personnummer", "8112289874", "8112289874"),
        ("Personnummer 811228 9874", "se-personnummer", "811228 9874", "8112289874"),
        ("PERSONNUMMER 640823-3234", "se-personnummer", "640823-3234", "6408233234"),
        ("Kund 811228-9874, Storgatan 5", "se-personnummer", "811228-9874", "8112289874"),
        ("Kund 811228+9874", "se-personnummer", "811228+9874", "811228+9874"),
        ("Mit CPR-nummer er 070761-4285.", "dk-cpr", "070761-4285", "0707614285"),
        ("CPR: 0707614285", "dk-cpr", "0707614285", "0707614285"),
        ("CPR-nr. 070761 4285", "dk-cpr", "070761 4285", "0707614285"),
        ("Cpr.nr. 070761-4285", "dk-cpr", "070761-4285", "0707614285"),
        ("Personnr 070761-4285", "dk-cpr", "070761-4285", "0707614285"),
        ("Personnr. 811228-9874", "se-personnummer", "811228-9874", "8112289874"),
        ("Hans personnummer er 070761-4285", "dk-cpr", "070761-4285", "0707614285"),
        ("F\u{f8}dselsnummeret mitt er 15044560191.", "no-fodselsnummer", "15044560191", "15044560191"),
        ("F\u{d8}DSELSNUMMER: 150445 60191", "no-fodselsnummer", "150445 60191", "15044560191"),
        ("Pasient 150445 60191, Oslo", "no-fodselsnummer", "150445 60191", "15044560191"),
        ("Henkil\u{f6}tunnukseni on 131052-308T.", "fi-henkilotunnus", "131052-308T", "131052-308T"),
        ("HENKIL\u{d6}TUNNUS 131052-308T", "fi-henkilotunnus", "131052-308T", "131052-308T"),
        ("Asiakas 131052-308T, Tampere", "fi-henkilotunnus", "131052-308T", "131052-308T"),
        ("Mijn BSN is 111222333.", "nl-bsn", "111222333", "111222333"),
        ("Burgerservicenummer: 1112.22.333", "nl-bsn", "1112.22.333", "111222333"),
        ("BSN 111 222 333", "nl-bsn", "111 222 333", "111222333"),
        ("Il mio codice fiscale \u{e8} RSSMRA85T10A562S.", "it-codice-fiscale", "RSSMRA85T10A562S", "RSSMRA85T10A562S"),
        ("Rossi Mario, rssmra85t10a562s", "it-codice-fiscale", "rssmra85t10a562s", "RSSMRA85T10A562S"),
        ("C.F. RSS MRA 85T10 A562S", "it-codice-fiscale", "RSS MRA 85T10 A562S", "RSSMRA85T10A562S"),
        ("Moje rodn\u{e9} \u{10d}\u{ed}slo je 736028/5163.", "cz-rodne-cislo", "736028/5163", "7360285163"),
        ("RODN\u{c9} \u{10c}\u{cd}SLO: 7360285163", "cz-rodne-cislo", "7360285163", "7360285163"),
        ("r.\u{10d}. 7360285163", "cz-rodne-cislo", "7360285163", "7360285163"),
        ("R.\u{10c}.: 7360285163", "cz-rodne-cislo", "7360285163", "7360285163"),
        ("Rodn\u{e9} \u{10d}. 7360285163", "cz-rodne-cislo", "7360285163", "7360285163"),
        ("Pacient 736028/5163, Brno", "cz-rodne-cislo", "736028/5163", "7360285163"),
        // A foreigner's number, with 60, 40 or 20 added to the day or month.
        ("Samordningsnummer 010361+9870", "se-personnummer", "010361+9870", "010361+9870"),
        ("F\u{f8}dselsnummer 55044560185", "no-fodselsnummer", "55044560185", "55044560185"),
        ("Rodn\u{e9} \u{10d}\u{ed}slo 402115/5160", "cz-rodne-cislo", "402115/5160", "4021155160"),
        // In groups, sixteen hexadecimal digits are no hash.
        ("C.F. ABC DEF 16D44 C000C", "it-codice-fiscale", "ABC DEF 16D44 C000C", "ABCDEF16D44C000C"),
        ("Personnummer 19811228 9874", "se-personnummer", "19811228 9874", "8112289874"),
        // A letter, or sixteen characters, leave no other reading.
        ("Telefon 131052-308T", "fi-henkilotunnus", "131052-308T", "131052-308T"),
        ("Order RSSMRA85T10A562S", "it-codice-fiscale", "RSSMRA85T10A562S", "RSSMRA85T10A562S"),
        // Born before 1954: three digits after the slash and no check.
        ("Rodn\u{e9} \u{10d}\u{ed}slo 010101/999", "cz-rodne-cislo", "010101/999", "010101999"),
        // A byte order mark, no-break spaces and letters outside ASCII.
        ("\u{feff}\u{141}\u{f3}d\u{17a}, PESEL\u{a0}44051401359\u{201d}", "pl-pesel", "44051401359", "44051401359"),
        ("\u{feff}\u{158}\u{ed}\u{10d}any: r\u{10d}\u{a0}7360285163", "cz-rodne-cislo", "7360285163", "7360285163"),
        ("\u{feff}\u{c5}sa \u{e4}r\u{a0}811228-9874\u{feff}", "se-personnummer", "811228-9874", "8112289874"),
    ] {
        let want = vec![(kind.to_owned(), covered.to_owned(), value.to_owned())];
        assert_eq!(found(&persons(), text), want, "{text}");
        // With every rule on, no other kind claims the digits.
        let wide: Vec<_> = found(&wide(), text).into_iter().filter(|f| f.0 != "street-address").collect();
        assert_eq!(wide, want, "all rules: {text}");
    }
}

#[test]
fn numbers_that_only_look_like_one() {
    let d = persons();
    for text in [
        // No word for them, where other numbers are written the same way.
        "070761-4285",
        "0707614285",
        "Kunde 070761-4285",
        "111222333",
        "Klant 111222333",
        "44051401359",
        "Pacjent 44051401359",
        "8112289874",
        "198112289874",
        "811228 9874",
        "7360285163",
        "010101/999",
        "Kund 010361+9870",
        "Kund 811228-9874+12",
        "Pasient 55044560185",
        "Pacient 402115/5160",
        // The word belongs to a phone, or the number to an order.
        "Telefon 811228-9874",
        "Tel. 44051401359",
        "Order 811228-9874",
        "Faktura 44051401359, factuur 111222333",
        "BSN of factuur 111222333",
        // Another country's word.
        "BSN 44051401359",
        // Dates no calendar has.
        "CPR 320161-4285",
        "CPR 310261-4285",
        "CPR 991399-1234",
        "Personnummer 811328-9874",
        // A wrong check digit.
        "PESEL 44051401358",
        "Personnummer 811228-9875",
        "F\u{f8}dselsnummer 15044560192",
        "Henkil\u{f6}tunnus 131052-308U",
        "BSN 111222334",
        "Codice fiscale RSSMRA85T10A562T",
        "Rodn\u{e9} \u{10d}\u{ed}slo 736028/5164",
        // Pieces of longer numbers and names.
        "PESEL 440514013591",
        "PESEL 44051401359 44",
        "Kund +811228-9874",
        "PESEL 44051401359-1",
        "PESEL 1-44051401359",
        "Personnummer 811228-98745",
        "BSN 111222333.5",
        "XRSSMRA85T10A562S",
        "RSSMRA85T10A562S5",
        "RSSMRA85t10A562S",
        "736028/5163/2",
        "2/736028/5163",
        "131052-308T5",
        // A hash of sixteen hexadecimal digits whose check letter fits.
        "abcdef16d44c000c",
        "bfeaef16d44c028a",
        // No number after the word.
        "PESEL",
        "CPR",
        "personnummer 811228-",
        "codice fiscale RSSMRA85T10A562",
        "",
    ] {
        assert_eq!(found(&d, text), [], "{text}");
    }
}

/// A date and a time, or a year with a month and a serial number, may pass
/// the check by chance: one in ten or eleven does.
#[test]
fn dates_and_serial_numbers_need_the_word() {
    let d = persons();
    let mut seen = [0; 3];
    for last in 0..10_000 {
        for (i, (number, word)) in [
            (format!("240115-{last:04}"), "Personnummer"),
            (format!("201201-{last:04}"), "Personnummer"),
            (format!("201201/{last:04}"), "Rodn\u{e9} \u{10d}\u{ed}slo"),
        ]
        .into_iter()
        .enumerate()
        {
            let time = last / 100 < 24 && last % 100 < 60;
            if i > 0 || time {
                assert_eq!(found(&d, &number), [], "{number}");
                seen[i] += found(&d, &format!("{word} {number}")).iter().filter(|f| f.0 != "dk-cpr").count();
            }
        }
    }
    assert!(seen.iter().all(|&n| n > 100), "{seen:?}");
}

/// A word of another country does not count, so `CPR 811228-9874` is found as
/// without it. A phone gives way to the number of a person where the detector looks for
/// that kind.
#[test]
fn a_phone_gives_way_to_the_number_of_a_person() {
    let phones = only(Extractor::Cursor, &[PiiKind::Phone]);
    let d = wide();
    for (text, kind) in [
        ("Kund 640823-3234", "se-personnummer"),
        ("Personnummer 640823-3234", "se-personnummer"),
        ("CPR 070761-4285", "dk-cpr"),
    ] {
        assert_eq!(kinds(&phones, text), ["phone"], "{text}");
        assert_eq!(kinds(&d, text), [kind], "{text}");
    }
    assert_eq!(kinds(&d, "Telefon 811228-9874"), ["phone"]);
    assert_eq!(kinds(&d, "CPR 811228-9874"), ["se-personnummer"]);
    assert_eq!(kinds(&d, "PESEL 736028/5163"), ["cz-rodne-cislo"]);
}

/// A word for the number of a person takes none away that another kind's check
/// finds. One in eleven passes the NHS check, and one in ten a routing
/// number's.
#[test]
fn a_word_for_the_number_of_a_person_leaves_the_other_kinds() {
    let d = wide();
    for (kind, word, start, digits) in [
        ("uk-nhs", "CPR-nummer", "0707", 6),
        ("de-steuer-id", "PESEL", "602314", 5),
        ("br-cpf", "PESEL", "602314", 5),
        ("aba-routing", "Rodn\u{e9} \u{10d}\u{ed}slo", "010101", 3),
        ("tracking-number", "Personnummer", "20870101", 4),
    ] {
        let hits = |word: &str| {
            let step = if digits > 4 { 13 } else { 1 };
            let numbers = (0..10_usize.pow(digits)).step_by(step).take(3000);
            let texts = numbers.map(|n| format!("{word} {start}{n:0width$}", width = digits as usize));
            texts.filter(|text| kinds(&d, text).contains(&kind)).count()
        };
        assert!(hits("Kunde") > 0, "{kind}");
        assert_eq!(hits(word), hits("Kunde"), "{kind}");
    }
}

#[test]
fn evidence_and_labels() {
    use PiiConfidence::*;
    let tier = |d: &PiiDetector, text: &str| {
        let layer = layer(d, text);
        layer.mentions().map(|m| m.confidence()).collect::<Vec<_>>()
    };
    let d = pack(Pack::EuIdentity);
    assert_eq!(tier(&d, "811228-9874"), [Checksum]);
    assert_eq!(tier(&d, "Personnummer 811228-9874"), [LabelledChecksum]);
    assert_eq!(tier(&d, "PESEL 44051401359"), [LabelledChecksum]);
    assert_eq!(tier(&d, "BSN 111222333"), [LabelledChecksum]);
    assert_eq!(tier(&d, "CPR 070761-4285"), [Labelled]);
    assert_eq!(tier(&d, "Rodn\u{e9} \u{10d}\u{ed}slo 010101/999"), [Labelled]);
    // A caller may take CPR numbers with no label, or add a label.
    let bare = persons().with_label_policy(PiiKind::DkCpr, LabelPolicy::None);
    assert_eq!(kinds(&bare, "070761-4285"), ["dk-cpr"]);
    let journal = persons().with_extra_label(PiiKind::DkCpr, "journal");
    assert_eq!(kinds(&journal, "Journal 070761-4285"), ["dk-cpr"]);
}

/// Every number that differs from `number` in one digit.
fn one_digit_changed(number: &str) -> impl Iterator<Item = Vec<u8>> + '_ {
    let digits = number.bytes().enumerate().filter(|(_, c)| c.is_ascii_digit());
    digits.flat_map(move |(i, old)| {
        (b'0'..=b'9').filter(move |&c| c != old).map(move |c| {
            let mut changed = number.as_bytes().to_vec();
            changed[i] = c;
            changed
        })
    })
}

#[test]
fn published_examples_pass_and_one_changed_digit_does_not() {
    fn of<const N: usize>(f: fn(&[u8; N]) -> bool) -> impl Fn(&[u8]) -> bool {
        move |c| f(c.try_into().unwrap())
    }
    type Check = Box<dyn Fn(&[u8]) -> bool>;
    let checks: [(&str, Check); 9] = [
        ("44051401359", Box::new(of(check::pesel))),
        ("8112289874", Box::new(check::personnummer)),
        ("198112289874", Box::new(check::personnummer)),
        ("6408233234", Box::new(check::personnummer)),
        ("15044560191", Box::new(of(check::fodselsnummer))),
        ("131052-308T", Box::new(of(check::henkilotunnus))),
        ("111222333", Box::new(of(check::bsn))),
        ("RSSMRA85T10A562S", Box::new(of(check::codice_fiscale))),
        ("7360285163", Box::new(check::rodne_cislo)),
    ];
    for (number, passes) in checks {
        assert!(passes(number.as_bytes()), "{number}");
        for changed in one_digit_changed(number) {
            // 1881 and 2081 are centuries of the same ten digits.
            if number.len() == 12 && matches!(&changed[..2], b"18" | b"20") {
                continue;
            }
            assert!(!passes(&changed), "{number}: {}", String::from_utf8_lossy(&changed));
        }
    }
    assert!(check::cpr(b"0707614285"));
}

#[test]
fn letters_of_a_code_are_checked_too() {
    for (i, letters) in [(0, b'A'..=b'Z'), (8, b'A'..=b'Z'), (11, b'A'..=b'Z'), (15, b'A'..=b'Z')] {
        let mut code = *b"RSSMRA85T10A562S";
        let own = code[i];
        for c in letters {
            code[i] = c;
            assert_eq!(check::codice_fiscale(&code), c == own, "{}", String::from_utf8_lossy(&code));
        }
    }
    // Every check character but the right one.
    let right =
        (b'0'..=b'Z').filter(|&c| check::henkilotunnus(&[b"131052-308".as_slice(), &[c]].concat().try_into().unwrap()));
    assert_eq!(right.collect::<Vec<_>>(), b"T");
    // Digits written as letters because two people would share a code.
    let mut code = *b"RSSMRA85T10A56NA";
    let passing = (b'A'..=b'Z').filter(|&c| {
        code[15] = c;
        check::codice_fiscale(&code)
    });
    assert_eq!(passing.count(), 1);
}

/// Every check digit for a date: whether one of them passes.
fn any_check(dates: &str, serial: &str, passes: impl Fn(&[u8]) -> bool) -> bool {
    (0..100).any(|n| passes(format!("{dates}{serial}{n:02}").as_bytes()))
}

#[test]
fn dates_no_calendar_has() {
    let pesel = |date: &str| any_check(date, "013", |d| check::pesel(d.try_into().unwrap()));
    // 1996-02-29, 2000-02-29 and 2099-12-31.
    for date in ["960229", "002229", "993231"] {
        assert!(pesel(date), "{date}");
    }
    // 1997-02-29, 1900-02-29, 1844-05-14, 2100-01-01, months 0 and 13, day 0.
    for date in ["970229", "000229", "448514", "004101", "440014", "441314", "440500", "440532", "440431"] {
        assert!(!pesel(date), "{date}");
    }
    let swedish = |date: &str| any_check(date, "98", check::personnummer);
    for date in ["960229", "000229", "811288", "19960229", "20000229"] {
        assert!(swedish(date), "{date}");
    }
    for date in ["970229", "811328", "811200", "811232", "811292", "811260", "19000229", "21811228", "17811228"] {
        assert!(!swedish(date), "{date}");
    }
    let norwegian = |date: &str| {
        (100..1000).any(|n| any_check(date, &n.to_string(), |d| check::fodselsnummer(d.try_into().unwrap())))
    };
    for date in ["290296", "311299", "411299"] {
        assert!(norwegian(date), "{date}");
    }
    for date in ["290297", "321299", "011399", "001299", "721299", "401299"] {
        assert!(!norwegian(date), "{date}");
    }
    let finnish =
        |head: &str| (b'0'..=b'Z').any(|c| check::henkilotunnus(&[head.as_bytes(), &[c]].concat().try_into().unwrap()));
    for head in ["131052-908", "131052+908", "131002A908", "131052Y908", "290200A908", "131052-002"] {
        assert!(finnish(head), "{head}");
    }
    for head in ["321052-908", "131352-908", "290200-908", "131052-001", "131052-000", "131052G908", "131052/908"] {
        assert!(!finnish(head), "{head}");
    }
    let czech = |date: &str| any_check(date, "51", check::rodne_cislo);
    for date in ["736028", "731028", "042128", "047128", "040229"] {
        assert!(czech(date), "{date}");
    }
    for date in ["731328", "736328", "732128", "737128", "730229", "736032", "730028", "735028"] {
        assert!(!czech(date), "{date}");
    }
    let italian = |code: &str| {
        (b'A'..=b'Z').any(|c| check::codice_fiscale(&[code.as_bytes(), &[c]].concat().try_into().unwrap()))
    };
    for code in ["RSSMRA85T10A562", "RSSMRA85T50A562", "RSSMRA85T31A562", "RSSMRA85T71A562", "RSSMRA84B29A562"] {
        assert!(italian(code), "{code}");
    }
    for code in ["RSSMRA85T32A562", "RSSMRA85T72A562", "RSSMRA85T00A562", "RSSMRA85F10A562", "RSSMRA85B29A562"] {
        assert!(!italian(code), "{code}");
    }
    let danish = |d: &[u8; 10]| check::cpr(d);
    assert!(danish(b"2902040000") && danish(b"2902000000"));
    assert!(!danish(b"2902050000") && !danish(b"0013610000") && !danish(b"3104610000") && !danish(b"0004610000"));
}

#[test]
fn remainders_of_ten() {
    // Up to 1985 a rodné číslo may end in 0 where the first nine digits
    // leave 10. Every other digit in its place is refused.
    for (year, passes) in [("73", true), ("86", false)] {
        let n = (0..1000).find(|n| format!("{year}6028{n:03}").parse::<u32>().unwrap() % 11 == 10).unwrap();
        for last in 0..10 {
            let number = format!("{year}6028{n:03}{last}");
            assert_eq!(check::rodne_cislo(number.as_bytes()), passes && last == 0, "{number}");
        }
    }
    // A BSN of equal digits is no number.
    assert!(!check::bsn(b"000000000"));
}
