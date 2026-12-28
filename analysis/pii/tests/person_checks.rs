//! The checks of the numbers a register gives a person against values that a
//! second program worked out (`tests/data/person-checks.tsv` says how and
//! why no number in it is that of a living person), and limits of years that
//! the table leaves out.

use turbo_pii::checksum::persons as check;

/// Whether the check of `kind` passes `value`.
fn passes(kind: &str, value: &str) -> bool {
    let v = value.as_bytes();
    match kind {
        "pl-pesel" => check::pesel(v.try_into().unwrap()),
        "se-personnummer" => check::personnummer(v),
        "no-fodselsnummer" => check::fodselsnummer(v.try_into().unwrap()),
        "fi-henkilotunnus" => check::henkilotunnus(v.try_into().unwrap()),
        "cz-rodne-cislo" => check::rodne_cislo(v),
        "it-codice-fiscale" => check::codice_fiscale(v.try_into().unwrap()),
        _ => panic!("no check for {kind}"),
    }
}

#[test]
fn values_worked_out_apart_from_the_code() {
    let table = include_str!("data/person-checks.tsv");
    let mut seen = 0;
    let mut wrong = Vec::new();
    for line in table.lines().filter(|l| !l.starts_with('#')) {
        let fields: Vec<_> = line.split('\t').collect();
        let [kind, value, right] = fields[..] else { panic!("{line}") };
        assert!(matches!(right, "yes" | "no"), "{line}");
        seen += 1;
        if passes(kind, value) != (right == "yes") {
            wrong.push(line);
        }
    }
    assert_eq!(wrong, [""; 0]);
    assert!(seen > 380, "{seen}");
}

/// How many of the 999 numbers `date` and three digits pass, and that `000`
/// does not. Their serial numbers stay out of the table.
fn nine_digits(date: &str) -> usize {
    assert!(!check::rodne_cislo(format!("{date}000").as_bytes()), "{date}");
    (1..1000).filter(|n| check::rodne_cislo(format!("{date}{n:03}").as_bytes())).count()
}

#[test]
fn years_of_a_rodne_cislo() {
    // Nine digits are for births before 1954.
    assert_eq!(nine_digits("531231"), 999);
    assert_eq!(nine_digits("540101"), 0);
    // Ten digits with a year up to 53 are for births from 2000 on, so none of
    // them ends in 0 where the first nine digits leave 10.
    let ten = |date: &str| {
        let left = |n: &u32| format!("{date}{n:03}").parse::<u32>().unwrap() % 11 == 10;
        (0..1000).filter(left).filter(|n| check::rodne_cislo(format!("{date}{n:03}0").as_bytes())).count()
    };
    assert_eq!((ten("531231"), ten("491231")), (0, 0));
    assert_eq!((ten("540101") > 80, ten("851231") > 80, ten("860101")), (true, true, 0));
    // 20 is added to the month for births from 2004 on.
    let added = |date: &str| (0..10_000).filter(|n| check::rodne_cislo(format!("{date}{n:04}").as_bytes())).count();
    assert_eq!((added("032115"), added("037115")), (0, 0));
    assert!(added("042115") > 900 && added("047115") > 900);
}

#[test]
fn centuries_of_a_personnummer() {
    let any = |date: &str| (10..10_000).any(|n| check::personnummer(format!("{date}{n:04}").as_bytes()));
    for (date, passes) in [("17991231", false), ("18000101", true), ("20991231", true), ("21000101", false)] {
        assert_eq!(any(date), passes, "{date}");
    }
    // The serial number 000 is given to no one, with any check digit.
    assert!(!(0..10).any(|n| check::personnummer(format!("20870101000{n}").as_bytes())));
}

/// Letters that stand for the digits 0 to 9 in a codice fiscale, seen in the
/// day: `X` as a place is that of no town.
#[test]
fn letters_for_digits_in_a_codice_fiscale() {
    let any = |code: &str| (b'A'..=b'Z').any(|c| passes("it-codice-fiscale", &format!("{code}{}", c as char)));
    for (digit, letter) in "LMNPQRSTUV".chars().enumerate() {
        // February 1985 had 28 days and January 31.
        assert_eq!(any(&format!("RSSMRA85B2{letter}X562")), digit < 9, "{letter}");
        assert_eq!(any(&format!("RSSMRA85A3{letter}X562")), digit < 2, "{letter}");
        assert_eq!(any(&format!("RSSMRA85A{letter}1X562")), matches!(digit, 0..=7), "{letter}");
    }
    assert!(!any("RSSMRA85B2KX562") && !any("RSSMRA85B2WX562"));
}
