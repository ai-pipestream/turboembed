use super::*;

struct Two;
impl UnitWords for Two {
    const WORDS: &'static [Word] = &[l("km", Length::Kilometer), g("lb", Weight::Pound)];
    const TIMES: &'static [(&'static str, Per)] = &[("h", Per::Hour)];
    const COUNTRIES: &'static [(&'static str, Generic, &'static str)] = &[("x", Generic::Dollar, "usd")];
}

#[test]
fn entries_index_each_table_by_its_own_dim() {
    let all = entries::<Two>();
    let of = |dim: Dim| all.iter().filter(|e| e.dim == dim).map(|e| (e.word, e.value)).collect::<Vec<_>>();
    let symbols = SYMBOLS.iter().enumerate().map(|(i, w)| (w.word, i as i64 + 2));
    assert_eq!(of(RAW), [("km", 0), ("lb", 1)].into_iter().chain(symbols).collect::<Vec<_>>());
    assert_eq!(word::<Two>(1).map(|w| w.word), Some("lb"));
    assert_eq!(word::<Two>(2).map(|w| w.word), Some("yd"));
    assert!(word::<Two>(2 + SYMBOLS.len() as i64).is_none());
    assert!(word::<Two>(-1).is_none());
    assert_eq!(of(TIME), [("h", 0)]);
    assert_eq!(of(COUNTRY), [("x", 0)]);
    assert_eq!(of(SCALE_WORD), [("c", 0), ("f", 1)]);
    assert_eq!(of(CODE).len(), CODES.len());
    assert!(all.iter().filter(|e| e.dim == CODE).all(|e| e.flags == PREFIX));
    assert_eq!(all.len(), 2 + SYMBOLS.len() + 1 + 1 + 2 + CODES.len());
}

/// Each quantity `units` reads in `text`, as its surface and value.
pub(in crate::lang) fn read(units: &'static dyn crate::Grammar, text: &str) -> Vec<(String, f64)> {
    let mut parser = crate::Parser::new(units);
    parser.parse(text);
    let mut got = Vec::new();
    parser.select(text, crate::Output::Quantity, &mut got);
    got.iter()
        .filter_map(|m| Some((text[m.start as usize..m.end as usize].to_owned(), m.value.quantity()?.value().to_f64())))
        .collect()
}

pub(in crate::lang) fn one(s: &str, v: f64) -> Vec<(String, f64)> {
    vec![(s.to_owned(), v)]
}

#[test]
fn money_and_half_reads_no_end_of_a_longer_count() {
    use crate::{DUTCH_UNITS, ENGLISH_UNITS, SPANISH_UNITS};
    // A hundred or a scale before a joining word goes on into the count.
    let text = "three hundred and 5 dollars and a half";
    assert_eq!(read(&ENGLISH_UNITS, text), one("three hundred and 5 dollars", 305.0));
    assert_eq!(read(&SPANISH_UNITS, "ciento cinco euros y medio"), one("ciento cinco euros", 105.0));
    let text = "three hundred and 5 dollars and a half per hour";
    assert_eq!(read(&ENGLISH_UNITS, text), one("three hundred and 5 dollars", 305.0));
    assert_eq!(read(&SPANISH_UNITS, "mil y 5 euros y medio"), one("mil y 5 euros", 1005.0));
    assert_eq!(read(&DUTCH_UNITS, "honderd en 5 euro en een half"), one("honderd en 5 euro", 105.0));
    // A dash of any kind after a hundred, or a run of them, goes on
    // into the count too: no reading takes the half.
    for text in [
        "three hundred - 5 dollars and a half",
        "three hundred \u{2013} 5 dollars and a half",
        "three hundred \u{2014} 5 dollars and a half",
        "hundred\u{2013}5 dollars and a half",
        "three hundred -- 5 dollars and a half",
        "hundred--5 dollars and a half",
    ] {
        let got = read(&ENGLISH_UNITS, text);
        assert!(got.iter().all(|(_, v)| v.fract() == 0.0), "{text}: {got:?}");
    }
    for text in ["cien \u{2013} 5 euros y medio", "cien--5 euros y medio"] {
        let got = read(&SPANISH_UNITS, text);
        assert!(got.iter().all(|(_, v)| v.fract() == 0.0), "{text}: {got:?}");
    }
    for text in ["honderd \u{2013} 5 euro en een half", "honderd--5 euro en een half"] {
        let got = read(&DUTCH_UNITS, text);
        assert!(got.iter().all(|(_, v)| v.fract() == 0.0), "{text}: {got:?}");
    }
    // A numeral before a joining word or a hyphen is an amount of its own.
    assert_eq!(read(&ENGLISH_UNITS, "5 and 3 dollars and a half"), one("3 dollars and a half", 3.5));
    assert_eq!(read(&ENGLISH_UNITS, "2 - 3 dollars and a half"), one("3 dollars and a half", 3.5));
    assert_eq!(read(&SPANISH_UNITS, "5 y 3 euros y medio"), one("3 euros y medio", 3.5));
    assert_eq!(read(&DUTCH_UNITS, "5 en 3 euro en een half"), one("3 euro en een half", 3.5));
    // A grouped numeral is one count.
    assert_eq!(read(&ENGLISH_UNITS, "1 200 dollars and a half"), one("1 200 dollars and a half", 1200.5));
    assert_eq!(read(&SPANISH_UNITS, "1.200 euros y medio"), one("1.200 euros y medio", 1200.5));
}

#[test]
fn a_sign_that_a_hundred_continues_leaves_no_unsigned_tail() {
    use crate::{DUTCH_UNITS, ENGLISH_UNITS, SPANISH_UNITS};
    // A negation word, or a dash after a joining word, between a hundred
    // or a scale and the count goes on into the count: the money from the
    // sign has no half, and neither has the money from the count after it.
    let halved = |units: &'static dyn crate::Grammar, text: &str| {
        let got = read(units, text);
        assert!(got.iter().all(|(_, v)| v.fract() == 0.0), "{text}: {got:?}");
    };
    for text in [
        "hundred minus 5 dollars and a half",
        "hundred minus 5 dollars and a half per hour",
        "three hundred minus 5 dollars and a half",
        "a thousand minus 5 dollars and a half per hour",
        "hundred negative 5 dollars and a half",
        "hundred and minus 5 dollars and a half",
        "hundred - minus 5 dollars and a half",
        "hundred\nminus 5 dollars and a half",
        "twenty minus five dollars and a half",
        "hundred minus five dollars and a half",
        "hundred and - 5 dollars and a half",
        "hundred and - 5 dollars and a half per hour",
        "hundred and -5 dollars and a half",
        "hundred and \u{2013} 5 dollars and a half",
        "hundred and - - 5 dollars and a half",
    ] {
        halved(&ENGLISH_UNITS, text);
    }
    for text in [
        "cien y menos 5 euros y medio",
        "cien y menos 5 euros y medio por hora",
        "mil menos 5 euros y medio",
        "cien menos 5 euros y medio",
        "cien y - 5 euros y medio",
        "cien y -5 euros y medio por hora",
    ] {
        halved(&SPANISH_UNITS, text);
    }
    for text in [
        "honderd min 5 euro en een half",
        "honderd min 5 euro en een half per uur",
        "honderd en min 5 euro en een half",
        "honderd en - 5 euro en een half",
        "honderd en -5 euro en een half per uur",
    ] {
        halved(&DUTCH_UNITS, text);
    }
    // A sign after a number word below a hundred, after a numeral before a
    // joining word, or past a comma or a paragraph break signs the money.
    assert_eq!(read(&ENGLISH_UNITS, "twenty minus 5 dollars and a half"), one("minus 5 dollars and a half", -5.5));
    assert_eq!(read(&ENGLISH_UNITS, "5 and -3 dollars and a half"), one("-3 dollars and a half", -3.5));
    assert_eq!(read(&ENGLISH_UNITS, "5 and - 3 dollars and a half"), one("3 dollars and a half", 3.5));
    assert_eq!(read(&ENGLISH_UNITS, "twenty and -5 dollars and a half"), one("-5 dollars and a half", -5.5));
    assert_eq!(read(&ENGLISH_UNITS, "minus 5 dollars and a half"), one("minus 5 dollars and a half", -5.5));
    let text = "hundred\n\nminus 5 dollars and a half";
    assert_eq!(read(&ENGLISH_UNITS, text).last(), one("minus 5 dollars and a half", -5.5).last());
    assert_eq!(read(&SPANISH_UNITS, "veinte y menos 5 euros y medio"), one("menos 5 euros y medio", -5.5));
    assert_eq!(read(&DUTCH_UNITS, "min 5 euro en een half"), one("min 5 euro en een half", -5.5));
    // A count of its own after a plain sign word reads with that sign.
    assert_eq!(
        read(&ENGLISH_UNITS, "hundred plus 5 dollars and a half").last(),
        one("5 dollars and a half", 5.5).last()
    );
}

#[test]
fn a_hundred_or_a_scale_has_its_power_of_ten() {
    use crate::{DUTCH_UNITS, ENGLISH_UNITS, Grammar, SPANISH_UNITS};
    let (en, es, nl) = (ENGLISH_UNITS.lexicon(), SPANISH_UNITS.lexicon(), DUTCH_UNITS.lexicon());
    assert_eq!(scale_power(en, "hundred"), Some(2));
    assert_eq!(scale_power(en, "thousand"), Some(3));
    assert_eq!(scale_power(en, "million"), Some(6));
    assert_eq!(scale_power(es, "cien"), Some(2));
    assert_eq!(scale_power(es, "doscientos"), Some(2));
    assert_eq!(scale_power(es, "mil"), Some(3));
    assert_eq!(scale_power(nl, "honderd"), Some(2));
    assert_eq!(scale_power(nl, "duizend"), Some(3));
    for (units, word) in [(en, "five"), (en, "twenty"), (es, "cinco"), (nl, "drie"), (en, "dollars")] {
        assert_eq!(scale_power(units, word), None, "{word}");
    }
}

#[test]
fn the_unit_dims_follow_the_number_dims_without_a_gap() {
    let dims = [RAW, UNIT, QTY, CODE, SCALE_WORD, TIME, COUNTRY, PLAIN_NEG].map(|d| d.0);
    assert_eq!(dims, std::array::from_fn(|i| NUMBER_DIMS + i as u16));
    assert_eq!(UNIT_DIMS, NUMBER_DIMS + dims.len() as u16);
    assert_eq!(code_unit("usd"), Some(Unit::Currency(CurrencyUnit::Code(code("usd").unwrap()))));
    assert_eq!(code_unit("zzz"), None);
}
