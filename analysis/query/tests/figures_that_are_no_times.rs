//! Figures that are amounts, lengths and counts where they stand, not
//! times (#4959). A dotted figure after a Spanish cue is a clock only
//! where it ends its phrase (`desde 3.30`), not before a unit, a currency
//! or a noun, nor after a word of prose (`desde 3.30 euros`, `python
//! desde 3.10`). An hour with glued minutes is a clock after a clock cue,
//! beside a day or before a part of the day (`a las 15h30`, `después de
//! 15h30`), and a length anywhere else (`película de 1h45`, `más de 2h30
//! de espera`). A bare number after a move cue is the day the move counts
//! from only where it ends its phrase (`3 días después de 15`), not
//! before a noun or an amount (`3 días después de 15 personas`). In
//! English a number after `the` is a length before every time unit
//! (`before the 2000 mins`). Each row is held in both query APIs and in
//! the document annotator. Reference: 2026-07-14.

include!("support/three_paths.rs");

/// A unit, a currency, a percent sign or a noun after the dotted figure
/// makes it an amount, with or without a cue or a sign before it, and so
/// does a word of prose before the cue: no clock is read, and the
/// amount filters and the free text are those of the bare amount.
#[test]
fn a_dotted_figure_beside_a_unit_or_prose_is_no_clock() {
    check(
        "es",
        &[
            ("desde 3.30 euros", (&["desde 3.30 euros|Gte|3.30 EUR"], ""), (&["3.30 euros|3.30 EUR"], ""), &[]),
            ("desde 3.30 kg", (&["desde 3.30 kg|Gte|3.3 kg"], ""), (&["3.30 kg|3.3 kg"], ""), &[]),
            ("desde 3.30 %", (&["desde 3.30 %|Gte|3.3 %"], ""), (&["3.30 %|3.3 %"], ""), &[]),
            (
                "después de 3.30 metros",
                (&["3.30 metros|Eq|3.3 m"], "después"),
                (&["3.30 metros|3.3 m"], "después"),
                &[],
            ),
            (
                "después de 3.30 litros",
                (&["3.30 litros|Eq|3.3 l"], "después"),
                (&["3.30 litros|3.3 l"], "después"),
                &[],
            ),
            (
                "después de 3.30 dólares",
                (&["3.30 dólares|Eq|3.3 USD"], "después"),
                (&["3.30 dólares|3.3 USD"], "después"),
                &[],
            ),
            (
                "después de 3.30 horas",
                (&["después de 3.30 horas|Gt|PT3.3H"], ""),
                (&["3.30 horas|PT3.3H"], "después"),
                &["3.30 horas|None|PT3.3H"],
            ),
            (
                "después de 3.30 minutos",
                (&["después de 3.30 minutos|Gt|PT3.3M"], ""),
                (&["3.30 minutos|PT3.3M"], "después"),
                &["3.30 minutos|None|PT3.3M"],
            ),
            ("desde 3.30 personas", (&[], "3.30 personas"), (&[], "3.30 personas"), &[]),
            ("python desde 3.10", (&[], "python 3.10"), (&[], "python 3.10"), &[]),
            ("kernel hasta 6.12", (&[], "kernel 6.12"), (&[], "kernel 6.12"), &[]),
            ("> 15.30 %", (&["> 15.30 %|Gt|15.3 %"], ""), (&["15.30 %|15.3 %"], ""), &[]),
            ("desde 3.30 y 5.30 euros", (&["5.30 euros|Eq|5.30 EUR"], "3.30"), (&["5.30 euros|5.30 EUR"], "3.30"), &[]),
            // `y` joins no second clock: the figure reads nothing.
            ("desde 3.30 y las 5", (&["5|Range|T05"], "3.30"), (&["5|T05"], "3.30"), &["5|None|T05"]),
            // The word the grammar is shown after the figure opens no
            // filter of its own: the query leaves `h` as it did.
            ("desde 3.30 h", (&[], "3.30 h"), (&[], "3.30 h"), &["3.30 h|None|PT3.3H"]),
            ("> 15.30 h", (&[], "15.30 h"), (&[], "15.30 h"), &["15.30 h|None|PT15.3H"]),
        ],
    );
}

/// Where the dotted figure ends its phrase it is the clock its cue
/// bounds: at the end of the text, before punctuation or a line break,
/// and before a date.
#[test]
fn a_dotted_figure_that_ends_its_phrase_is_a_clock() {
    check(
        "es",
        &[
            (
                "desde 3.30",
                (&["desde 3.30|Gte|T03:30"], ""),
                (&["desde 3.30|T03:30"], ""),
                &["desde 3.30|Since|T03:30"],
            ),
            (
                "hasta 3.30",
                (&["hasta 3.30|Lt|T03:30"], ""),
                (&["hasta 3.30|T03:30"], ""),
                &["hasta 3.30|Before|T03:30"],
            ),
            (
                "después de 3.30",
                (&["después de 3.30|Gt|T03:30"], ""),
                (&["después de 3.30|T03:30"], ""),
                &["después de 3.30|After|T03:30"],
            ),
            (
                "desde 3.30, luego",
                (&["desde 3.30|Gte|T03:30"], "luego"),
                (&["desde 3.30|T03:30"], "luego"),
                &["desde 3.30|Since|T03:30"],
            ),
            (
                "desde 3.30 del lunes",
                (&["desde 3.30|Gte|T03:30", "lunes|Range|XXXX-WXX-1"], ""),
                (&["desde 3.30|T03:30", "lunes|XXXX-WXX-1"], ""),
                &["desde 3.30|Since|T03:30", "lunes|None|XXXX-WXX-1"],
            ),
            (
                "desde 3.30\nsegunda línea",
                (&["desde 3.30|Gte|T03:30"], "segunda línea"),
                (&["desde 3.30|T03:30"], "segunda línea"),
                &["desde 3.30|Since|T03:30"],
            ),
            ("> 15.30", (&["> 15.30|Gt|T15:30"], ""), (&["> 15.30|T15:30"], ""), &["> 15.30|After|T15:30"]),
        ],
    );
    // After `las` the query is shown no further word and keeps the
    // clock, as it did. Only the two query paths are held here: what a
    // document reads in the `h` is not this test's to pin.
    let paths = Paths::new("es");
    assert_eq!(paths.one_pass("a las 3.30 h"), owned((&["3.30|Range|T03:30"], "h")));
    assert_eq!(paths.profile("a las 3.30 h"), owned((&["3.30|T03:30"], "h")));
}

/// An hour with glued minutes is a length where no clock cue, day or
/// part of the day stands beside it, where the next words count it
/// (`de vuelo`, `de duración`) and after a sign: free text on every
/// path.
#[test]
fn glued_hour_and_minutes_without_a_clock_cue_are_a_length() {
    check(
        "es",
        &[
            ("película de 1h45", (&[], "película 1h45"), (&[], "película 1h45"), &[]),
            ("vuelo de 2h30", (&[], "vuelo 2h30"), (&[], "vuelo 2h30"), &[]),
            ("una película de 2h10 de duración", (&[], "película 2h10 duración"), (&[], "película 2h10 duración"), &[]),
            ("durante 2h30", (&[], "2h30"), (&[], "2h30"), &[]),
            ("hace 2h30", (&[], "hace 2h30"), (&[], "hace 2h30"), &[]),
            ("cada 2h30", (&[], "cada 2h30"), (&[], "cada 2h30"), &[]),
            ("en menos de 2h30", (&[], "menos 2h30"), (&[], "menos 2h30"), &[]),
            ("más de 2h30 de espera", (&[], "2h30 espera"), (&[], "2h30 espera"), &[]),
            ("maratón en 2h30", (&[], "maratón 2h30"), (&[], "maratón 2h30"), &[]),
            ("las 2h30 de vuelo", (&[], "2h30 vuelo"), (&[], "2h30 vuelo"), &[]),
            ("después de 2h30 de vuelo", (&[], "después 2h30 vuelo"), (&[], "después 2h30 vuelo"), &[]),
            ("15h30 personas", (&[], "15h30 personas"), (&[], "15h30 personas"), &[]),
            ("> 2h30", (&[], "2h30"), (&[], "2h30"), &[]),
        ],
    );
}

/// After `las`, a relation cue or `a eso de`, beside a day, before a
/// part of the day and in a range of two clocks, the glued form is the
/// clock `15:30` is.
#[test]
fn glued_hour_and_minutes_after_a_clock_cue_are_a_clock() {
    check(
        "es",
        &[
            (
                "después de 15h30",
                (&["después de 15h30|Gt|T15:30"], ""),
                (&["después de 15h30|T15:30"], ""),
                &["después de 15h30|After|T15:30"],
            ),
            ("a las 15h30", (&["15h30|Range|T15:30"], ""), (&["15h30|T15:30"], ""), &["15h30|None|T15:30"]),
            (
                "el lunes a las 15h30",
                (&["lunes a las 15h30|Range|XXXX-WXX-1T15:30"], ""),
                (&["lunes a las 15h30|XXXX-WXX-1T15:30"], ""),
                &["lunes a las 15h30|None|XXXX-WXX-1T15:30"],
            ),
            ("a eso de 15h30", (&["15h30|Range|T15:30"], ""), (&["15h30|T15:30"], ""), &["15h30|None|T15:30"]),
            (
                "hoy 15h30",
                (&["hoy 15h30|Range|2026-07-14T15:30"], ""),
                (&["hoy 15h30|2026-07-14T15:30"], ""),
                &["hoy 15h30|None|2026-07-14T15:30"],
            ),
            (
                "15h30 de la tarde",
                (&["15h30 de la tarde|Range|T15:30"], ""),
                (&["15h30 de la tarde|T15:30"], ""),
                &["15h30 de la tarde|None|T15:30"],
            ),
            (
                "de 15h30 a 16h45",
                (&["de 15h30 a 16h45|Range|(T15:30,T16:45,PT1H15M)"], ""),
                (&["de 15h30 a 16h45|(T15:30,T16:45,PT1H15M)"], ""),
                &["de 15h30 a 16h45|None|(T15:30,T16:45,PT1H15M)"],
            ),
        ],
    );
}

/// A noun, a unit, a currency or a percent sign after the number makes
/// it a count or an amount: the move reads as without the number, and
/// the amount keeps its own filter.
#[test]
fn a_number_before_a_noun_or_an_amount_is_no_day_to_count_from() {
    check(
        "es",
        &[
            (
                "3 días después de 15 personas",
                (&["3 días después|Range|2026-07-17"], "15 personas"),
                (&["3 días después|2026-07-17"], "15 personas"),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después de 8 sesiones",
                (&["3 días después|Range|2026-07-17"], "8 sesiones"),
                (&["3 días después|2026-07-17"], "8 sesiones"),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "dos semanas antes de 2 partidos",
                (&["dos semanas|Eq|P2W"], "2 partidos"),
                (&["dos semanas|P2W"], "2 partidos"),
                &["dos semanas|None|P2W"],
            ),
            (
                "3 días después de 15 euros",
                (&["3 días después|Range|2026-07-17", "15 euros|Eq|15 EUR"], ""),
                (&["3 días después|2026-07-17", "15 euros|15 EUR"], ""),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después de 15 kilómetros",
                (&["3 días después|Range|2026-07-17", "15 kilómetros|Eq|15 km"], ""),
                (&["3 días después|2026-07-17", "15 kilómetros|15 km"], ""),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "dos semanas antes de 15 %",
                (&["dos semanas|Eq|P2W", "15 %|Eq|15 %"], ""),
                (&["dos semanas|P2W", "15 %|15 %"], ""),
                &["dos semanas|None|P2W"],
            ),
            (
                "de hoy a 9 días después de 31 capítulos",
                (&["de hoy a 9 días después|Range|(2026-07-14,2026-07-23,P9D)"], "31 capítulos"),
                (&["de hoy a 9 días después|(2026-07-14,2026-07-23,P9D)"], "31 capítulos"),
                &["de hoy a 9 días después|None|(2026-07-14,2026-07-23,P9D)"],
            ),
            (
                "3 días después del 15 %",
                (&["3 días después|Range|2026-07-17", "15 %|Eq|15 %"], ""),
                (&["3 días después|2026-07-17", "15 %|15 %"], ""),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "dos semanas antes de 2 a 4 partidos",
                (&["dos semanas|Eq|P2W"], "2 4 partidos"),
                (&["dos semanas|P2W"], "2 4 partidos"),
                &["dos semanas|None|P2W"],
            ),
            // Four figures after `de` that are no year.
            (
                "3 días después de 15 de 5000",
                (&["3 días después|Range|2026-07-17"], "15 5000"),
                (&["3 días después|2026-07-17"], "15 5000"),
                &["3 días después|None|2026-07-17"],
            ),
            // The shown word opens no filter of its own in the query.
            (
                "3 días después de quince h",
                (&["3 días después|Range|2026-07-17"], "quince h"),
                (&["3 días después|2026-07-17"], "quince h"),
                &["3 días después|None|2026-07-17", "quince h|None|PT15H"],
            ),
        ],
    );
}

/// Where the number ends its phrase it is the day the move counts
/// from: at the end of the text, before punctuation, before a clock
/// with its article, and before `de` and a year.
#[test]
fn a_number_that_ends_its_phrase_is_the_day_to_count_from() {
    check(
        "es",
        &[
            (
                "de hoy a 9 días después de 15",
                (&["de hoy a 9 días después de 15|Range|(2026-07-14,2026-07-24,P10D)"], ""),
                (&["de hoy a 9 días después de 15|(2026-07-14,2026-07-24,P10D)"], ""),
                &["de hoy a 9 días después de 15|None|(2026-07-14,2026-07-24,P10D)"],
            ),
            (
                "3 días después de 15",
                (&["3 días después de 15|Range|2026-07-18"], ""),
                (&["3 días después de 15|2026-07-18"], ""),
                &["3 días después de 15|None|2026-07-18"],
            ),
            (
                "3 días después de 15, luego",
                (&["3 días después de 15|Range|2026-07-18"], "luego"),
                (&["3 días después de 15|2026-07-18"], "luego"),
                &["3 días después de 15|None|2026-07-18"],
            ),
            (
                "3 días después del 15",
                (&["3 días después del 15|Range|2026-07-18"], ""),
                (&["3 días después del 15|2026-07-18"], ""),
                &["3 días después del 15|None|2026-07-18"],
            ),
            (
                "3 días después de 15 a las 3",
                (&["3 días después de 15 a las 3|Range|2026-07-18T03:00:00"], ""),
                (&["3 días después de 15 a las 3|2026-07-18T03:00:00"], ""),
                &["3 días después de 15 a las 3|None|2026-07-18T03:00:00"],
            ),
            (
                "de hoy a 9 días después de 15 de 2020",
                (&["de hoy a 9 días después de 15|Range|(2026-07-14,2026-07-24,P10D)", "2020|Range|2020"], ""),
                (&["de hoy a 9 días después de 15|(2026-07-14,2026-07-24,P10D)", "2020|2020"], ""),
                &["de hoy a 9 días después de 15|None|(2026-07-14,2026-07-24,P10D)", "2020|None|2020"],
            ),
        ],
    );
}

/// Every unit of the English time lexicon after `the` and a number
/// makes the number a length, also the ones the unit grammar does not
/// list (`mins`, `secs`, `hrs`, `wk`, `nights`, `fortnight`, `weekends`,
/// `quarters`, `decade`, `centuries`). A year before an event, or before
/// one weekend or quarter, keeps its bound.
#[test]
fn the_before_a_number_and_any_time_unit_is_a_length() {
    check(
        "en",
        &[
            (
                "before the 2000 mins mark",
                (&["before the 2000 mins|Lt|PT2000M"], "mark"),
                (&["before the 2000 mins|PT2000M"], "mark"),
                &["2000 mins|None|PT2000M"],
            ),
            (
                "since the 1500 secs",
                (&["since the 1500 secs|Gte|PT1500S"], ""),
                (&["since the 1500 secs|PT1500S"], ""),
                &["1500 secs|None|PT1500S"],
            ),
            (
                "after the 1500 nights",
                (&["after the 1500 nights|Gt|P1500D"], ""),
                (&["after the 1500 nights|P1500D"], ""),
                &["1500 nights|None|P1500D"],
            ),
            (
                "after the 1500 hrs",
                (&["after the 1500 hrs|Gt|PT1500H"], ""),
                (&["after the 1500 hrs|PT1500H"], ""),
                &["1500 hrs|None|PT1500H"],
            ),
            (
                "after the 1500 wk",
                (&["after the 1500 wk|Gt|P1500W"], ""),
                (&["after the 1500 wk|P1500W"], ""),
                &["1500 wk|None|P1500W"],
            ),
            (
                "after the 1500 wks",
                (&["after the 1500 wks|Gt|P1500W"], ""),
                (&["after the 1500 wks|P1500W"], ""),
                &["1500 wks|None|P1500W"],
            ),
            (
                "after the 1500 fortnight",
                (&["after the 1500 fortnight|Gt|P3000W"], ""),
                (&["after the 1500 fortnight|P3000W"], ""),
                &["1500 fortnight|None|P3000W"],
            ),
            (
                "after the 1500 weekdays",
                (&["after the 1500 weekdays|Gt|P1500WD"], ""),
                (&["after the 1500 weekdays|P1500WD"], ""),
                &["1500 weekdays|None|P1500WD"],
            ),
            (
                "after the 1500 weekends",
                (&["after the 1500 weekends|Gt|P1500WE"], ""),
                (&["after the 1500 weekends|P1500WE"], ""),
                &["1500 weekends|None|P1500WE"],
            ),
            (
                "after the 1500 quarters",
                (&["after the 1500 quarters|Gt|P4500M"], ""),
                (&["after the 1500 quarters|P4500M"], ""),
                &["1500 quarters|None|P4500M"],
            ),
            (
                "after the 1500 decade",
                (&["after the 1500 decade|Gt|P15000Y"], ""),
                (&["after the 1500 decade|P15000Y"], ""),
                &["1500 decade|None|P15000Y"],
            ),
            (
                "after the 1500 centuries",
                (&["after the 1500 centuries|Gt|P150000Y"], ""),
                (&["after the 1500 centuries|P150000Y"], ""),
                &["1500 centuries|None|P150000Y"],
            ),
            (
                "before the 2012 summit",
                (&["before the 2012|Lt|2012"], "summit"),
                (&["before the 2012|2012"], "summit"),
                &["before the 2012|Before|2012"],
            ),
            (
                "since the 1997 incident",
                (&["since the 1997|Gte|1997"], "incident"),
                (&["since the 1997|1997"], "incident"),
                &["since the 1997|Since|1997"],
            ),
        ],
    );
}

/// A currency code after the number keeps "before the" from bounding
/// the year (#4967). The document still reads the bare year.
#[test]
fn a_currency_after_the_number_keeps_the_price() {
    use turbo_analysis_layers::Currency;
    use turbo_numeric::money::{LOWERCASE_ISO_CODES, is_iso_currency, is_test_currency};

    let paths = Paths::new("en");
    let mut misses = Vec::new();
    let mut count = 0;
    let mut check_code = |code: &str| {
        count += 1;
        let text = format!("before the 2000 {code} limit");
        let iso = code.to_ascii_uppercase();
        let got = (paths.one_pass(&text), paths.profile(&text), paths.document(&text));
        let want = (
            (vec![format!("2000 {code}|Eq|2000 {iso}")], "limit".to_owned()),
            (vec![format!("2000 {code}|2000 {iso}")], "limit".to_owned()),
            vec!["2000|None|2000".to_owned()],
        );
        if got != want {
            misses.push(format!("{text:?}: {got:?}"));
        }
    };
    for a in b'A'..=b'Z' {
        for b in b'A'..=b'Z' {
            for c in b'A'..=b'Z' {
                let currency = Currency::new([a, b, c]).unwrap();
                if is_iso_currency(currency) && !is_test_currency(currency) {
                    check_code(currency.as_str());
                }
            }
        }
    }
    for code in LOWERCASE_ISO_CODES {
        check_code(code);
    }
    assert_eq!(count, 231 + 18);
    assert!(misses.is_empty(), "{} wrong:\n{}", misses.len(), misses.join("\n"));
}

/// The word after an ambiguous code is context only. A line break,
/// punctuation or another word keeps the noun out of the phrase.
#[test]
fn an_ambiguous_code_needs_a_price_noun() {
    let paths = Paths::new("en");
    for (tail, free) in [
        ("TOP", "TOP"),
        ("TOP\nlimit", "TOP limit"),
        ("TOP, limit", "TOP limit"),
        ("TOP limit.example", "TOP limit.example"),
        ("SIT exam", "SIT exam"),
        ("STD report", "STD report"),
        ("TOP 10 list", "TOP 10 list"),
        ("top limit", "top limit"),
        ("XTS limit", "XTS limit"),
        ("XXX limit", "XXX limit"),
    ] {
        let text = format!("before the 2000 {tail}");
        assert_eq!(paths.one_pass(&text), owned((&["before the 2000|Lt|2000"], free)), "{text:?}");
        assert_eq!(paths.profile(&text), owned((&["before the 2000|2000"], free)), "{text:?}");
        assert_eq!(paths.document(&text), ["before the 2000|Before|2000"], "{text:?}");
    }
    check(
        "en",
        &[
            (
                "after the 1500 SIT fees",
                (&["1500 SIT|Eq|1500 SIT"], "fees"),
                (&["1500 SIT|1500 SIT"], "fees"),
                &["1500|None|1500"],
            ),
            (
                "before the 2000 TOP\u{a0}BUDGET",
                (&["2000 TOP|Eq|2000 TOP"], "BUDGET"),
                (&["2000 TOP|2000 TOP"], "BUDGET"),
                &["2000|None|2000"],
            ),
            (
                "before the 2000 STD limit tomorrow",
                (&["2000 STD|Eq|2000 STD", "tomorrow|Range|2026-07-15"], "limit"),
                (&["2000 STD|2000 STD", "tomorrow|2026-07-15"], "limit"),
                &["2000|None|2000", "tomorrow|None|2026-07-15"],
            ),
        ],
    );
}

/// A noun tail that the query tokenizer keeps in one word token but the
/// grammar lexer cuts at still reads the same price as SEK (#4967).
#[test]
fn a_price_noun_with_a_glued_tail_keeps_the_paths_together() {
    let paths = Paths::new("en");
    for code in ["TOP", "STD", "SIT"] {
        for tail in
            ["limit's", "limit:value", "limit\u{2019}s", "limit·value", "limit\u{ad}value", "limit\u{200d}value"]
        {
            let text = format!("before the 2000 {code} {tail}");
            assert_eq!(
                paths.one_pass(&text),
                (vec![format!("2000 {code}|Eq|2000 {code}")], tail.to_owned()),
                "{text:?}"
            );
            assert_eq!(paths.profile(&text), (vec![format!("2000 {code}|2000 {code}")], tail.to_owned()), "{text:?}");
            assert_eq!(paths.document(&text), ["2000|None|2000"], "{text:?}");
        }
    }
    check(
        "en",
        &[
            (
                "before the 2000 TOP limit.",
                (&["2000 TOP|Eq|2000 TOP"], "limit"),
                (&["2000 TOP|2000 TOP"], "limit"),
                &["2000|None|2000"],
            ),
            (
                "before the 2000 TOP limit,",
                (&["2000 TOP|Eq|2000 TOP"], "limit"),
                (&["2000 TOP|2000 TOP"], "limit"),
                &["2000|None|2000"],
            ),
        ],
    );
}
