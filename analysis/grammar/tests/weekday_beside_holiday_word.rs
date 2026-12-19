//! A weekday beside a word that could name a holiday with it keeps its
//! own reading when the two are not one name: across a dash with a space
//! on either side (`all good - friday works`) or across a paragraph break
//! (`viernes`, a blank line, `Negro: color`). A hyphen glued on both
//! sides (`good-friday`), a space and a single line break still make the
//! name. Read on Tuesday 2026-07-14.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

/// Each mention's text and TIMEX value.
fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<(String, String)> {
    let reference = DateTime::parse("2026-07-14T12:00:00").unwrap();
    let times = annotator.find(text, ViewId::SOURCE, Some(reference));
    assert_eq!(times.check(), Ok(()), "{text}");
    times.spans.iter().map(|(ix, span)| (text[span.range()].to_owned(), times.get(ix).timex.to_string())).collect()
}

fn check(annotator: &TimeAnnotator, rows: &[(&str, &[(&str, &str)])]) {
    let mut misses = Vec::new();
    for (text, want) in rows {
        let got = mentions(annotator, text);
        let want: Vec<(String, String)> = want.iter().map(|(s, t)| ((*s).to_owned(), (*t).to_owned())).collect();
        if got != want {
            misses.push(format!("{text:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

const FRIDAY: &[(&str, &str)] = &[("friday", "XXXX-WXX-5")];
const VIERNES: &[(&str, &str)] = &[("viernes", "XXXX-WXX-5")];

#[test]
fn an_english_weekday_after_a_spaced_dash_is_a_weekday() {
    check(
        &TimeAnnotator::english(),
        &[
            ("all good - friday works", FRIDAY),
            ("black - friday", FRIDAY),
            ("on good - friday we rest", FRIDAY),
            // A space on one side is enough.
            ("good -friday", FRIDAY),
            ("good- friday", FRIDAY),
            // A hyphen with no word before it names nothing.
            ("-friday", FRIDAY),
            ("good - friday 10 july", &[("friday 10 july", "XXXX-07-10")]),
            ("black -friday 10 july", &[("friday 10 july", "XXXX-07-10")]),
            ("black- friday 10 july", &[("friday 10 july", "XXXX-07-10")]),
            ("screen went black - friday 10 july we fixed it", &[("friday 10 july", "XXXX-07-10")]),
        ],
    );
}

#[test]
fn an_english_weekday_in_the_next_paragraph_is_a_weekday() {
    check(
        &TimeAnnotator::english(),
        &[
            ("black\n\nfriday 10 july 2026", &[("friday 10 july 2026", "2026-07-10")]),
            ("the mood was good\n\nFriday 10 July 2026: meeting", &[("Friday 10 July 2026", "2026-07-10")]),
            ("good\r\n\r\nfriday", FRIDAY),
            ("good\u{2029}friday", FRIDAY),
        ],
    );
}

#[test]
fn a_spanish_weekday_before_a_spaced_dash_is_a_weekday() {
    check(
        &TimeAnnotator::spanish(),
        &[
            ("viernes - negro", VIERNES),
            ("el viernes - santo remedio", VIERNES),
            ("nos vemos el viernes - negro sobre blanco", VIERNES),
            // A space on one side is enough.
            ("viernes -negro", VIERNES),
            ("viernes- negro", VIERNES),
            // A hyphen with no word after it names nothing.
            ("viernes-", VIERNES),
            ("pr\u{f3}ximo viernes - negro", &[("pr\u{f3}ximo viernes", "2026-07-24")]),
        ],
    );
}

#[test]
fn a_spanish_weekday_before_a_paragraph_break_is_a_weekday() {
    check(
        &TimeAnnotator::spanish(),
        &[
            ("viernes\n\nnegro", VIERNES),
            ("viernes\u{2029}santo", VIERNES),
            ("de lunes a viernes\n\nNegro: color", &[("de lunes a viernes", "(2026-07-13,2026-07-17,P4D)")]),
        ],
    );
}

/// The names the guard is for keep their reading: no weekday of its own
/// inside a glued hyphen, and one holiday across a space or a line break.
#[test]
fn a_glued_hyphen_a_space_and_a_line_break_still_make_the_name() {
    check(
        &TimeAnnotator::english(),
        &[
            ("good-friday", &[]),
            ("black-friday", &[]),
            ("good-friday 2027", &[("2027", "2027")]),
            ("good friday service", &[("good friday", "XXXX-04-03")]),
            ("black friday deals", &[("black friday", "XXXX-11-28")]),
            ("black\nfriday sale", &[("black\nfriday", "XXXX-11-28")]),
            // The weekday does not leave the name for the words after it.
            ("black friday at 9am", &[("black friday", "XXXX-11-28"), ("9am", "T09")]),
            ("good friday 10 april 2026", &[("good friday", "XXXX-04-03"), ("10 april 2026", "2026-04-10")]),
            ("good\nfriday 10 april 2026", &[("good\nfriday", "XXXX-04-03"), ("10 april 2026", "2026-04-10")]),
        ],
    );
    check(
        &TimeAnnotator::spanish(),
        &[
            ("viernes-negro", &[]),
            ("el viernes-santo", &[]),
            ("viernes santo", &[("viernes santo", "XXXX-04-03")]),
            ("viernes negro", &[("viernes negro", "XXXX-11-28")]),
            ("viernes\nsanto", &[("viernes\nsanto", "XXXX-04-03")]),
            // The weekday does not leave the name for the words before it.
            ("el pr\u{f3}ximo viernes negro", &[("pr\u{f3}ximo viernes negro", "2026-11-27")]),
            ("pr\u{f3}ximo viernes santo", &[("pr\u{f3}ximo viernes santo", "2027-03-26")]),
            ("pr\u{f3}ximo viernes\nsanto", &[("pr\u{f3}ximo viernes\nsanto", "2027-03-26")]),
            // Nor for a clock that would take the weekday alone.
            ("a las 9 del viernes santo", &[("9", "T09"), ("viernes santo", "XXXX-04-03")]),
        ],
    );
}

/// The other dashes and the other weekday holidays follow the same rule.
#[test]
fn other_dashes_and_other_weekday_holidays_follow_the_rule() {
    check(
        &TimeAnnotator::english(),
        &[
            ("good \u{2013} friday", FRIDAY),
            ("good\u{2013} friday", FRIDAY),
            ("good \u{2013}friday", FRIDAY),
            ("all good \u{2014} friday works", FRIDAY),
            ("black \u{2013} friday 10 july", &[("friday 10 july", "XXXX-07-10")]),
            ("ash - wednesday", &[("wednesday", "XXXX-WXX-3")]),
            ("ash\n\nWednesday 15 July", &[("Wednesday 15 July", "XXXX-07-15")]),
            ("cyber - monday", &[("monday", "XXXX-WXX-1")]),
            ("palm\n\nSunday", &[("Sunday", "XXXX-WXX-7")]),
            // Glued, each dash still makes the name.
            ("good\u{2013}friday", &[]),
            ("good\u{2014}friday", &[]),
            ("good\u{2010}friday", &[]),
            ("ash-wednesday", &[]),
            ("cyber monday", &[("cyber monday", "XXXX-12-01")]),
        ],
    );
    check(
        &TimeAnnotator::spanish(),
        &[
            ("viernes \u{2013} santo", VIERNES),
            ("viernes\u{2013} negro", VIERNES),
            ("viernes \u{2013}negro", VIERNES),
            ("viernes \u{2014} negro", VIERNES),
            ("pr\u{f3}ximo viernes \u{2013} negro", &[("pr\u{f3}ximo viernes", "2026-07-24")]),
            ("viernes\u{2013}santo", &[]),
            ("viernes\u{2014}negro", &[]),
        ],
    );
}

/// `semana santa` is one name on the same terms: a spaced dash or a
/// paragraph break leaves the week before `santa` its own reading.
#[test]
fn a_spanish_week_beside_santa_keeps_its_week_across_a_gap() {
    const THIS_WEEK: &[(&str, &str)] = &[("esta semana", "2026-W29")];
    check(
        &TimeAnnotator::spanish(),
        &[
            ("esta semana - santa cruz", THIS_WEEK),
            ("esta semana -santa", THIS_WEEK),
            ("esta semana- santa", THIS_WEEK),
            ("esta semana\n\nSanta Cruz de Tenerife", THIS_WEEK),
            ("esta semana\u{2029}santa", THIS_WEEK),
            ("la pr\u{f3}xima semana \u{2013} santa paciencia", &[("la pr\u{f3}xima semana", "2026-W30")]),
            // Glued or spaced, the name still stands.
            ("esta semana-santa", &[]),
            ("esta semana santa", &[("semana santa", "(2027-03-21,2027-03-29,P8D)")]),
            ("semana\nsanta", &[("semana\nsanta", "(2027-03-21,2027-03-29,P8D)")]),
        ],
    );
}

/// The Dutch names follow the rule: `goede`, `witte` and `stille` make a
/// holiday with the weekday only across a space inside a paragraph or a
/// hyphen glued on both sides.
#[test]
fn a_dutch_weekday_beside_a_holiday_word_keeps_its_day_across_a_gap() {
    const VRIJDAG: &[(&str, &str)] = &[("vrijdag", "XXXX-WXX-5")];
    check(
        &TimeAnnotator::dutch(),
        &[
            ("goede - vrijdag", VRIJDAG),
            ("goede -vrijdag", VRIJDAG),
            ("goede- vrijdag", VRIJDAG),
            ("goede\u{2029}vrijdag", VRIJDAG),
            ("-vrijdag", VRIJDAG),
            ("alles goede - vrijdag 10 juli zien we elkaar", &[("vrijdag 10 juli", "XXXX-07-10")]),
            ("goede\n\nvrijdag 10 juli 2026", &[("vrijdag 10 juli 2026", "2026-07-10")]),
            ("witte - donderdag", &[("donderdag", "XXXX-WXX-4")]),
            ("de witte\n\nDonderdag 16 juli", &[("Donderdag 16 juli", "XXXX-07-16")]),
            ("stille - zaterdag", &[("zaterdag", "XXXX-WXX-6")]),
            ("goede \u{2013} vrijdag", VRIJDAG),
            ("witte \u{2014} donderdag", &[("donderdag", "XXXX-WXX-4")]),
            // Glued or spaced, the name still stands.
            ("goede-vrijdag", &[]),
            ("goede\u{2010}vrijdag", &[]),
            ("goede\u{2013}vrijdag", &[]),
            ("witte\u{2013}donderdag", &[]),
            ("stille\u{2014}zaterdag", &[]),
            ("goede vrijdag om 9 uur", &[("goede vrijdag", "XXXX-04-03"), ("9 uur", "T09")]),
            ("witte\ndonderdag", &[("witte\ndonderdag", "XXXX-04-02")]),
        ],
    );
}

/// A Spanish name of several words is one name only when every word of
/// it stands in the weekday's paragraph or joins across glued dashes.
#[test]
fn a_spanish_weekday_keeps_its_day_when_the_name_breaks_off_at_a_paragraph() {
    check(
        &TimeAnnotator::spanish(),
        &[
            ("el martes de\n\nCarnaval en R\u{ed}o", &[("martes", "XXXX-WXX-2")]),
            ("el domingo de\n\nRamos Mej\u{ed}a", &[("domingo", "XXXX-WXX-7")]),
            ("martes\n\nde carnaval", &[("martes", "XXXX-WXX-2")]),
            ("martes-de - carnaval", &[("martes", "XXXX-WXX-2")]),
            ("martes - de-carnaval", &[("martes", "XXXX-WXX-2")]),
            // In one paragraph or glued dashes the name still stands.
            ("martes-de-carnaval", &[]),
            ("domingo-de-ramos", &[]),
            ("mi\u{e9}rcoles\u{2013}de\u{2013}ceniza", &[]),
            ("el pr\u{f3}ximo martes de carnaval", &[("pr\u{f3}ximo martes de carnaval", "2027-02-09")]),
            ("martes de\ncarnaval", &[("martes de\ncarnaval", "XXXX-02-17")]),
        ],
    );
}
