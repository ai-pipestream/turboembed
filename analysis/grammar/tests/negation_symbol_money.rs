//! A negation word before prefix money (`minus $5`, `menos €5`,
//! `min € 5 en een half`) negates the amount in the unit grammars
//! themselves, as it does before a number (`minus 5 dollars`). A
//! bare Dutch `min €5` is the minimum and signs nothing.

use turbo_grammar::{DUTCH_UNITS, ENGLISH_UNITS, Grammar, Output, Parser, SPANISH_UNITS, Value};

fn quantities(grammar: &'static dyn Grammar, text: &str) -> Vec<(String, f64)> {
    let mut parser = Parser::new(grammar);
    parser.parse(text);
    let mut matches = Vec::new();
    parser.select(text, Output::Quantity, &mut matches);
    matches
        .iter()
        .map(|m| {
            let Value::Quantity(q) = m.value else { panic!("{text}: {:?}", m.value) };
            (text[m.start as usize..m.end as usize].to_owned(), q.value().to_f64())
        })
        .collect()
}

fn whole(grammar: &'static dyn Grammar, cases: &[(&str, f64)]) {
    for &(text, amount) in cases {
        assert_eq!(quantities(grammar, text), [(text.to_owned(), amount)], "{text}");
    }
}

/// The quantities of `text`, skipping a unit that stands alone.
fn amounts(grammar: &'static dyn Grammar, text: &str) -> Vec<(String, f64)> {
    let mut parser = Parser::new(grammar);
    parser.parse(text);
    let mut matches = Vec::new();
    parser.select(text, Output::Quantity, &mut matches);
    matches
        .iter()
        .filter_map(|m| match m.value {
            Value::Quantity(q) => Some((text[m.start as usize..m.end as usize].to_owned(), q.value().to_f64())),
            _ => None,
        })
        .collect()
}

fn split(grammar: &'static dyn Grammar, cases: &[(&str, &[(&str, f64)])]) {
    for &(text, want) in cases {
        let want: Vec<(String, f64)> = want.iter().map(|&(s, a)| (s.to_owned(), a)).collect();
        assert_eq!(amounts(grammar, text), want, "{text}");
    }
}

#[test]
fn english_prefix_money_takes_a_negation_word() {
    whole(
        &ENGLISH_UNITS,
        &[
            ("minus $5", -5.0),
            ("minus $5 and a half", -5.5),
            ("negative $5", -5.0),
            ("minus USD 5", -5.0),
            ("minus $3.5m", -3_500_000.0),
            ("minus 5 dollars", -5.0),
            ("minus 5 dollars and a half", -5.5),
            ("$5", 5.0),
            ("5 dollars", 5.0),
        ],
    );
}

#[test]
fn spanish_prefix_money_takes_menos() {
    whole(
        &SPANISH_UNITS,
        &[
            ("menos €5", -5.0),
            ("menos €5 y medio", -5.5),
            ("menos 5 euros", -5.0),
            ("menos 5 euros y medio", -5.5),
            ("€5", 5.0),
            ("5 euros", 5.0),
        ],
    );
    // `al menos` opens no negation, as `b_neg_word` already refuses it.
    assert_eq!(quantities(&SPANISH_UNITS, "al menos €5"), [("€5".to_owned(), 5.0)], "al menos");
}

/// A half before a unit of its own stays with that unit, as after word
/// money: `minus $5 and a half dollars` is -5 dollars and a separate
/// half dollar, never -5.5 over the longer span.
#[test]
fn a_half_before_its_own_unit_splits_from_negated_prefix_money() {
    split(
        &ENGLISH_UNITS,
        &[
            ("minus $5 and a half dollars", &[("minus $5", -5.0), ("a half dollars", 0.5)]),
            ("negative $5 and a half dollars", &[("negative $5", -5.0), ("a half dollars", 0.5)]),
            ("minus 5 dollars and a half dollars", &[("minus 5 dollars", -5.0), ("a half dollars", 0.5)]),
            ("minus $5 and a half liter", &[("minus $5", -5.0), ("a half liter", 0.5)]),
            ("5 and a half liter", &[("5 and a half liter", 5.5)]),
            ("minus $5 and a half", &[("minus $5 and a half", -5.5)]),
        ],
    );
    split(
        &SPANISH_UNITS,
        &[
            ("menos €5 y medio litro", &[("menos €5", -5.0), ("medio litro", 0.5)]),
            ("menos 5 euros y medio litro", &[("menos 5 euros", -5.0), ("medio litro", 0.5)]),
            ("menos €5 y medio", &[("menos €5 y medio", -5.5)]),
        ],
    );
    split(
        &DUTCH_UNITS,
        &[
            ("min €5 en een half", &[("min €5 en een half", -5.5)]),
            ("min €5 één", &[("€5", 5.0)]),
            ("min 5 euro één", &[("5 euro", 5.0)]),
            ("negatief €5 één", &[("negatief €5", -5.0)]),
            ("€5 één", &[("€5 één", 5.01)]),
        ],
    );
}

/// A named minor unit after Dutch money a negation word opens goes
/// under that sign: `min €5 één cent` is -5.01, never an unsigned 5.01
/// with the `min` left over, nor -5 beside a cent of its own. The bare
/// `min €5 één` still leaves `één` free. Compounds and halved forms
/// without a negation word are untouched.
#[test]
fn dutch_explicit_minor_unit_does_not_unsigned_negated_money() {
    split(
        &DUTCH_UNITS,
        &[
            ("min €5 één cent", &[("min €5 één cent", -5.01)]),
            ("negatief €5 één cent", &[("negatief €5 één cent", -5.01)]),
            ("min €5 en 50 cent", &[("min €5 en 50 cent", -5.5)]),
            ("min 5 euro en 50 cent", &[("min 5 euro en 50 cent", -5.5)]),
            ("-5 euro en 50 cent", &[("-5 euro en 50 cent", -5.5)]),
            ("min €5 één", &[("€5", 5.0)]),
            ("min €5 en een half", &[("min €5 en een half", -5.5)]),
            ("min €5,50", &[("€5,50", 5.5)]),
            ("€5 één cent", &[("€5 één cent", 5.01)]),
            ("€5 en 50 cent", &[("€5 en 50 cent", 5.5)]),
        ],
    );
}

/// A half glued to a unit after prefix money is that unit's count, not
/// the money's: `menos €5 y medio-litro` keeps the negated `menos €5`
/// instead of spending its count on 5.5 liters, as the spaced form
/// `menos €5 y medio litro` already splits. Hyphen quantities without
/// prefix money before them are untouched.
#[test]
fn spanish_glued_half_unit_splits_from_negated_prefix_money() {
    split(
        &SPANISH_UNITS,
        &[
            ("menos €5 y medio-litro", &[("menos €5", -5.0)]),
            ("menos €5 y medio litro", &[("menos €5", -5.0), ("medio litro", 0.5)]),
            ("menos €5 y medio", &[("menos €5 y medio", -5.5)]),
            ("5 y medio-litros", &[("5 y medio-litros", 5.5)]),
            ("cinco y medio-litros", &[("cinco y medio-litros", 5.5)]),
        ],
    );
}

/// `no menos` (no less than) opens no negation, for symbol money or
/// word money, as `al menos` does not.
#[test]
fn spanish_no_menos_opens_no_negation() {
    split(
        &SPANISH_UNITS,
        &[
            ("no menos €5", &[("€5", 5.0)]),
            ("no menos 5 euros", &[("5 euros", 5.0)]),
            ("ni menos €5", &[("€5", 5.0)]),
            ("ni menos 5 euros", &[("5 euros", 5.0)]),
            ("menos €5", &[("menos €5", -5.0)]),
            ("menos 5 euros", &[("menos 5 euros", -5.0)]),
        ],
    );
}

/// A minor-unit or bare-hundredths reading after money a negation
/// word opens does not read the amount back unsigned, in English as
/// in Dutch. A named minor unit goes under the sign: `minus $5 one
/// cent` is -5.01 and `minus 5 dollars and 50 cents` -5.50, never an
/// unsigned amount nor -5 beside cents of their own. A bare hundredths
/// count stays out (`minus $5 and 50`), and so does a count that is
/// no minor part (`minus $5 and 150 cents`). Plain compounds without
/// a negation word still read whole.
#[test]
fn english_minor_and_hundredths_do_not_unsigned_negated_money() {
    split(
        &ENGLISH_UNITS,
        &[
            ("minus $5 one cent", &[("minus $5 one cent", -5.01)]),
            ("negative $5 one cent", &[("negative $5 one cent", -5.01)]),
            ("minus $5 and 50 cents", &[("minus $5 and 50 cents", -5.5)]),
            ("minus $5 and 50", &[("minus $5", -5.0)]),
            ("minus 5 dollars and 50 cents", &[("minus 5 dollars and 50 cents", -5.5)]),
            ("minus 5 pounds 20 pence", &[("minus 5 pounds 20 pence", -5.2)]),
            ("minus 0 dollars and 50 cents", &[("minus 0 dollars and 50 cents", -0.5)]),
            ("minus $5 and 150 cents", &[("minus $5", -5.0), ("150 cents", 150.0)]),
            ("-5 dollars and 50 cents", &[("-5 dollars and 50 cents", -5.5)]),
            ("minus $5 and a half", &[("minus $5 and a half", -5.5)]),
            ("$5 one cent", &[("$5 one cent", 5.01)]),
            ("$5 and 50 cents", &[("$5 and 50 cents", 5.5)]),
            ("$5 and 50", &[("$5 and 50", 5.5)]),
            ("5 dollars and 50 cents", &[("5 dollars and 50 cents", 5.5)]),
        ],
    );
}

/// The Spanish hundredths reading refuses the same unsigned readback
/// after an opening `menos`: `menos €5 con 50` keeps the signed
/// `menos €5`. A named minor unit goes under the sign (`menos $5 y 50
/// centavos` is -5.50). A `menos` that opens no negation (`al menos`,
/// `cuanto menos`) still compounds whole, and plain compounds are
/// untouched.
#[test]
fn spanish_hundredths_do_not_unsigned_negated_money() {
    split(
        &SPANISH_UNITS,
        &[
            ("menos €5 con 50", &[("menos €5", -5.0)]),
            ("menos $5 y 50 centavos", &[("menos $5 y 50 centavos", -5.5)]),
            ("menos €5 y 50 centimos", &[("menos €5 y 50 centimos", -5.5)]),
            ("menos 5 euros con 50 céntimos", &[("menos 5 euros con 50 céntimos", -5.5)]),
            ("cuanto menos $5 y 50 centavos", &[("$5 y 50 centavos", 5.5)]),
            ("cuando menos 5 euros", &[("5 euros", 5.0)]),
            ("-5 euros y 50 céntimos", &[("-5 euros y 50 céntimos", -5.5)]),
            ("menos 5 euros con 50", &[("menos 5 euros", -5.0)]),
            ("menos €5 50", &[("menos €5", -5.0)]),
            ("menos €5 y medio", &[("menos €5 y medio", -5.5)]),
            ("al menos $5 y 50 centavos", &[("$5 y 50 centavos", 5.5)]),
            ("$5 y 50 centavos", &[("$5 y 50 centavos", 5.5)]),
            ("€5 con 50", &[("€5 con 50", 5.5)]),
            ("€5 50", &[("€5 50", 5.5)]),
        ],
    );
}

/// A half glued to its unit after prefix money splits the same way as
/// the spaced half does, through the hyphen quantity rules: the
/// money's count is spent on the money, so `minus $5 and a
/// half-liter` is signed dollars and a separate half liter, never
/// 5.5 liters over the money's span. Hyphen quantities without
/// prefix money before them are untouched.
#[test]
fn glued_half_units_split_from_negated_prefix_money() {
    split(
        &ENGLISH_UNITS,
        &[
            ("minus $5 and a half-liter", &[("minus $5", -5.0), ("a half-liter", 0.5)]),
            ("minus $5 and a half-dollar", &[("minus $5", -5.0), ("a half-dollar", 0.5)]),
            ("$5 and a half-liter", &[("$5", 5.0), ("a half-liter", 0.5)]),
            ("5 and a half-liter", &[("5 and a half-liter", 5.5)]),
        ],
    );
    split(
        &DUTCH_UNITS,
        &[
            ("min €5 en een half-liter", &[("€5", 5.0), ("een half-liter", 0.5)]),
            ("€5 en een half-liter", &[("€5", 5.0), ("een half-liter", 0.5)]),
            ("5 en een half-liter", &[("5 en een half-liter", 5.5)]),
        ],
    );
}

/// Spanish subtraction keeps both amounts in the grammar: a unit
/// right after its own count closes that amount, so `10 euros menos 5
/// euros` is no `euros menos 5`. The clock minutes in `veinte €45`
/// are no amount either, as the digits twin `10 €45` already refuses.
#[test]
fn spanish_subtraction_and_clock_minutes_keep_their_amounts() {
    split(
        &SPANISH_UNITS,
        &[
            ("10 euros menos 5 euros", &[("10 euros", 10.0), ("menos 5 euros", -5.0)]),
            ("100 euros menos 20", &[("100 euros", 100.0)]),
            ("10€ menos 5€", &[("10€", 10.0), ("menos 5€", -5.0)]),
            ("10 EUR menos 5 EUR", &[("10 EUR", 10.0), ("menos 5 EUR", -5.0)]),
            ("100 dólares menos 20 dólares", &[("100 dólares", 100.0), ("menos 20 dólares", -20.0)]),
            ("veinte €45", &[("€45", 45.0)]),
            ("diez €45", &[("€45", 45.0)]),
            ("10 €45", &[("€45", 45.0)]),
            ("€5 50", &[("€5 50", 5.5)]),
            ("cinco euros", &[("cinco euros", 5.0)]),
            ("menos €5", &[("menos €5", -5.0)]),
        ],
    );
}

/// A tolerance or a negator before the negation word opens no
/// negation in the grammar, for symbol money and word money alike,
/// and Dutch `min` does not open one beside a maximum or after a
/// dash glued to digits.
#[test]
fn a_tolerance_negator_maximum_or_dash_opens_no_negation() {
    split(
        &ENGLISH_UNITS,
        &[
            ("plus or minus $5", &[("$5", 5.0)]),
            ("plus or minus 5 dollars", &[("5 dollars", 5.0)]),
            ("non negative $5", &[("$5", 5.0)]),
            ("non negative 5 dollars", &[("5 dollars", 5.0)]),
            ("not minus $5", &[("$5", 5.0)]),
            ("minus $5", &[("minus $5", -5.0)]),
            ("minus 5 dollars", &[("minus 5 dollars", -5.0)]),
            ("ten $ 2 and a half liters", &[("ten $", 10.0), ("2 and a half liters", 2.5)]),
            ("10 USD minus 5 USD", &[("10 USD", 10.0), ("minus 5 USD", -5.0)]),
            ("100 USD minus 20", &[("100 USD", 100.0)]),
        ],
    );
    split(
        &DUTCH_UNITS,
        &[
            ("min €20 max €50", &[("€20", 20.0), ("€50", 50.0)]),
            ("max €50, min €20", &[("€50", 50.0), ("€20", 20.0)]),
            ("min €20/max €50", &[("€20", 20.0), ("€50", 50.0)]),
            ("plus of min €5", &[("€5", 5.0)]),
            ("30-min €45", &[("€45", 45.0)]),
            ("30-min 45 euro", &[("45 euro", 45.0)]),
            ("min €5", &[("€5", 5.0)]),
            ("10 min 5 euro", &[("5 euro", 5.0)]),
            ("10 euro min 5 euro", &[("10 euro", 10.0), ("min 5 euro", -5.0)]),
            ("10 euro min €5", &[("10 euro", 10.0), ("min €5", -5.0)]),
            ("100 euro min 20", &[("100 euro", 100.0)]),
        ],
    );
}

#[test]
fn dutch_prefix_money_takes_min() {
    whole(&DUTCH_UNITS, &[("min € 5 en een half", -5.5), ("negatief €5", -5.0), ("€ 5", 5.0), ("5 euro", 5.0)]);
    // A bare `min` before either spelling is the minimum, no sign.
    split(
        &DUTCH_UNITS,
        &[
            ("min € 5", &[("€ 5", 5.0)]),
            ("min 5 euro", &[("5 euro", 5.0)]),
            ("min 5 euro en een half", &[("min 5 euro en een half", -5.5)]),
        ],
    );
}

/// Dutch `min` before a bare amount of prefix or word money signs
/// nothing in the grammar either: only a half of the amount itself
/// or a named minor unit carries its sign, as the issue rows read,
/// so no other trigger word can make a negative price of it.
#[test]
fn dutch_bare_min_money_is_no_negation_in_the_grammar() {
    split(
        &DUTCH_UNITS,
        &[
            ("min €5", &[("€5", 5.0)]),
            ("min € 5", &[("€ 5", 5.0)]),
            ("min €500 per maand", &[("€500 per maand", 500.0)]),
            ("min €5,50", &[("€5,50", 5.5)]),
            ("min €5 één", &[("€5", 5.0)]),
            ("min 5 euro", &[("5 euro", 5.0)]),
            ("min 5 euro één", &[("5 euro", 5.0)]),
            ("min 500 euro per maand", &[("500 euro per maand", 500.0)]),
            ("min €5 en een half uur", &[("€5", 5.0)]),
            ("min €5 en een half-liter", &[("€5", 5.0), ("een half-liter", 0.5)]),
            // The signed compounds and subtraction keep their sign.
            ("min €5 en een half", &[("min €5 en een half", -5.5)]),
            ("min €5 één cent", &[("min €5 één cent", -5.01)]),
            ("min €5 en 50 cent", &[("min €5 en 50 cent", -5.5)]),
            ("min 5 euro en een half", &[("min 5 euro en een half", -5.5)]),
            ("min 5 euro en 50 cent", &[("min 5 euro en 50 cent", -5.5)]),
            ("negatief €5", &[("negatief €5", -5.0)]),
            ("10 euro min 5 euro", &[("10 euro", 10.0), ("min 5 euro", -5.0)]),
            // The prefix spelling of that subtraction signs as the
            // word spelling does, whatever form the first amount
            // takes: a word or code after its count, a spelled
            // count, or a sign before a spelled count.
            ("10 euro min €5", &[("10 euro", 10.0), ("min €5", -5.0)]),
            ("10 euro min € 5", &[("10 euro", 10.0), ("min € 5", -5.0)]),
            ("10 euro min EUR 5", &[("10 euro", 10.0), ("min EUR 5", -5.0)]),
            ("10 euro min €5,50", &[("10 euro", 10.0), ("min €5,50", -5.5)]),
            ("10 EUR min €5", &[("10 EUR", 10.0), ("min €5", -5.0)]),
            ("tien euro min €5", &[("tien euro", 10.0), ("min €5", -5.0)]),
            ("€ tien min €5", &[("€ tien", 10.0), ("min €5", -5.0)]),
            ("10 dollar min $5", &[("10 dollar", 10.0), ("min $5", -5.0)]),
            // No first amount of money before `min`, no sign: a
            // quantity of another kind, a bare currency word, and
            // the minutes after the digits of a prefix amount.
            ("10 kg min €5", &[("10 kg", 10.0), ("€5", 5.0)]),
            ("euro min €5", &[("€5", 5.0)]),
            ("€10 min €5", &[("€10", 10.0), ("€5", 5.0)]),
            ("€10 min 5 euro", &[("€10", 10.0), ("5 euro", 5.0)]),
            ("min 5 kg", &[("min 5 kg", -5.0)]),
        ],
    );
}

/// A bound word right before Dutch `min` keeps its sign in the
/// grammar, and so does a temperature beside a maximum of another
/// kind. A maximum of the same kind still opens no negation.
#[test]
fn dutch_signed_quantities_keep_their_sign_beside_a_maximum_in_the_grammar() {
    split(
        &DUTCH_UNITS,
        &[
            ("max min 18 graden", &[("min 18 graden", -18.0)]),
            ("maximaal min 5 graden", &[("min 5 graden", -5.0)]),
            ("hoogstens min 5 graden", &[("min 5 graden", -5.0)]),
            ("minimaal min 5 graden", &[("min 5 graden", -5.0)]),
            ("maximaal 10 graden, minimaal min 5 graden", &[("10 graden", 10.0), ("min 5 graden", -5.0)]),
            ("min 18 graden max 3 maanden", &[("min 18 graden", -18.0), ("3 maanden", 3.0)]),
            ("min 18 graden", &[("min 18 graden", -18.0)]),
            ("min 5 graden max 10 graden", &[("5 graden", 5.0), ("10 graden", 10.0)]),
            ("min €20 max €50", &[("€20", 20.0), ("€50", 50.0)]),
        ],
    );
}

/// Every spelling of the English tolerance opens no negation in the
/// grammar, and a `not` before the negation word of a quantity or
/// word money keeps the signed reading main has. Only `non` drops
/// the sign there, and the symbol form after `not` is untouched.
#[test]
fn english_tolerances_and_not_in_the_grammar() {
    split(
        &ENGLISH_UNITS,
        &[
            ("plus/minus $5", &[("$5", 5.0)]),
            ("plus minus $5", &[("$5", 5.0)]),
            ("plus and minus $5", &[("$5", 5.0)]),
            ("plus or minus $5", &[("$5", 5.0)]),
            ("plus minus 5 dollars", &[("5 dollars", 5.0)]),
            ("plus/minus 5 dollars", &[("5 dollars", 5.0)]),
            ("plus and minus 5 dollars", &[("5 dollars", 5.0)]),
            ("plus minus 5 degrees", &[("5 degrees", 5.0)]),
            ("plus/minus 5 degrees", &[("5 degrees", 5.0)]),
            ("not minus 5 degrees", &[("minus 5 degrees", -5.0)]),
            ("not minus 5 dollars", &[("minus 5 dollars", -5.0)]),
            ("not negative 5 degrees", &[("negative 5 degrees", -5.0)]),
            ("non negative 5 degrees", &[("5 degrees", 5.0)]),
            ("non negative 5 dollars", &[("5 dollars", 5.0)]),
            ("not minus $5", &[("$5", 5.0)]),
            ("minus $5 and a half", &[("minus $5 and a half", -5.5)]),
            ("minus $5 one cent", &[("minus $5 one cent", -5.01)]),
        ],
    );
}

/// The count of Dutch prefix money before `min` is no count of
/// minutes, so a temperature after a price keeps its sign in the
/// grammar too, and beside money every word for an upper bound
/// opens no negation. The shorter Spanish spellings of about
/// negate nothing. Controls keep the subtraction and the sign.
#[test]
fn a_price_before_min_and_every_upper_bound_open_no_negation_in_the_grammar() {
    split(
        &DUTCH_UNITS,
        &[
            ("max €200 min 18 graden", &[("€200", 200.0), ("min 18 graden", -18.0)]),
            ("€200 min 18 graden", &[("€200", 200.0), ("min 18 graden", -18.0)]),
            ("max 200 euro min 18 graden", &[("200 euro", 200.0), ("min 18 graden", -18.0)]),
            ("tot 1500 euro min €800", &[("1500 euro", 1500.0), ("€800", 800.0)]),
            ("onder de 100 euro min €50", &[("100 euro", 100.0), ("€50", 50.0)]),
            ("max 100 euro min €50", &[("100 euro", 100.0), ("€50", 50.0)]),
            ("10 euro min €5", &[("10 euro", 10.0), ("min €5", -5.0)]),
        ],
    );
    split(
        &SPANISH_UNITS,
        &[
            ("más menos €5", &[("€5", 5.0)]),
            ("más/menos €5", &[("€5", 5.0)]),
            ("mas menos €5", &[("€5", 5.0)]),
            ("más y menos 5 euros", &[("5 euros", 5.0)]),
            ("más o menos €5", &[("€5", 5.0)]),
            ("menos €5", &[("menos €5", -5.0)]),
        ],
    );
}

/// A `min` that opens a new paragraph never inherits a subtraction
/// from an amount in the paragraph before it: it is the minimum
/// there, as a bare `min €5` is. Neither gap may cross the break,
/// between the amount and `min` or inside the amount itself, and a
/// skipped address separates the phrases the same way. In one
/// paragraph, on one line or across a single newline, the
/// subtraction still signs.
#[test]
fn a_paragraph_break_before_min_opens_no_subtraction_in_the_grammar() {
    split(
        &DUTCH_UNITS,
        &[
            ("10 euro\n\nmin €5 per maand", &[("10 euro", 10.0), ("€5 per maand", 5.0)]),
            ("10 euro\n\nmin 5 euro per maand", &[("10 euro", 10.0), ("5 euro per maand", 5.0)]),
            ("huur tot 1500 euro\n\nmin €800 per maand", &[("1500 euro", 1500.0), ("€800 per maand", 800.0)]),
            ("10 euro\r\n\r\nmin €5 per maand", &[("10 euro", 10.0), ("€5 per maand", 5.0)]),
            ("10 euro\n \nmin €5 per maand", &[("10 euro", 10.0), ("€5 per maand", 5.0)]),
            ("10 euro\u{2029}min €5 per maand", &[("10 euro", 10.0), ("€5 per maand", 5.0)]),
            ("10\n\neuro min €5 per maand", &[("10\n\neuro", 10.0), ("€5 per maand", 5.0)]),
            ("€\n\ntien min €5", &[("€\n\ntien", 10.0), ("€5", 5.0)]),
            ("10 euro https://x.example/a min €5 per maand", &[("10 euro", 10.0), ("€5 per maand", 5.0)]),
            // Controls: one paragraph keeps the subtraction.
            ("10 euro min €5 per maand", &[("10 euro", 10.0), ("min €5 per maand", -5.0)]),
            ("10 euro\nmin €5 per maand", &[("10 euro", 10.0), ("min €5 per maand", -5.0)]),
            ("10 euro min 5 euro per maand", &[("10 euro", 10.0), ("min 5 euro per maand", -5.0)]),
            ("€ tien min €5", &[("€ tien", 10.0), ("min €5", -5.0)]),
        ],
    );
}

/// The words before a negation word open or close its negation only
/// in the same paragraph: digits, a tolerance or a negator in the
/// paragraph before it are no context for the amount that opens a
/// new one, in Dutch, Spanish or English. In one paragraph they
/// still close it.
#[test]
fn a_word_before_a_paragraph_break_is_no_context_for_a_negation() {
    split(
        &DUTCH_UNITS,
        &[
            ("30\n\nmin 5 euro en een half", &[("min 5 euro en een half", -5.5)]),
            ("30\n\nmin 18 graden", &[("min 18 graden", -18.0)]),
            ("plus\n\nmin 18 graden", &[("min 18 graden", -18.0)]),
            ("plus of\n\nmin €5 en een half", &[("min €5 en een half", -5.5)]),
            ("30 min 5 euro en een half", &[("5 euro en een half", 5.5)]),
            ("30 min 18 graden", &[("18 graden", 18.0)]),
            ("plus of min €5 en een half", &[("€5 en een half", 5.5)]),
            // The `niet` of the upper bound `niet meer dan` counts
            // only in its own paragraph too.
            ("niet\n\nmeer dan 100 euro min €50", &[("100 euro", 100.0), ("min €50", -50.0)]),
            ("niet meer dan 100 euro min €50", &[("100 euro", 100.0), ("€50", 50.0)]),
            ("meer dan 100 euro min €50", &[("100 euro", 100.0), ("min €50", -50.0)]),
        ],
    );
    split(
        &SPANISH_UNITS,
        &[
            ("más\n\nmenos €5", &[("menos €5", -5.0)]),
            ("más o\n\nmenos €5", &[("menos €5", -5.0)]),
            ("más\n\no menos €5", &[("menos €5", -5.0)]),
            ("al\n\nmenos €5", &[("menos €5", -5.0)]),
            ("más menos €5", &[("€5", 5.0)]),
            ("más o menos €5", &[("€5", 5.0)]),
            ("al menos €5", &[("€5", 5.0)]),
        ],
    );
    split(
        &ENGLISH_UNITS,
        &[
            ("plus\n\nminus $5", &[("minus $5", -5.0)]),
            ("plus or\n\nminus $5", &[("minus $5", -5.0)]),
            ("plus\n\nor minus $5", &[("minus $5", -5.0)]),
            ("not\n\nminus $5", &[("minus $5", -5.0)]),
            ("non\n\nnegative $5", &[("negative $5", -5.0)]),
            ("plus minus $5", &[("$5", 5.0)]),
            ("plus or minus $5", &[("$5", 5.0)]),
            ("not minus $5", &[("$5", 5.0)]),
        ],
    );
}

/// Dutch reads the kind of an amount from its unit in every spelling
/// and currency: `gr` is a degree as `graden` is, and a maximum in
/// francs or guilders subtracts nothing from the price after `min`.
#[test]
fn dutch_every_degree_and_currency_tells_a_minimum_from_a_sign() {
    split(
        &DUTCH_UNITS,
        &[
            ("max €200 min 18 gr", &[("€200", 200.0), ("min 18 gr", -18.0)]),
            ("max CHF 200 min 18 gr", &[("CHF 200", 200.0), ("min 18 gr", -18.0)]),
            ("min 18 gr max 3 kg", &[("min 18 gr", -18.0), ("3 kg", 3.0)]),
            ("max 10 gr min 5 graden", &[("10 gr", 10.0), ("5 graden", 5.0)]),
            ("tot 200 CHF min CHF 50", &[("200 CHF", 200.0), ("CHF 50", 50.0)]),
            ("tot 1500 gulden min €800", &[("1500 gulden", 1500.0), ("€800", 800.0)]),
            ("tot 9 canadese dollar min CAD 5", &[("9 canadese dollar", 9.0), ("CAD 5", 5.0)]),
            // Controls: no bound word, or one of another kind.
            ("10 CHF min CHF 5", &[("10 CHF", 10.0), ("min CHF 5", -5.0)]),
            ("max 3 kg 10 euro min €5", &[("3 kg", 3.0), ("10 euro", 10.0), ("min €5", -5.0)]),
        ],
    );
}

#[test]
fn zero_with_a_negation_keeps_its_sign_until_the_minor_unit_is_known() {
    split(
        &ENGLISH_UNITS,
        &[
            ("minus $A0 2", &[("minus $A0", 0.0)]),
            ("minus $US0 50", &[("minus $US0", 0.0)]),
            ("minus $A0.00 2", &[("minus $A0.00", 0.0)]),
            ("negative $MX0 and 50", &[("negative $MX0", 0.0)]),
            ("minus $0 and 50", &[("minus $0", 0.0)]),
            ("minus $A0.00 and 50 cents", &[("minus $A0.00 and 50 cents", -0.5)]),
        ],
    );
}

#[test]
fn a_count_after_a_regional_dollar_price_does_not_invent_cents() {
    split(
        &ENGLISH_UNITS,
        &[
            ("$A1 23 and 50 cents", &[("$A1", 1.0), ("50 cents", 50.0)]),
            ("$US40 2 each", &[("$US40", 40.0)]),
            ("$A1 23 cents", &[("$A1 23 cents", 1.23)]),
            ("$A1 and 23", &[("$A1 and 23", 1.23)]),
        ],
    );
}
