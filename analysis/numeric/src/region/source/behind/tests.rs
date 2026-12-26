//! What the words behind an amount of made-up texts say of its currency.

use super::super::tests::marks;

/// Words that say another money than a dollar do so whether they are read or
/// not.
#[test]
fn the_words_behind_an_amount_say_its_currency() {
    for (words, want) in [
        ("in USD", "USD"),
        ("(in USD)", "USD"),
        ("[USD]", "USD"),
        ("[in US dollars]", "USD"),
        ("us dollars", "USD"),
        ("canadian dollars", "CAD"),
        ("in US currency", "USD"),
        ("in Canadian funding", "$"),
        ("US currency", "USD?"),
        ("MXN", "MXN"),
        ("pesos", "pesos"),
        ("in pesos", "pesos"),
        ("Pesos", "pesos"),
        ("Mexican pesos", "MXN"),
        ("Argentine pesos", "ARS"),
        ("Argentinian pesos", "ARS"),
        ("Chilean pesos", "CLP"),
        ("Colombian pesos", "COP"),
        ("Cuban pesos", "CUP"),
        ("Uruguayan pesos", "UYU"),
        ("Mexican hats", "$"),
        ("Philippine pesos", "other"),
        ("euros", "other"),
        ("euro", "other"),
        ("euro a day", "other"),
        ("euro zone map", "$"),
        ("Euro 2012 shirt", "$"),
        ("Million Dollars", "$"),
        ("pounds", "other"),
        ("British pounds", "other"),
        ("yen", "other"),
        ("Martian dollars", "other"),
        ("West Martian-dollars", "other"),
        ("in Martian currency", "other"),
        ("Martian currency", "$"),
        ("in local currency", "$"),
        ("old dollars", "$"),
        ("Win Some More Big dollars", "$"),
        ("ALL DAY", "$"),
        ("European hats", "$"),
        ("US and $30 Canadian", "USD"),
        ("US and C$30", "USD"),
        ("US plus 30 cents", "USD"),
        ("American and Canadian hats", "USD?"),
        ("US and DISC$", "USD?"),
        ("dollars US", "USD"),
        ("dollars (Canadian)", "CAD"),
        ("usd", "USD"),
        ("Aud a day", "AUD"),
        ("nzd (used)", "NZD"),
        ("cad!", "CAD"),
        ("NZ dollars", "NZD"),
        ("HK dollars", "HKD"),
        ("AU dollars", "AUD"),
        ("PHP", "other"),
        ("KRW a day", "other"),
        ("CHF or $30", "other"),
    ] {
        assert_eq!(marks(&format!("It cost $20 {words}."))[0], want, "{words}");
    }
    assert_eq!(marks("It cost \u{A3}5 British pounds, \u{A3}5 pounds and \u{A3}5 pesos."), ["GBP", "\u{A3}", "other"]);
    assert_eq!(marks("\u{A5}5 yen, \u{A5}5 yuan, \u{A5}5 renminbi and \u{A3}5 yen"), ["JPY", "CNY", "CNY", "other"]);
    assert_eq!(marks("\u{A5}5 Japanese yen, \u{A5}5 Chinese yuan, \u{A5}5 Chinese renminbi"), ["JPY", "CNY", "CNY"]);
    assert_eq!(marks("\u{A3}5 Egyptian pounds and \u{A5}5 Korean yen"), ["EGP", "other"]);
    // The code in front goes before the words behind.
    assert_eq!(marks("It cost AUD $50 US."), ["AUD"]);
}

/// The words that go on with a sentence behind a currency. The list is written
/// here again, as the words of an ordinary text.
#[test]
fn the_common_words_can_follow_a_currency() {
    let words = "a about after again all an and-so annually apiece as at because before below by can could during each \
                 every except for from had has he if in including into is it its just last less may monthly more \
                 next no not now of off on once only or-so our out over per she since so some than that the their \
                 then there these they this through to today tomorrow under until up was we weekly were what when \
                 which while who will with within without worth would yesterday you \
                 Monday Tuesday Wednesday Thursday Friday Saturday Sunday The In It Last";
    for word in words.split_whitespace().filter(|word| !word.contains('-')) {
        for name in ["US", "U.S.", "USD", "CDN"] {
            let want = if name == "CDN" { "CAD" } else { "USD" };
            assert_eq!(marks(&format!("He gets $5 million {name} {word} it.")), [want], "{name} {word}");
        }
    }
}

/// A currency before the word of a thing can be the first word of it, and
/// `in` needs the end of the phrase.
#[test]
fn a_currency_before_another_word_is_not_sure() {
    for (text, want) in [
        ("It has $5 million US players.", "USD?"),
        ("It has $5 million Canadian players.", "CAD?"),
        ("It is a $4,000 CAD workstation.", "CAD?"),
        ("He put $2 million in CAD software.", "CAD?"),
        ("He put $2 million in CAD for it.", "CAD?"),
        ("He put $2 million in CAD, he said.", "CAD"),
        ("He put $3 billion in US money-market funds.", "USD?"),
        ("He put $20 million in Hong Kong funds.", "HKD?"),
        ("He put $5 billion in Australian currency bonds.", "AUD?"),
        ("He put $5 billion in Australian currency.", "AUD"),
        ("He has $2 million in US dollars and euros.", "USD?"),
        ("He has $2 million in US dollars and a hat.", "USD?"),
        ("He has $2 million in US dollars for it.", "USD"),
        ("He has $20 US dollars and a hat.", "USD"),
        ("It is a $20 US in-house test.", "USD?"),
        ("It costs $20 US & up.", "USD?"),
        ("It costs $20 NZ, he said.", "NZD?"),
        ("It costs $20 Aussie.", "AUD?"),
        ("It costs $20 NZ made.", "$"),
        // The people and the things of a country.
        ("The $15 million Canadian was sold.", "CAD?"),
        ("He is her $15 million American.", "USD?"),
        ("It is a $20 American or Canadian hat.", "$"),
        ("It is a $20 US.", "USD"),
        // Words in capitals that are codes.
        ("LUNCH: $5 CUP OF SOUP", "$"),
        ("LUNCH: $5 CUP", "CUP?"),
        ("a $20 COP car", "$"),
        ("a $20 PHP script", "$"),
        ("It costs $20 COP.", "COP"),
        // A line ends the phrase, and a small letter goes on with it.
        ("Hat: $20 US\nScarf: none", "USD"),
        ("Hat: $20 US\r\nScarf: none", "USD"),
        ("Hat: $20 US\nplayers", "USD?"),
        ("Hat: $20 US\nfor one", "USD"),
        // The end of a range without a sign.
        ("It costs $20-30 US.", "USD"),
        ("It costs $20\u{2013}30 million Canadian.", "CAD"),
        ("It costs $20-US 30.", "$"),
    ] {
        assert_eq!(marks(text), [want], "{text}");
    }
}
