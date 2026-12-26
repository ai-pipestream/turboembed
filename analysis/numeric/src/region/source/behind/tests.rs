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
        ("cad!", "CAD?"),
        ("cad (used)", "CAD?"),
        ("cad a day", "$"),
        ("cad program", "$"),
        ("cad dollars", "CAD"),
        ("Cad dollars", "CAD"),
        ("USD dollars", "USD"),
        ("USD Dollars", "USD"),
        ("MXN pesos", "MXN"),
        ("MXN dollars", "MXN?"),
        ("CAD pesos", "CAD?"),
        ("RMB", "$"),
        ("NZ dollars", "NZD"),
        ("HK dollars", "HKD"),
        ("AU dollars", "AUD"),
        ("PHP", "other"),
        ("KRW a day", "other"),
        // A unit, and another amount.
        ("USD/year", "USD"),
        ("US/kg", "USD"),
        ("U.S./hour", "USD"),
        ("US/C$26", "USD"),
        ("EUR/year", "other"),
        ("CHF or $30", "other"),
    ] {
        assert_eq!(marks(&format!("It cost $20 {words}."))[0], want, "{words}");
    }
    assert_eq!(marks("It cost \u{A3}5 British pounds, \u{A3}5 pounds and \u{A3}5 pesos."), ["GBP", "\u{A3}", "other"]);
    assert_eq!(marks("\u{A5}5 yen, \u{A5}5 yuan, \u{A5}5 renminbi and \u{A3}5 yen"), ["JPY", "CNY", "CNY", "other"]);
    assert_eq!(marks("\u{A5}5 Japanese yen, \u{A5}5 Chinese yuan, \u{A5}5 Chinese renminbi"), ["JPY", "CNY", "CNY"]);
    assert_eq!(marks("It cost \u{A5}500 RMB."), ["CNY"]);
    assert_eq!(marks("\u{A3}5 Egyptian pounds and \u{A5}5 Korean yen"), ["EGP", "other"]);
    assert_eq!(marks("It cost \u{A3}5 EGP dollars."), ["other"]);
    // The code in front goes before the words behind.
    assert_eq!(marks("It cost AUD $50 US."), ["AUD"]);
}

/// Each price of a list.
#[test]
fn a_code_ends_a_line_of_a_list() {
    let list = |code: &str| marks(&format!("Adults $20 {code}\nChildren $10 {code}\nSeniors $15 {code}"));
    for (code, want) in [("US", "USD"), ("U.S.", "USD"), ("CAD", "CAD"), ("cad", "CAD?")] {
        assert_eq!(list(code), [want; 3], "{code}");
    }
    assert_eq!(marks("Rent: $900 USD\nFood: $300"), ["USD", "$"]);
    // A name of the people, and an amount that starts with its sign.
    assert_eq!(marks("Hat $20 Canadian\nScarf $10 Canadian"), ["CAD?", "CAD"]);
    assert_eq!(marks("Hat $50 USD\n$60 USD"), ["$", "USD"]);
    assert_eq!(marks("Hat $20 USD/CAD $26"), ["USD", "CAD"]);
    // The code before a number is read with it, too.
    assert_eq!(marks("Hat $50 USD\n2 for one"), ["USD", "USD"]);
    assert_eq!(marks("Hat $50 USD 2 for one"), ["$", "USD"]);
}

/// The words that go on with a sentence behind a currency. The list is written
/// here again, as the words of an ordinary text.
#[test]
fn the_common_words_can_follow_a_currency() {
    let words = "a about above after again against ago all already also although an annually any apiece are \
                 around as at because before below between both by can compared could daily despite did does down \
                 due during each earlier either even every except excluding for from had has have he her here his \
                 how if in including into is it its just last later less may might monthly more must my no nor \
                 not now of on once only our out per rather she should since so some still such than that the \
                 their then there these they this those though through to today tomorrow tonight too under unless \
                 until up upon was we weekly were what when where whether which while who whose will with within \
                 without worth would yearly yesterday you";
    let days = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday FRIDAY I";
    assert_eq!(words.split_whitespace().count(), super::FOLLOWING.len());
    for (word, name) in
        words.split_whitespace().chain(days.split_whitespace()).zip(["US", "U.S.", "USD"].into_iter().cycle())
    {
        assert_eq!(marks(&format!("He gets $5 million {name} {word} it.")), ["USD"], "{name} {word}");
    }
    // Those of a thing, and all others with a capital.
    for word in "next over off back i players Weekly Today The In It Last Friday-night".split_whitespace() {
        assert_eq!(marks(&format!("He gets $5 million US {word} it.")), ["USD?"], "{word}");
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
        // The names of things.
        ("It is the $9 US Weekly magazine.", "USD?"),
        ("It is a $9 US next generation jet.", "USD?"),
        ("He bought a $4,000 cad/cam system.", "$"),
        ("He bought a $4,000 CAD/CAM system.", "CAD?"),
        ("He bought a $4,000 CAD-based system.", "CAD?"),
        ("He made a $5 million US/UK film.", "USD?"),
        ("He made a $5 million US\u{2013}Canadian film.", "USD?"),
        ("He made a $5 million US-UK film.", "$"),
        ("It costs $20 US - or less.", "USD"),
        ("It costs $20 US / or less.", "USD"),
        // A line break is a space, and an empty line ends the phrase.
        ("He paid $5 Australian\nShiraz is cheap.", "AUD?"),
        ("Hat: $20 CDN players", "CAD?"),
        ("Hat: $20 US\r\nScarf: none", "USD"),
        ("Hat: $20 U.S.\nScarf: none", "USD"),
        ("Hat: $20 USD\nScarf: none", "USD"),
        ("Hat: $20 usd\nScarf: none", "USD"),
        ("Hat: $20 CDN\nScarf: none", "CAD"),
        ("Hat: $20 US\n2 for one", "USD"),
        ("Hat: $20 Canadian\n2 for one", "CAD?"),
        ("Hat: $20 USD\nplayers", "USD?"),
        // A sentence behind `U.S.`
        ("It paid $38 million U.S. The firm is big.", "USD"),
        ("It paid $38 million U.S. Treasury money.", "USD?"),
        ("It paid $38 million US The firm.", "USD?"),
        ("Hat: $20 US\n\nScarf: none", "USD"),
        ("Hat: $20 US\r\n\r\nScarf: none", "USD"),
        ("Hat: $20 US\n", "USD"),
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
