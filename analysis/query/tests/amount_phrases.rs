//! The words around an amount of money or a measured quantity: ranges
//! (#5032), bounds behind the amount (#5033), rough amounts (#5034) and
//! bounds before it (#5050). Spans are UTF-8 bytes of the query.

use turbo_query::{
    Currency, Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload, StructuredFilterPlan,
};

use QueryComparisonOp::{Eq, Gt, Gte, Lt, Lte, Range};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// `~` before a rough amount, the lower or only end with its currency or
/// unit and its rate, and the upper end after `..`.
fn value(filter: &StructuredFilterPlan) -> String {
    let (one, upper, rough) = match &filter.payload {
        StructuredFilterPayload::Money { raw, upper, approximate, .. } => {
            let text = |m: &turbo_query::MoneyFilter| {
                let per = m.per.as_deref().map(|p| format!("/{p}")).unwrap_or_default();
                format!("{} {}{per}", m.decimal_text, m.currency.as_str())
            };
            (text(raw), upper.as_ref().map(|u| text(&u.raw)), *approximate)
        }
        StructuredFilterPayload::Quantity { raw, upper, approximate, .. } => {
            let text = |q: &turbo_query::QuantityFilter| format!("{} {}", q.decimal_text, q.unit);
            (text(raw), upper.as_ref().map(|u| text(&u.raw)), *approximate)
        }
        other => (format!("{other:?}").split(['(', ' ']).next().unwrap().to_owned(), None, false),
    };
    let upper = upper.map(|u| format!("..{u}")).unwrap_or_default();
    format!("{}{one}{upper}", if rough { "~" } else { "" })
}

/// A query, the surface of each of its filters with its comparison and
/// [`value`], and the free text left over.
type Case<'a> = (&'a str, &'a str, &'a [(&'a str, QueryComparisonOp, &'a str)], &'a str);

/// Checks every row before it fails.
fn check(cases: &[Case<'_>]) {
    let mut analyzers: Vec<(&str, OnePassQueryAnalyzer)> = Vec::new();
    let mut wrong = Vec::new();
    for &(lang, query, want, free) in cases {
        if !analyzers.iter().any(|(l, _)| *l == lang) {
            analyzers.push((lang, analyzer(lang)));
        }
        let plan = analyzers.iter().find(|(l, _)| *l == lang).unwrap().1.analyze(query).unwrap();
        let values: Vec<String> = plan.filters.iter().map(value).collect();
        let got: Vec<_> = plan
            .filters
            .iter()
            .zip(&values)
            .map(|(f, v)| {
                assert_eq!(f.surface, query[f.span.range()], "{query}");
                assert!(f.span.start <= f.value_span.start && f.value_span.end <= f.span.end, "{query}");
                (f.surface.as_str(), f.comparison, v.as_str())
            })
            .collect();
        if got != want || plan.free_text != free {
            wrong.push(format!("{lang} {query:?}\n  got:  {got:?} {:?}\n  want: {want:?} {free:?}", plan.free_text));
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// The rows of #5032, each with the span it names.
#[test]
fn two_ends_of_one_kind_are_one_range() {
    let usd = "5000 USD..7000 USD";
    let kg = "10 kg..25 kg";
    check(&[
        ("en", "laptops between $5000 and $7000", &[("between $5000 and $7000", Range, usd)], "laptops"),
        ("en", "laptops from $5000 to $7000", &[("from $5000 to $7000", Range, usd)], "laptops"),
        ("en", "laptops $5000 to $7000", &[("$5000 to $7000", Range, usd)], "laptops"),
        ("en", "laptops $5000-$7000", &[("$5000-$7000", Range, usd)], "laptops"),
        ("en", "laptops $5000 - $7000", &[("$5000 - $7000", Range, usd)], "laptops"),
        ("en", "laptops $5k-$7k", &[("$5k-$7k", Range, usd)], "laptops"),
        ("en", "laptops $5000-7000", &[("$5000-7000", Range, usd)], "laptops"),
        ("en", "laptops 5000 to 7000 dollars", &[("5000 to 7000 dollars", Range, usd)], "laptops"),
        ("en", "parcels between 10 kg and 25 kg", &[("between 10 kg and 25 kg", Range, kg)], "parcels"),
        ("en", "parcels between 10 and 25 kg", &[("between 10 and 25 kg", Range, kg)], "parcels"),
        ("en", "parcels 10-25 kg", &[("10-25 kg", Range, kg)], "parcels"),
        ("en", "discounts between 5% and 10%", &[("between 5% and 10%", Range, "5 %..10 %")], "discounts"),
        ("en", "laptops entre $5000 y $7000", &[("entre $5000 y $7000", Range, usd)], "laptops"),
        ("es", "portátiles de 500 a 700 euros", &[("de 500 a 700 euros", Range, "500 EUR..700 EUR")], "portátiles"),
        ("nl", "pakketten tussen 10 kg en 25 kg", &[("tussen 10 kg en 25 kg", Range, kg)], "pakketten"),
        ("nl", "pakketten van 10 tot 25 kg", &[("van 10 tot 25 kg", Range, kg)], "pakketten"),
    ]);
    let plan = analyzer("en").analyze("parcels between 10 and 25 kg").unwrap();
    let f = &plan.filters[0];
    assert_eq!((f.span.start, f.span.end, f.value_span.start, f.value_span.end), (8, 28, 16, 28));
}

/// Other ways to write the two ends.
#[test]
fn an_end_with_no_unit_takes_the_other_ends() {
    #[rustfmt::skip]
    check(&[
        ("en", "5-10 euros", &[("5-10 euros", Range, "5 EUR..10 EUR")], ""),
        ("en", "10–25 kg", &[("10–25 kg", Range, "10 kg..25 kg")], ""),
        ("en", "5-10%", &[("5-10%", Range, "5 %..10 %")], ""),
        ("en", "between 5 and 10 percent", &[("between 5 and 10 percent", Range, "5 %..10 %")], ""),
        ("en", "$5000 to 7000", &[("$5000 to 7000", Range, "5000 USD..7000 USD")], ""),
        ("en", "between $5000 & $7000", &[("between $5000 & $7000", Range, "5000 USD..7000 USD")], ""),
        ("en", "from $5000 up to $7000", &[("from $5000 up to $7000", Range, "5000 USD..7000 USD")], ""),
        ("en", "USD 5000-7000", &[("USD 5000-7000", Range, "5000 USD..7000 USD")], ""),
        ("en", "five to ten dollars", &[("five to ten dollars", Range, "5 USD..10 USD")], ""),
        ("en", "between ten and twenty kg", &[("between ten and twenty kg", Range, "10 kg..20 kg")], ""),
        ("en", "1½ to 3 kg", &[("1½ to 3 kg", Range, "1.5 kg..3 kg")], ""),
        ("en", "between 2 and 3½ kg", &[("between 2 and 3½ kg", Range, "2 kg..3.5 kg")], ""),
        ("en", "between 1 000 and 2 000 kg", &[("between 1 000 and 2 000 kg", Range, "1000 kg..2000 kg")], ""),
        ("en", "between -5% and 10%", &[("between -5% and 10%", Range, "-5 %..10 %")], ""),
        ("en", "-10 to 25 °C", &[("-10 to 25 °C", Range, "-10 °C..25 °C")], ""),
        ("nl", "vanaf 10 kg tot 25 kg", &[("vanaf 10 kg tot 25 kg", Range, "10 kg..25 kg")], ""),
        // Decimal marks are read as the query's language writes them.
        ("en", "1,000-2,500 kg", &[("1,000-2,500 kg", Range, "1000 kg..2500 kg")], ""),
        ("es", "entre 1.500 y 2.500 euros", &[("entre 1.500 y 2.500 euros", Range, "1500 EUR..2500 EUR")], ""),
        // The scale word and the scale letter count for both ends.
        ("en", "10 to 25 million dollars", &[("10 to 25 million dollars", Range, "10000000 USD..25000000 USD")], ""),
        ("en", "$5-7k", &[("$5-7k", Range, "5000 USD..7000 USD")], ""),
        ("en", "$5-7 million", &[("$5-7 million", Range, "5000000 USD..7000000 USD")], ""),
        ("en", "between $5 and $10 million", &[("between $5 and $10 million", Range, "5000000 USD..10000000 USD")], ""),
        ("en", "$1 to $1 million", &[("$1 to $1 million", Range, "1 USD..1000000 USD")], ""),
        ("en", "$100 to $2 million", &[("$100 to $2 million", Range, "100 USD..2000000 USD")], ""),
        // So does the rate, and a half stays with the end it follows.
        ("en", "jobs $20-$30 per hour", &[("$20-$30 per hour", Range, "20 USD/h..30 USD/h")], "jobs"),
        ("en", "jobs $20-30/hour", &[("$20-30/hour", Range, "20 USD/h..30 USD/h")], "jobs"),
        (
            "en",
            "between 5 and 10 dollars and a half per hour",
            &[("between 5 and 10 dollars and a half per hour", Range, "5 USD/h..10.5 USD/h")],
            "",
        ),
        ("en", "from 5 to 10 dollars and 3 to 4 kg",
            &[("from 5 to 10 dollars", Range, "5 USD..10 USD"), ("3 to 4 kg", Range, "3 kg..4 kg")], ""),
        ("es", "desde 10 hasta 25 kg", &[("desde 10 hasta 25 kg", Range, "10 kg..25 kg")], ""),
        ("es", "entre dos y tres kilos", &[("entre dos y tres kilos", Range, "2 kg..3 kg")], ""),
        ("nl", "tussen de 10 en 25 kg", &[("tussen de 10 en 25 kg", Range, "10 kg..25 kg")], ""),
        ("de", "zwischen 10 und 25 kg", &[("zwischen 10 und 25 kg", Range, "10 kg..25 kg")], ""),
        ("de", "von 10 bis 25 kg", &[("von 10 bis 25 kg", Range, "10 kg..25 kg")], ""),
        ("fr", "de 10 à 25 kg", &[("de 10 à 25 kg", Range, "10 kg..25 kg")], ""),
        ("it", "tra 10 e 25 kg", &[("tra 10 e 25 kg", Range, "10 kg..25 kg")], ""),
    ]);
}

/// Ends of one dimension in two units keep their own unit and share the
/// base unit, and the converted money holds both ends.
#[test]
fn both_ends_carry_their_base_value() {
    let plan = analyzer("en").analyze("between 500 g and 2 kg").unwrap();
    let [f] = &plan.filters[..] else { panic!("{:?}", plan.filters) };
    let StructuredFilterPayload::Quantity { raw, si_base_unit, si_plain_value, si_value_f64, upper, .. } = &f.payload
    else {
        panic!("{f:?}")
    };
    let upper = upper.as_ref().unwrap();
    assert_eq!((raw.unit.as_str(), upper.raw.unit.as_str(), si_base_unit.as_str()), ("g", "kg", "kg"));
    assert_eq!((si_plain_value.as_str(), upper.si_plain_value.as_str()), ("0.5", "2"));
    assert_eq!((*si_value_f64, upper.si_value_f64), (0.5, 2.0));

    let rates = turbo_numeric::EcbRates::parse("Date,USD,GBP,\n2026-07-14,1.25,0.5,\n").unwrap();
    let eur = Currency::parse("EUR").unwrap();
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_ecb_rates(std::sync::Arc::new(rates), eur, None)
        .build()
        .unwrap();
    // The upper end is written with no currency of its own.
    let plan = analyzer.analyze("$50-100").unwrap();
    let StructuredFilterPayload::Money { ecb_converted, upper, .. } = &plan.filters[0].payload else {
        panic!("{:?}", plan.filters)
    };
    let upper = upper.as_ref().unwrap();
    let converted = [ecb_converted, &upper.ecb_converted].map(|c| c.as_ref().map(|c| (c.currency, c.amount_f64)));
    assert_eq!(converted, [Some((eur, 40.0)), Some((eur, 80.0))]);
    assert_eq!((upper.raw.coefficient.as_str(), upper.raw.scale, upper.amount_f64), ("100", 0, 100.0));
}

/// Two amounts that are no two ends of one range stay two.
#[test]
fn amounts_that_are_no_range_stay_apart() {
    #[rustfmt::skip]
    check(&[
        ("en", "two rooms between $100 deposit and $200 rent",
            &[("$100", Eq, "100 USD"), ("$200", Eq, "200 USD")], "two rooms deposit rent"),
        ("en", "a 10 kg and 25 kg set", &[("10 kg", Eq, "10 kg"), ("25 kg", Eq, "25 kg")], "set"),
        // Ends the wrong way round: no range, and no bound from `from`.
        ("en", "laptops $7000 to $5000", &[("$7000", Eq, "7000 USD"), ("$5000", Eq, "5000 USD")], "laptops"),
        ("en", "from $7000 to $5000", &[("$7000", Eq, "7000 USD"), ("$5000", Eq, "5000 USD")], ""),
        ("en", "between 10 kg and $25", &[("10 kg", Eq, "10 kg"), ("$25", Eq, "25 USD")], ""),
        ("en", "$5000 to 7000 euros", &[("$5000", Eq, "5000 USD"), ("7000 euros", Eq, "7000 EUR")], ""),
        ("en", "5 km to 10 kg", &[("5 km", Eq, "5 km"), ("10 kg", Eq, "10 kg")], ""),
        ("en", "between $5/hour and $7/day", &[("$5/hour", Eq, "5 USD/h"), ("$7/day", Eq, "7 USD/d")], ""),
        ("en", "laptops $5000, $7000", &[("$5000", Eq, "5000 USD"), ("$7000", Eq, "7000 USD")], "laptops"),
        // The number belongs to the word before it, or counts what follows.
        ("en", "flight 10 - 25 kg allowance", &[("25 kg", Eq, "25 kg")], "flight 10 allowance"),
        ("en", "iphone 15 to $500", &[("$500", Eq, "500 USD")], "iphone 15"),
        ("en", "$5000 to 7000 people", &[("$5000", Eq, "5000 USD")], "7000 people"),
        // More than two numbers are a list or a label.
        ("en", "100-200-300 kg", &[("300 kg", Eq, "300 kg")], "100 200"),
        ("en", "10 to 25 to 30 kg", &[("30 kg", Eq, "30 kg")], "10 25"),
        ("en", "$10-$20-$30", &[("$10", Eq, "10 USD"), ("$20", Eq, "20 USD"), ("$30", Eq, "30 USD")], ""),
        // An amount in two parts lends the number before it no unit.
        ("en", "5 to 6 ft 2 in", &[("6 ft 2 in", Eq, "6.1666666666666666666666666666666667 ft")], "5"),
        ("en", "over $5000 and under $7000",
            &[("over $5000", Gt, "5000 USD"), ("under $7000", Lt, "7000 USD")], ""),
        ("en", "$5000 +\n$7000", &[("$5000", Eq, "5000 USD"), ("$7000", Eq, "7000 USD")], ""),
        ("en", "$5000 to\n$7000", &[("$5000", Eq, "5000 USD"), ("$7000", Eq, "7000 USD")], ""),
    ]);
}

/// The rows of #5033, and the same in more words and languages.
#[test]
fn a_bound_behind_the_amount_counts() {
    #[rustfmt::skip]
    check(&[
        ("en", "laptops $5000 or less", &[("$5000 or less", Lte, "5000 USD")], "laptops"),
        ("en", "laptops $5000 or under", &[("$5000 or under", Lte, "5000 USD")], "laptops"),
        ("en", "laptops $5000 or more", &[("$5000 or more", Gte, "5000 USD")], "laptops"),
        ("en", "laptops $5000 and up", &[("$5000 and up", Gte, "5000 USD")], "laptops"),
        ("en", "laptops $5000 & up", &[("$5000 & up", Gte, "5000 USD")], "laptops"),
        ("en", "laptops $5000 and under", &[("$5000 and under", Lte, "5000 USD")], "laptops"),
        ("en", "laptops $5000+", &[("$5000+", Gte, "5000 USD")], "laptops"),
        ("en", "laptops $5000 max", &[("$5000 max", Lte, "5000 USD")], "laptops"),
        ("en", "laptops $5000 at most", &[("$5000 at most", Lte, "5000 USD")], "laptops"),
        ("en", "laptops $5000 minimum", &[("$5000 minimum", Gte, "5000 USD")], "laptops"),
        ("en", "parcels 25 kg or less", &[("25 kg or less", Lte, "25 kg")], "parcels"),
        ("en", "parcels 25 kg and up", &[("25 kg and up", Gte, "25 kg")], "parcels"),
        ("es", "paquetes de 25 kg o menos", &[("25 kg o menos", Lte, "25 kg")], "paquetes"),
        ("es", "paquetes de 25 kg o más", &[("25 kg o más", Gte, "25 kg")], "paquetes"),
        ("nl", "pakketten 25 kg of minder", &[("25 kg of minder", Lte, "25 kg")], "pakketten"),
        ("en", "laptops from $5000", &[("from $5000", Gte, "5000 USD")], "laptops"),
        ("en", "laptops starting at $5000", &[("starting at $5000", Gte, "5000 USD")], "laptops"),
        // More words after the bound.
        ("en", "$5000 or less laptops", &[("$5000 or less", Lte, "5000 USD")], "laptops"),
        ("en", "$5000+ laptops", &[("$5000+", Gte, "5000 USD")], "laptops"),
        ("en", "$5000 max, new", &[("$5000 max", Lte, "5000 USD")], "new"),
        ("en", "$5000 max or $7000", &[("$5000 max", Lte, "5000 USD"), ("$7000", Eq, "7000 USD")], ""),
        // A bound on both sides that says the same.
        ("en", "from $5000 and up", &[("from $5000 and up", Gte, "5000 USD")], ""),
        ("en", "up to $5000 or less", &[("up to $5000 or less", Lte, "5000 USD")], ""),
        ("es", "25 kg como máximo", &[("25 kg como máximo", Lte, "25 kg")], ""),
        ("es", "25 kg en adelante", &[("25 kg en adelante", Gte, "25 kg")], ""),
        ("de", "25 kg oder weniger", &[("25 kg oder weniger", Lte, "25 kg")], ""),
        ("fr", "25 kg ou moins", &[("25 kg ou moins", Lte, "25 kg")], ""),
        ("it", "25 kg o meno", &[("25 kg o meno", Lte, "25 kg")], ""),
    ]);
}

#[test]
fn words_that_belong_to_what_follows_bound_nothing() {
    #[rustfmt::skip]
    check(&[
        ("en", "$5000 or best offer", &[("$5000", Eq, "5000 USD")], "best offer"),
        ("en", "$5000 max speed controller", &[("$5000", Eq, "5000 USD")], "max speed controller"),
        ("en", "$5000 max-speed", &[("$5000", Eq, "5000 USD")], "max speed"),
        ("en", "25 kg minimum order fee", &[("25 kg", Eq, "25 kg")], "minimum order fee"),
        ("en", "$5000 or $7000", &[("$5000", Eq, "5000 USD"), ("$7000", Eq, "7000 USD")], ""),
        ("en", "$5000 less shipping", &[("$5000", Eq, "5000 USD")], "less shipping"),
        ("en", "$5000 more than last year", &[("$5000", Eq, "5000 USD"), ("last year", Range, "Temporal")], "more than"),
        ("en", "$5000\nor less", &[("$5000", Eq, "5000 USD")], "less"),
        ("en", "$5000 and under warranty", &[("$5000", Eq, "5000 USD")], "warranty"),
        ("en", "$5000 or higher education", &[("$5000", Eq, "5000 USD")], "higher education"),
        ("en", "$5000 and up to $7000", &[("$5000", Eq, "5000 USD"), ("up to $7000", Lte, "7000 USD")], ""),
        ("en", "$5000 or less than 3 kg", &[("$5000", Eq, "5000 USD"), ("less than 3 kg", Lt, "3 kg")], ""),
        ("en", "$5000 max 25 kg", &[("$5000", Eq, "5000 USD"), ("max 25 kg", Lte, "25 kg")], ""),
        ("en", "$5000 + $200", &[("$5000", Eq, "5000 USD"), ("$200", Eq, "200 USD")], ""),
        ("en", "$5000+$200", &[("$5000", Eq, "5000 USD"), ("$200", Eq, "200 USD")], ""),
        // The two sides say different things: the one before it stands.
        ("en", "> $5000 max", &[("> $5000", Gt, "5000 USD")], "max"),
    ]);
}

/// The rows of #5050, and the same in more languages.
#[test]
fn a_bound_before_the_amount_counts_in_other_words() {
    #[rustfmt::skip]
    check(&[
        ("en", "laptops upwards of $5000", &[("upwards of $5000", Gt, "5000 USD")], "laptops"),
        ("en", "laptops in excess of $5000", &[("in excess of $5000", Gt, "5000 USD")], "laptops"),
        ("en", "laptops beyond $5000", &[("beyond $5000", Gt, "5000 USD")], "laptops"),
        ("en", "laptops as low as $5000", &[("as low as $5000", Gte, "5000 USD")], "laptops"),
        ("en", "laptops within $5000", &[("within $5000", Lte, "5000 USD")], "laptops"),
        ("en", "laptops cheaper than $5000", &[("cheaper than $5000", Lt, "5000 USD")], "laptops"),
        ("en", "portátiles menos de $5000", &[("menos de $5000", Lt, "5000 USD")], "portátiles"),
        ("en", "laptops onder $5000", &[("onder $5000", Lt, "5000 USD")], "laptops"),
        ("en", "laptops minder dan $5000", &[("minder dan $5000", Lt, "5000 USD")], "laptops"),
        ("nl", "laptops onder $5000", &[("onder $5000", Lt, "5000 USD")], "laptops"),
        ("nl", "pakketten onder 25 kg", &[("onder 25 kg", Lt, "25 kg")], "pakketten"),
        ("nl", "hotel onder de €200", &[("onder de €200", Lt, "200 EUR")], "hotel"),
        ("de", "pakete unter 25 kg", &[("unter 25 kg", Lt, "25 kg")], "pakete"),
        ("de", "pakete über 25 kg", &[("über 25 kg", Gt, "25 kg")], "pakete"),
        ("de", "pakete u\u{308}ber 25 kg", &[("u\u{308}ber 25 kg", Gt, "25 kg")], "pakete"),
        ("de", "mehr als 25 kg", &[("mehr als 25 kg", Gt, "25 kg")], ""),
        ("de", "mindestens 25 kg", &[("mindestens 25 kg", Gte, "25 kg")], ""),
        ("fr", "moins de 25 kg", &[("moins de 25 kg", Lt, "25 kg")], ""),
        ("fr", "plus de 25 kg", &[("plus de 25 kg", Gt, "25 kg")], ""),
        ("fr", "jusqu’à 25 kg", &[("jusqu’à 25 kg", Lte, "25 kg")], ""),
        ("it", "meno di 25 kg", &[("meno di 25 kg", Lt, "25 kg")], ""),
        ("it", "più di 25 kg", &[("più di 25 kg", Gt, "25 kg")], ""),
        ("it", "sotto 25 kg", &[("sotto 25 kg", Lt, "25 kg")], ""),
        ("es", "más del 5%", &[("más del 5%", Gt, "5 %")], ""),
        ("es", "ma\u{301}s de $5000", &[("ma\u{301}s de $5000", Gt, "5000 USD")], ""),
        ("en", "UPWARDS OF $5000", &[("UPWARDS OF $5000", Gt, "5000 USD")], ""),
        // A negation turns the bound round.
        ("en", "no heavier than 25 kg", &[("no heavier than 25 kg", Lte, "25 kg")], ""),
        ("en", "not within $5000", &[("not within $5000", Gt, "5000 USD")], ""),
        ("es", "no más de $5000", &[("no más de $5000", Lte, "5000 USD")], ""),
        ("es", "nunca más de 25 kg", &[("nunca más de 25 kg", Lte, "25 kg")], ""),
        ("es", "nunca a partir de 25 kg", &[("25 kg", Eq, "25 kg")], "nunca partir"),
        ("nl", "niet meer dan 25 kg", &[("niet meer dan 25 kg", Lte, "25 kg")], ""),
        ("de", "nicht mehr als 25 kg", &[("nicht mehr als 25 kg", Lte, "25 kg")], ""),
        ("fr", "pas plus de 25 kg", &[("pas plus de 25 kg", Lte, "25 kg")], ""),
    ]);
}

/// A negation turns the bounds every reader shares as well (#3903).
#[test]
fn a_negation_turns_the_shared_bounds() {
    #[rustfmt::skip]
    check(&[
        ("en", "not at most $50", &[("not at most $50", Gt, "50 USD")], ""),
        ("en", "not maximum $50", &[("not maximum $50", Gt, "50 USD")], ""),
        ("en", "not a maximum of $50", &[("not a maximum of $50", Gt, "50 USD")], ""),
        ("en", "no minimum of 5 kg", &[("no minimum of 5 kg", Lt, "5 kg")], ""),
        ("en", "not at least about $50", &[("not at least about $50", Lt, "~50 USD")], ""),
        ("es", "no como máximo 5 kg", &[("no como máximo 5 kg", Gt, "5 kg")], ""),
        ("es", "no un mínimo de $50", &[("no un mínimo de $50", Lt, "50 USD")], ""),
        ("nl", "niet minstens 5 kg", &[("niet minstens 5 kg", Lt, "5 kg")], ""),
        // The negation is counted once, and joins on its own line only.
        ("en", "no more than $50", &[("no more than $50", Lte, "50 USD")], ""),
        ("en", "not over $50", &[("not over $50", Lte, "50 USD")], ""),
        ("en", "not\nat most $50", &[("at most $50", Lte, "50 USD")], "not"),
        ("en", "no, at most $50", &[("at most $50", Lte, "50 USD")], "no"),
        ("en", "not a maximum of effort", &[], "not maximum effort"),
    ]);
}

#[test]
fn words_before_the_amount_that_bound_nothing() {
    #[rustfmt::skip]
    check(&[
        ("en", "beyond the $5000 laptop", &[("$5000", Eq, "5000 USD")], "beyond laptop"),
        ("en", "within $5000 of the asking price", &[("$5000", Eq, "5000 USD")], "within asking price"),
        ("en", "the plus $5000 bonus", &[("$5000", Eq, "5000 USD")], "plus bonus"),
        ("en", "beyond\n$5000", &[("$5000", Eq, "5000 USD")], "beyond"),
        ("en", "3 min 5 kg", &[("3 min", Eq, "Temporal"), ("5 kg", Eq, "5 kg")], ""),
    ]);
}

/// The rows of #5034, and the same in more words.
#[test]
fn a_rough_amount_is_marked() {
    #[rustfmt::skip]
    check(&[
        ("en", "laptops about $5000", &[("about $5000", Eq, "~5000 USD")], "laptops"),
        ("en", "laptops around $5000", &[("around $5000", Eq, "~5000 USD")], "laptops"),
        ("en", "laptops roughly $5000", &[("roughly $5000", Eq, "~5000 USD")], "laptops"),
        ("en", "laptops approximately $5000", &[("approximately $5000", Eq, "~5000 USD")], "laptops"),
        ("en", "laptops approx. $5000", &[("approx. $5000", Eq, "~5000 USD")], "laptops"),
        ("en", "laptops ~$5000", &[("~$5000", Eq, "~5000 USD")], "laptops"),
        ("en", "laptops $5000 or so", &[("$5000 or so", Eq, "~5000 USD")], "laptops"),
        ("en", "parcels about 25 kg", &[("about 25 kg", Eq, "~25 kg")], "parcels"),
        ("es", "paquetes de unos 25 kg", &[("unos 25 kg", Eq, "~25 kg")], "paquetes"),
        ("nl", "pakketten ongeveer 25 kg", &[("ongeveer 25 kg", Eq, "~25 kg")], "pakketten"),
        ("es", "más o menos 25 kg", &[("más o menos 25 kg", Eq, "~25 kg")], ""),
        ("es", "25 kg más o menos", &[("25 kg más o menos", Eq, "~25 kg")], ""),
        // Beside a bound and in a range.
        ("en", "more than about $5000", &[("more than about $5000", Gt, "~5000 USD")], ""),
        ("en", "under $5000 or so", &[("under $5000 or so", Lt, "~5000 USD")], ""),
        ("en", "about 5 to 10 kg", &[("about 5 to 10 kg", Range, "~5 kg..10 kg")], ""),
        ("en", "between about $5000 and $7000", &[("between about $5000 and $7000", Range, "~5000 USD..7000 USD")], ""),
        ("en", "from $5000 to about $7000", &[("from $5000 to about $7000", Range, "~5000 USD..7000 USD")], ""),
        // A `~` in a longer word marks nothing.
        ("en", "~/$5000", &[("$5000", Eq, "5000 USD")], ""),
        ("en", "a~5 kg", &[("5 kg", Eq, "5 kg")], ""),
        ("en", "about, $5000", &[("$5000", Eq, "5000 USD")], ""),
    ]);
}

/// A number too large for a finite `f64` ends no range: the server's round
/// trip refuses such an end.
#[test]
fn an_amount_beyond_f64_ends_no_range() {
    let analyzer = analyzer("en");
    let huge = format!("1{}", "0".repeat(400));
    for query in [format!("$5 to ${huge}"), format!("5 to {huge} kg")] {
        let plan = analyzer.analyze(&query).unwrap();
        assert!(plan.filters.iter().all(|f| f.comparison != Range), "{:?}", plan.filters);
    }
}

#[test]
fn negated_within_of_keeps_the_distance_amount_exact() {
    #[rustfmt::skip]
    check(&[
        ("en", "not within $5000 of the asking price", &[("$5000", Eq, "5000 USD")], "not within asking price"),
        ("en", "not within 10 km of the airport", &[("10 km", Eq, "10 km")], "not within airport"),
        ("en", "not within $5000", &[("not within $5000", Gt, "5000 USD")], ""),
        ("en", "within $5000 of the asking price", &[("$5000", Eq, "5000 USD")], "within asking price"),
    ]);
}

#[test]
fn a_shared_scale_does_not_collapse_equal_ends_to_the_scaled_point() {
    #[rustfmt::skip]
    check(&[
        ("en", "$1 to 1 million", &[("$1 to 1 million", Range, "1 USD..1000000 USD")], ""),
        ("en", "from $1 to 1 million", &[("from $1 to 1 million", Range, "1 USD..1000000 USD")], ""),
        ("en", "between $1 and 1 million", &[("between $1 and 1 million", Range, "1 USD..1000000 USD")], ""),
        ("en", "$1-1k", &[("$1-1k", Range, "1 USD..1000 USD")], ""),
        ("en", "$5-5k", &[("$5-5k", Range, "5 USD..5000 USD")], ""),
        ("en", "$1 to $1 million", &[("$1 to $1 million", Range, "1 USD..1000000 USD")], ""),
        ("en", "$1-$1k", &[("$1-$1k", Range, "1 USD..1000 USD")], ""),
        ("en", "$5 to $10 million", &[("$5 to $10 million", Range, "5000000 USD..10000000 USD")], ""),
        ("en", "$20-20/hour", &[("$20-20/hour", Range, "20 USD/h..20 USD/h")], ""),
    ]);
}

#[test]
fn exponent_unit_symbols_share_their_unit_across_a_range() {
    #[rustfmt::skip]
    check(&[
        ("en", "apartments 50 to 80 m2", &[("50 to 80 m2", Range, "50 m²..80 m²")], "apartments"),
        ("en", "apartments between 50 and 80 m²", &[("between 50 and 80 m²", Range, "50 m²..80 m²")], "apartments"),
        ("en", "apartments 50-80 m2", &[("50-80 m2", Range, "50 m²..80 m²")], "apartments"),
        ("en", "50 to 80 cm³", &[("50 to 80 cm³", Range, "50 cm³..80 cm³")], ""),
        ("es", "pisos desde 50 hasta 80 m2", &[("desde 50 hasta 80 m2", Range, "50 m²..80 m²")], "pisos"),
        ("nl", "woningen van 50 tot 80 m2", &[("van 50 tot 80 m2", Range, "50 m²..80 m²")], "woningen"),
        ("de", "wohnungen von 50 bis 80 m2", &[("von 50 bis 80 m2", Range, "50 m²..80 m²")], "wohnungen"),
        ("en", "apartments from 50 up to 80 m2", &[("from 50 up to 80 m2", Range, "50 m²..80 m²")], "apartments"),
    ]);
    let plan = analyzer("en").analyze("6 to 8 ft 2 in").unwrap();
    assert!(plan.filters.iter().all(|f| f.comparison != Range), "{:?}", plan.filters);
}

#[test]
fn a_rejected_range_joiner_after_an_upper_word_leaves_an_exact_value() {
    #[rustfmt::skip]
    check(&[
        ("es", "desde $7000 hasta $5000", &[("$7000", Eq, "7000 USD"), ("$5000", Eq, "5000 USD")], ""),
        ("nl", "van €7000 tot €5000", &[("€7000", Eq, "7000 EUR"), ("€5000", Eq, "5000 EUR")], ""),
        ("de", "ab 25 kg bis 10 kg", &[("25 kg", Eq, "25 kg"), ("10 kg", Eq, "10 kg")], "ab"),
        ("en", "from $7000 up to $5000", &[("$7000", Eq, "7000 USD"), ("$5000", Eq, "5000 USD")], "up to"),
        ("es", "desde 25 hasta 10 kg", &[("10 kg", Eq, "10 kg")], "25"),
        ("es", "desde 7000 hasta 5000 euros", &[("5000 euros", Eq, "5000 EUR")], "7000"),
        ("nl", "van 25 tot 10 kg", &[("10 kg", Eq, "10 kg")], "25"),
        ("de", "von 25 bis 10 kg", &[("10 kg", Eq, "10 kg")], "25"),
        ("en", "from 25 up to 10 kg", &[("10 kg", Eq, "10 kg")], "25 up to"),
        ("en", "from $7000 to $5000", &[("$7000", Eq, "7000 USD"), ("$5000", Eq, "5000 USD")], ""),
        ("en", "min €50 up to €100", &[("min €50", Gte, "50 EUR"), ("up to €100", Lte, "100 EUR")], ""),
        ("en", "min €50 tot €100", &[("min €50", Gte, "50 EUR"), ("tot €100", Lte, "100 EUR")], ""),
    ]);
}

#[test]
fn negations_joined_by_an_invisible_mark_or_hyphen_turn_the_bound() {
    #[rustfmt::skip]
    check(&[
        ("en", "not\u{2060}at most $50", &[("not\u{2060}at most $50", Gt, "50 USD")], ""),
        ("en", "no\u{2060}minimum of 5 kg", &[("no\u{2060}minimum of 5 kg", Lt, "5 kg")], ""),
        ("en", "not\u{feff}at most $50", &[("not\u{feff}at most $50", Gt, "50 USD")], ""),
        ("en", "not\u{200b}maximum $50", &[("not\u{200b}maximum $50", Gt, "50 USD")], ""),
        ("es", "no-más de $5000", &[("no-más de $5000", Lte, "5000 USD")], ""),
        ("nl", "niet-meer dan 25 kg", &[("niet-meer dan 25 kg", Lte, "25 kg")], ""),
        ("es", "no-menos de $5000", &[("no-menos de $5000", Gte, "5000 USD")], ""),
        ("es", "no más de $5000", &[("no más de $5000", Lte, "5000 USD")], ""),
        ("en", "not\nat most $50", &[("at most $50", Lte, "50 USD")], "not"),
    ]);
}

#[test]
fn a_non_finite_converted_end_and_del_before_a_compared_amount() {
    let rates = turbo_numeric::EcbRates::parse("Date,USD,JPY,\n2026-07-14,1.0,100.0,\n").unwrap();
    let jpy = Currency::parse("JPY").unwrap();
    let ecb_analyzer = OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_ecb_rates(std::sync::Arc::new(rates), jpy, None)
        .build()
        .unwrap();
    let query = format!("$1 to $1{}", "0".repeat(308));
    let plan = ecb_analyzer.analyze(&query).unwrap();
    assert!(plan.filters.iter().all(|f| f.comparison != Range), "{:?}", plan.filters);
    #[rustfmt::skip]
    check(&[
        ("es", "20 euros o más del 5%", &[("20 euros", Eq, "20 EUR"), ("más del 5%", Gt, "5 %")], ""),
        ("es", "20 euros o menos del 5%", &[("20 euros", Eq, "20 EUR"), ("menos del 5%", Lt, "5 %")], ""),
        ("it", "20 euro o più del 5%", &[("20 euro", Eq, "20 EUR"), ("più del 5%", Gt, "5 %")], ""),
        ("es", "20 euros o más de 5%", &[("20 euros", Eq, "20 EUR"), ("más de 5%", Gt, "5 %")], ""),
    ]);
}
