//! Edge cases for regional dollar continuations, fractions and `and` cents (#5125).
use turbo_analysis::{Ix, ViewId};
use turbo_grammar::GrammarAnnotator;
use turbo_numeric::money::DOLLAR_PREFIXES;
use turbo_query::{FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, StructuredFilterPayload};

type MoneyRow = (String, String, f64);
type BothMoney = (Vec<MoneyRow>, String, Vec<MoneyRow>, String);

fn money_both(text: &str) -> BothMoney {
    let plan = OnePassQueryAnalyzer::builder().build().unwrap().analyze(text).unwrap();
    let plain = QueryAnalysisProfile::builder().build().unwrap().analyze(text).unwrap();
    let one = plan
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Money { raw, amount_f64, .. } => {
                Some((text[f.value_span.range()].to_string(), raw.currency.as_str().to_string(), *amount_f64))
            }
            _ => None,
        })
        .collect();
    let prof = plain
        .filters
        .iter()
        .filter_map(|f| match &f.kind {
            FilterKind::Money(raw) => {
                Some((f.surface.clone(), raw.currency.as_str().to_string(), raw.decimal_text.parse().unwrap()))
            }
            _ => None,
        })
        .collect();
    (one, plan.free_text, prof, plain.free_text)
}

fn ga_money(text: &str) -> Vec<(String, String, String)> {
    let found = GrammarAnnotator::english().find(text, ViewId::SOURCE);
    (0..found.money.currency.len())
        .map(|i| {
            let ix = Ix::new(i as u32);
            let m = found.money.get(ix);
            (&text[m.span.range()], found.money.currency[i].as_str(), found.money.amount(ix).to_plain_string())
        })
        .map(|(s, c, a)| (s.to_string(), c.to_string(), a.to_string()))
        .collect()
}

#[track_caller]
fn assert_money(text: &str, want: &[(&str, &str, f64)], want_free: &str) {
    let (one, one_free, prof, prof_free) = money_both(text);
    let expected: Vec<MoneyRow> = want.iter().map(|&(s, c, v)| (s.to_string(), c.to_string(), v)).collect();
    assert_eq!((one, one_free.as_str()), (expected.clone(), want_free), "OnePass {text:?}");
    assert_eq!((prof, prof_free.as_str()), (expected, want_free), "Profile {text:?}");
}

#[test]
fn malformed_continuations_after_space_groups_do_not_leak_positive_prefixes() {
    for text in [
        "jobs under minus $A1 200.50'34",
        "jobs under minus CDN$1 200.50'34",
        "jobs under minus $A1 200.50．34",
        "jobs under minus $A1 200,50'34",
        "jobs under minus $A1 200e2'34",
        "jobs under minus $A1 200e2.34",
        "jobs under minus A$1 200.50'34",
        "jobs under minus $A1\u{2009}200 000.50'34",
        "jobs under minus $A1\u{2009}200 000.50．34",
        "jobs under minus $A1\u{2009}200 000.50.34",
        "jobs under minus $A1 200.2.3",
        "jobs under minus $A1 200e2e３",
        // Controls that already yielded no price stay clean.
        "jobs under minus $A1 200'34",
        "jobs under minus $A1\u{2009}200.50'34",
        "jobs under minus $A1.2.3",
    ] {
        let (one, _, prof, _) = money_both(text);
        assert!(one.is_empty() && prof.is_empty(), "{text}: {one:?} {prof:?}");
    }
}

#[test]
fn malformed_middle_prices_leave_neighbour_prices_only() {
    for text in [
        "$US10 and minus $A1 200.50'34 and CAD 20",
        "$US10 and minus $A1\u{2009}200 000.50'34 and CAD 20",
        "$US10 and minus $A1\u{2009}200 000.50.34 and CAD 20",
        "$US10 and minus $A1 200e2'34 and CAD 20",
        "$US10 and minus $A1 200e2.34 and CAD 20",
    ] {
        let (one, _, prof, _) = money_both(text);
        assert_eq!(
            (one, prof),
            (
                vec![("$US10".to_string(), "USD".to_string(), 10.0), ("CAD 20".to_string(), "CAD".to_string(), 20.0)],
                vec![("$US10".to_string(), "USD".to_string(), 10.0), ("CAD 20".to_string(), "CAD".to_string(), 20.0)],
            ),
            "{text}"
        );
    }
}

#[test]
fn reversed_dollar_marks_leave_trailing_fractions_to_free_text() {
    for &(bytes, currency) in &DOLLAR_PREFIXES {
        let letters = std::str::from_utf8(&bytes[..bytes.len() - 1]).unwrap();
        let mark = format!("${letters}");
        for fraction in ["1/2", "3/4", "1/16"] {
            // With the grammar trigger and for the ambiguous `1/2` clock, the
            // reversed mark matches the forward mark's full result.
            let forward = format!("16gb {letters}$5 {fraction}");
            let (_, _, _, ref_free) = money_both(&forward);
            let text = format!("16gb {mark}5 {fraction}");
            let (one, one_free, prof, prof_free) = money_both(&text);
            assert_eq!(one_free, ref_free, "OnePass free {text}");
            assert_eq!(prof_free, ref_free, "Profile free {text}");
            assert_eq!(one.len(), 1, "OnePass money filters {text}");
            assert_eq!(prof.len(), 1, "Profile money filters {text}");
            assert_eq!(one[0], (format!("{mark}5"), currency.as_str().to_string(), 5.0), "{text}");
            assert_eq!(prof[0], one[0], "Profile row {text}");

            let clock = format!("{mark}5 {fraction} at 3pm");
            let (one_c, one_free_c, prof_c, prof_free_c) = money_both(&clock);
            assert_eq!(one_c, vec![(format!("{mark}5"), currency.as_str().to_string(), 5.0)], "{clock}");
            assert_eq!(prof_c, one_c, "Profile money {clock}");
            if fraction == "1/2" {
                assert_eq!(one_free_c, "1 2", "{clock}");
                assert_eq!(prof_free_c, "1 2", "{clock}");
            } else {
                assert!(
                    one_free_c.starts_with(if fraction == "3/4" { "3 4" } else { "1 16" }),
                    "{clock}: {one_free_c}"
                );
            }
        }
    }
}

#[test]
fn regional_and_hundredths_and_multipliers_agree_across_apis() {
    for (text, surface, iso, amount, free) in [
        ("16gb jobs under CDN$1 and 23", "CDN$1 and 23", "CAD", 1.23, "jobs"),
        ("16gb jobs under A$1 and 23", "A$1 and 23", "AUD", 1.23, "jobs"),
        ("16gb jobs under US$1 and 23", "US$1 and 23", "USD", 1.23, "jobs"),
        ("16gb jobs under -CDN$0 and 50", "-CDN$0 and 50", "CAD", -0.5, "jobs"),
        ("16gb jobs under -A$0 and 50", "-A$0 and 50", "AUD", -0.5, "jobs"),
        ("tickets $A40k and 2", "$A40k", "AUD", 40_000.0, "tickets 2"),
        ("16gb tickets $A40k and 2", "$A40k", "AUD", 40_000.0, "tickets 2"),
        ("tickets $A40M and 2", "$A40M", "AUD", 40_000_000.0, "tickets 2"),
        ("tickets $A40bn and 2", "$A40bn", "AUD", 40_000_000_000.0, "tickets 2"),
    ] {
        assert_money(text, &[(surface, iso, amount)], free);
    }

    for (text, want) in [
        ("A$1 and 23", ("A$1 and 23", "AUD", "1.23")),
        ("CDN$1 and 23", ("CDN$1 and 23", "CAD", "1.23")),
        ("US$1 and 23", ("US$1 and 23", "USD", "1.23")),
        ("-A$0 and 50", ("-A$0 and 50", "AUD", "-0.5")),
        ("-CDN$0 and 50", ("-CDN$0 and 50", "CAD", "-0.5")),
        ("tickets $A40k and 2", ("$A40k", "AUD", "40000")),
        ("tickets A$40k and 2", ("A$40k", "AUD", "40000")),
    ] {
        assert_eq!(ga_money(text), vec![(want.0.to_string(), want.1.to_string(), want.2.to_string())], "GA {text}");
    }
}
