//! The `min` after a price is a minimum, never minutes and never a
//! subtraction, however the price is written: in capitals (`MAX €
//! 800 MIN 55 INCH`), with a code in any letter case (`max EUR 1200
//! min 60 m2`, `max eur 1200 min 60 m2`), or in a currency other
//! than the euro, the dollar and the pound (`tot 200 CHF min CHF
//! 50`). A temperature keeps its sign beside a price in every
//! spelling of the degree, `gr` included.
//! Reference date 2026-07-14.

use turbo_query::{
    Date, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

use QueryComparisonOp::{Eq, Gte, Lt, Lte, Range};

/// Every filter of `query` as (surface, comparison, reading), with the
/// free text. A reading is the amount for money, the SI value for a
/// quantity, and the duration in milliseconds for a time.
fn filters(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<(String, QueryComparisonOp, f64)>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|f| {
            let value = match &f.payload {
                StructuredFilterPayload::Money { amount_f64, .. } => *amount_f64,
                StructuredFilterPayload::Quantity { si_value_f64, .. } => *si_value_f64,
                StructuredFilterPayload::Temporal(t) => t.duration_ms.unwrap_or_default() as f64,
                other => panic!("{query}: {other:?}"),
            };
            (f.surface.clone(), f.comparison, value)
        })
        .collect();
    (rows, plan.free_text)
}

type Case<'a> = (&'a str, &'a [(&'a str, QueryComparisonOp, f64)], &'a str);

fn rows(language: &str, cases: &[Case<'_>]) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let mut failures = Vec::new();
    for &(query, want, free) in cases {
        let want: Vec<(String, QueryComparisonOp, f64)> =
            want.iter().map(|&(s, op, v)| (s.to_owned(), op, v)).collect();
        let (got, want) = (filters(&analyzer, query), (want, free.to_owned()));
        if got != want {
            failures.push(format!("{language}: {query}\n  got  {got:?}\n  want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Capitals change no reading: `€ 1200 Min` is the price and its
/// minimum as `€ 1200 min` is.
#[test]
fn a_price_before_min_stands_in_every_letter_case() {
    rows(
        "nl",
        &[
            (
                "appartement max € 1200 Min 60 m2",
                &[("max € 1200", Lte, 1200.0), ("Min 60 m2", Gte, 60.0)],
                "appartement",
            ),
            ("Max € 1200 Min 60 m2", &[("Max € 1200", Lte, 1200.0), ("Min 60 m2", Gte, 60.0)], ""),
            ("TV MAX € 800 MIN 55 INCH", &[("MAX € 800", Lte, 800.0), ("MIN 55 INCH", Gte, 1.397)], "TV"),
            ("tv max € 1.200 Min 55 inch", &[("max € 1.200", Lte, 1200.0), ("Min 55 inch", Gte, 1.397)], "tv"),
            // Controls: the lowercase twin, and real minutes in capitals.
            (
                "appartement max € 1200 min 60 m2",
                &[("max € 1200", Lte, 1200.0), ("min 60 m2", Gte, 60.0)],
                "appartement",
            ),
            ("taxi 20 € 30 MIN", &[("30 MIN", Eq, 1_800_000.0)], "taxi 20"),
            ("MASSAGE 30 MIN € 45", &[("30 MIN", Eq, 1_800_000.0), ("€ 45", Eq, 45.0)], "MASSAGE"),
        ],
    );
}

/// A code opens a price as a sign does, before an amount in digits,
/// in words or in money, in capitals or in any other letter case:
/// the money reader reads `eur`, `Eur` and `eUr` as it reads `EUR`.
#[test]
fn a_price_with_a_code_before_min_stands() {
    rows(
        "nl",
        &[
            (
                "appartement max EUR 1200 min 60 m2",
                &[("max EUR 1200", Lte, 1200.0), ("min 60 m2", Gte, 60.0)],
                "appartement",
            ),
            (
                "appartement max eur 1200 min 60 m2",
                &[("max eur 1200", Lte, 1200.0), ("min 60 m2", Gte, 60.0)],
                "appartement",
            ),
            (
                "appartement max Eur 1200 min 60 m2",
                &[("max Eur 1200", Lte, 1200.0), ("min 60 m2", Gte, 60.0)],
                "appartement",
            ),
            (
                "appartement max eUr 1200 min 60 m2",
                &[("max eUr 1200", Lte, 1200.0), ("min 60 m2", Gte, 60.0)],
                "appartement",
            ),
            (
                "appartement max eur 1200 Min 60 m2",
                &[("max eur 1200", Lte, 1200.0), ("Min 60 m2", Gte, 60.0)],
                "appartement",
            ),
            (
                "appartement max EUR 1200 min zestig m2",
                &[("max EUR 1200", Lte, 1200.0), ("min zestig m2", Gte, 60.0)],
                "appartement",
            ),
            ("tv max EUR 800 min 55 inch", &[("max EUR 800", Lte, 800.0), ("min 55 inch", Gte, 1.397)], "tv"),
            ("TV MAX EUR 800 MIN 55 INCH", &[("MAX EUR 800", Lte, 800.0), ("MIN 55 INCH", Gte, 1.397)], "TV"),
            ("tv max CHF 800 min 55 inch", &[("max CHF 800", Lte, 800.0), ("min 55 inch", Gte, 1.397)], "tv"),
            ("tv EUR 800 min 55 inch", &[("EUR 800", Eq, 800.0), ("min 55 inch", Gte, 1.397)], "tv"),
            ("kabel max USD 20 min 5 meter", &[("max USD 20", Lte, 20.0), ("min 5 meter", Gte, 5.0)], "kabel"),
            (
                "appartement max usd 1200 min 60 m2",
                &[("max usd 1200", Lte, 1200.0), ("min 60 m2", Gte, 60.0)],
                "appartement",
            ),
            (
                "appartement max gbp 1200 min 60 m2",
                &[("max gbp 1200", Lte, 1200.0), ("min 60 m2", Gte, 60.0)],
                "appartement",
            ),
            (
                "appartement max chf 1200 min 60 m2",
                &[("max chf 1200", Lte, 1200.0), ("min 60 m2", Gte, 60.0)],
                "appartement",
            ),
            (
                "appartement max pln 1200 min 60 m2",
                &[("max pln 1200", Lte, 1200.0), ("min 60 m2", Gte, 60.0)],
                "appartement",
            ),
            // Small codes the Dutch grammar itself reads as money
            // open a price too, because a price really starts there.
            (
                "appartement max sek 1200 min 60 m2",
                &[("max sek 1200", Lte, 1200.0), ("min 60 m2", Gte, 60.0)],
                "appartement",
            ),
            (
                "appartement max cad 1200 min 60 m2",
                &[("max cad 1200", Lte, 1200.0), ("min 60 m2", Gte, 60.0)],
                "appartement",
            ),
            (
                "appartement max rub 1200 min 60 m2",
                &[("max rub 1200", Lte, 1200.0), ("min 60 m2", Gte, 60.0)],
                "appartement",
            ),
            ("vriezer max CHF 200 min 18 gr", &[("max CHF 200", Lte, 200.0), ("min 18 gr", Eq, -18.0)], "vriezer"),
            (
                "hotel max EUR 200 min EUR 50 per nacht",
                &[("max EUR 200", Lte, 200.0), ("min EUR 50", Gte, 50.0), ("nacht", Range, 14_400_000.0)],
                "hotel per",
            ),
            (
                "hotel max EUR 200 min eur 50 per nacht",
                &[("max EUR 200", Lte, 200.0), ("min eur 50", Gte, 50.0), ("nacht", Range, 14_400_000.0)],
                "hotel per",
            ),
        ],
    );
    for language in ["en", "es"] {
        rows(
            language,
            &[
                ("flat max EUR 1200 min 60 m2", &[("max EUR 1200", Lte, 1200.0), ("min 60 m2", Gte, 60.0)], "flat"),
                ("flat max eur 1200 min 60 m2", &[("max eur 1200", Lte, 1200.0), ("min 60 m2", Gte, 60.0)], "flat"),
            ],
        );
    }
}

/// A code or a sign after a count of its own closes that price, in
/// digits or in words, so the count after it keeps its minutes. Three
/// capitals that spell a word keep them too, with no amount after the
/// `min`.
#[test]
fn real_minutes_beside_a_price_stand() {
    let half_hour = ("30 min", Eq, 1_800_000.0);
    rows(
        "nl",
        &[
            ("taxi 20 EUR 30 min 4 km", &[("20 EUR", Eq, 20.0), half_hour, ("4 km", Eq, 4000.0)], "taxi"),
            ("taxi 20 eur 30 min 4 km", &[("20 eur", Eq, 20.0), half_hour, ("4 km", Eq, 4000.0)], "taxi"),
            // A three letter word the reader takes for no code in
            // small letters, and one that is no code at all, leave
            // the minutes standing even with an amount behind them.
            ("try 20 min 5 km", &[("20 min", Eq, 1_200_000.0), ("5 km", Eq, 5000.0)], "try"),
            ("tv max abc 800 min 55 inch", &[("800 min", Eq, 48_000_000.0), ("55 inch", Eq, 1.397)], "tv max abc"),
            ("taxi twintig EUR 30 min 4 km", &[half_hour, ("4 km", Eq, 4000.0)], "taxi twintig EUR"),
            ("taxi twintig € 30 min", &[half_hour], "taxi twintig"),
            ("taxi 20 US$ 30 min", &[half_hour], "taxi 20 US"),
            ("taxi 20 € 30 min", &[half_hour], "taxi 20"),
            ("massage EUR 45 30 min", &[("EUR 45", Eq, 45.0), half_hour], "massage"),
            ("massage 30 min EUR 45", &[half_hour, ("EUR 45", Eq, 45.0)], "massage"),
            ("ALL 30 MIN WORKOUTS", &[("30 MIN", Eq, 1_800_000.0)], "ALL WORKOUTS"),
            ("TRY 20 min yoga", &[("20 min", Eq, 1_200_000.0)], "TRY yoga"),
        ],
    );
    // The article before a price is no count of its own.
    rows("nl", &[("een € 800 min 55 inch tv", &[("€ 800", Eq, 800.0), ("min 55 inch", Gte, 1.397)], "tv")]);
}

/// `gr` is a degree as `graden` is, so `min 18 gr` stays -18 beside a
/// price or a length of time, and only a maximum of the same kind
/// makes it a minimum.
#[test]
fn dutch_gr_keeps_its_sign_beside_a_maximum_of_another_kind() {
    rows(
        "nl",
        &[
            ("vriezer max €200 min 18 gr", &[("max €200", Lte, 200.0), ("min 18 gr", Eq, -18.0)], "vriezer"),
            ("vriezer max € 200 min 18 gr", &[("max € 200", Lte, 200.0), ("min 18 gr", Eq, -18.0)], "vriezer"),
            ("vriezer max 200 CHF min 18 gr", &[("max 200 CHF", Lte, 200.0), ("min 18 gr", Eq, -18.0)], "vriezer"),
            (
                "min 18 gr max 3 maanden houdbaar",
                &[("min 18 gr", Eq, -18.0), ("max 3 maanden", Lte, 7_776_000_000.0)],
                "houdbaar",
            ),
            ("max 10 gr min 5 gr", &[("max 10 gr", Lte, 10.0), ("min 5 gr", Gte, 5.0)], ""),
            ("min 5 graden max 10 gr", &[("min 5 graden", Gte, 5.0), ("max 10 gr", Lte, 10.0)], ""),
        ],
    );
}

/// A maximum in any currency makes the price after `min` a minimum.
#[test]
fn dutch_a_maximum_in_any_currency_subtracts_nothing() {
    let nacht = ("nacht", Range, 14_400_000.0);
    rows(
        "nl",
        &[
            (
                "hotel tot 200 CHF min CHF 50 per nacht",
                &[("tot 200 CHF", Lte, 200.0), ("min CHF 50", Gte, 50.0), nacht],
                "hotel per",
            ),
            (
                "hotel onder de 200 CHF min CHF 50 per nacht",
                &[("onder de 200 CHF", Lt, 200.0), ("min CHF 50", Gte, 50.0), nacht],
                "hotel per",
            ),
            (
                "hotel tot 200 CHF min 50 CHF per nacht",
                &[("tot 200 CHF", Lte, 200.0), ("min 50 CHF", Gte, 50.0), nacht],
                "hotel per",
            ),
            (
                "hotel tot 200 canadese dollar min 50 canadese dollar per nacht",
                &[("tot 200 canadese dollar", Lte, 200.0), ("min 50 canadese dollar", Gte, 50.0), nacht],
                "hotel per",
            ),
            (
                "huur tot 1500 gulden min €800 per maand",
                &[("tot 1500 gulden", Lte, 1500.0), ("min €800 per maand", Gte, 800.0)],
                "huur",
            ),
            (
                "huur max 1500 euro min $800 per maand",
                &[("max 1500 euro", Lte, 1500.0), ("min $800 per maand", Gte, 800.0)],
                "huur",
            ),
            // No bound word leaves the subtraction signed, in any currency.
            ("10 CHF min CHF 5 per stuk", &[("10 CHF", Eq, 10.0), ("min CHF 5", Eq, -5.0)], "per stuk"),
            ("10 euro min €5 per stuk", &[("10 euro", Eq, 10.0), ("min €5", Eq, -5.0)], "per stuk"),
        ],
    );
    // `tot 1500` before a code is read as a year; the minimum stands.
    for (query, surface) in [
        ("huur tot 1500 CAD min CAD 800 per maand", "min CAD 800 per maand"),
        ("huur tot 1500 AUD min AUD 800 per maand", "min AUD 800 per maand"),
    ] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language("nl")
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let (got, _) = filters(&analyzer, query);
        assert_eq!(got.last(), Some(&(surface.to_owned(), Gte, 800.0)), "{query}");
    }
}

/// Three small letters before the count suppress the minutes only
/// where a price is really read at that spot. A word that merely
/// folds to some currency code (`top`, the Tongan pa'anga) and a
/// code in small or mixed letters that opens no price here leave
/// the minutes standing, as on main. The word twins `all`, `sek`,
/// `cad` and `try` keep theirs too, without any list of words.
#[test]
fn small_letters_that_open_no_price_keep_their_minutes() {
    rows(
        "nl",
        &[
            ("top 10 min 5 sterren", &[("10 min", Eq, 600_000.0)], "top 5 sterren"),
            ("massage eur 45 min 2 personen", &[("45 min", Eq, 2_700_000.0)], "massage eur 2 personen"),
            ("eur 45 min 5 personen", &[("45 min", Eq, 2_700_000.0)], "eur 5 personen"),
            ("massage Eur 45 min 2 personen", &[("45 min", Eq, 2_700_000.0)], "massage Eur 2 personen"),
            ("massage eUr 45 min 2 personen", &[("45 min", Eq, 2_700_000.0)], "massage eUr 2 personen"),
            (
                "kamer max eur 45 min 5 nachten",
                &[("45 min", Eq, 2_700_000.0), ("5 nachten", Eq, 432_000_000.0)],
                "kamer max eur",
            ),
            (
                "hotel max chf 200 min 2 nachten",
                &[("200 min", Eq, 12_000_000.0), ("2 nachten", Eq, 172_800_000.0)],
                "hotel max chf",
            ),
            ("sek 30 min 2 personen", &[("30 min", Eq, 1_800_000.0)], "sek 2 personen"),
            ("cad 30 min 2 personen", &[("30 min", Eq, 1_800_000.0)], "cad 2 personen"),
        ],
    );
    rows(
        "en",
        &[
            ("top 10 min 5 exercises", &[("10 min", Eq, 600_000.0)], "top 5 exercises"),
            ("top 10 min 5 star", &[("10 min", Eq, 600_000.0)], "top 5 star"),
            ("top 5 min 10 abs workout", &[("5 min", Eq, 300_000.0)], "top 10 abs workout"),
            ("Top 10 min 5 star", &[("10 min", Eq, 600_000.0)], "Top 5 star"),
            ("tOp 10 min 5 star", &[("10 min", Eq, 600_000.0)], "tOp 5 star"),
            ("massage eur 45 min 2 personen", &[("45 min", Eq, 2_700_000.0)], "massage eur 2 personen"),
            ("yoga usd 30 min 5 classes", &[("30 min", Eq, 1_800_000.0)], "yoga usd 5 classes"),
            ("yoga Usd 30 min 5 classes", &[("30 min", Eq, 1_800_000.0)], "yoga Usd 5 classes"),
            ("yoga gbp 30 min 5 classes", &[("30 min", Eq, 1_800_000.0)], "yoga gbp 5 classes"),
            ("run 5 km usd 20 min 30", &[("5 km", Eq, 5000.0), ("20 min", Eq, 1_200_000.0)], "run usd 30"),
            ("all 30 min 5 ingredient meals", &[("30 min", Eq, 1_800_000.0)], "5 ingredient meals"),
            ("try 20 min 5 moves", &[("20 min", Eq, 1_200_000.0)], "try 5 moves"),
            ("cad 30 min 2 moves", &[("30 min", Eq, 1_800_000.0)], "cad 2 moves"),
        ],
    );
    rows("es", &[("top 10 min 5 exercises", &[("10 min", Eq, 600_000.0)], "top 5 exercises")]);
}

/// A common word that is also a currency code in capitals (`gel`,
/// `ron`) opens no price in small letters, also where a later `por
/// persona` or `per persoon` cues a rate, so its minutes stand and
/// the price behind them is exact.
#[test]
fn a_word_that_is_a_code_in_capitals_keeps_its_minutes() {
    rows(
        "es",
        &[
            (
                "manicura gel 45 min 20 euros por persona",
                &[("45 min", Eq, 2_700_000.0), ("20 euros", Eq, 20.0)],
                "manicura gel persona",
            ),
            (
                "cata de ron 90 min 25 euros por persona",
                &[("90 min", Eq, 5_400_000.0), ("25 euros", Eq, 25.0)],
                "cata ron persona",
            ),
            ("mascarilla gel 15 min 2 veces por semana", &[("15 min", Eq, 900_000.0)], "mascarilla gel 2 veces semana"),
        ],
    );
    rows(
        "nl",
        &[
            (
                "pedicure gel 60 min €35 per persoon",
                &[("60 min", Eq, 3_600_000.0), ("€35", Eq, 35.0)],
                "pedicure gel per persoon",
            ),
            ("douche gel 5 min 2 keer per dag", &[("5 min", Eq, 300_000.0)], "douche gel 2 keer per dag"),
        ],
    );
}

/// The profile API keeps those minutes too: a length of time, and no
/// price where none is read.
#[test]
fn the_profile_keeps_minutes_that_open_no_price() {
    for (language, cases) in [
        (
            "nl",
            &[
                ("top 10 min 5 sterren", &[("10 min", 600_000_i64)][..], "top 5 sterren"),
                ("massage eur 45 min 2 personen", &[("45 min", 2_700_000)][..], "massage eur 2 personen"),
                (
                    "kamer max eur 45 min 5 nachten",
                    &[("45 min", 2_700_000), ("5 nachten", 432_000_000)][..],
                    "kamer max eur",
                ),
            ][..],
        ),
        (
            "en",
            &[
                ("top 10 min 5 exercises", &[("10 min", 600_000_i64)][..], "top 5 exercises"),
                ("yoga usd 30 min 5 classes", &[("30 min", 1_800_000)][..], "yoga usd 5 classes"),
            ][..],
        ),
    ] {
        let profile = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let mut failures = Vec::new();
        for &(query, want, free) in cases {
            let analysis = profile.analyze(query).unwrap();
            let got: Vec<(String, i64)> = analysis
                .filters
                .iter()
                .map(|f| match &f.kind {
                    FilterKind::Temporal(t) => (f.surface.clone(), t.duration_ms.unwrap_or_default()),
                    other => panic!("{query}: {other:?}"),
                })
                .collect();
            let want: Vec<(String, i64)> = want.iter().map(|&(s, v)| (s.to_owned(), v)).collect();
            if (got.clone(), analysis.free_text.clone()) != (want.clone(), free.to_owned()) {
                failures.push(format!(
                    "{language}: {query}\n  got  {got:?} free {:?}\n  want {want:?} free {free:?}",
                    analysis.free_text
                ));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}

/// The profile API reads the same rows: a price and an amount, and no
/// length of time.
#[test]
fn the_profile_reads_the_price_before_min_too() {
    let profile = QueryAnalysisProfile::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for (query, price, amount) in [
        ("appartement max € 1200 Min 60 m2", "1200", "60"),
        ("appartement max EUR 1200 min 60 m2", "1200", "60"),
        ("appartement max eur 1200 min 60 m2", "1200", "60"),
        ("appartement max Eur 1200 min 60 m2", "1200", "60"),
        ("appartement max usd 1200 min 60 m2", "1200", "60"),
        ("TV MAX € 800 MIN 55 INCH", "800", "55"),
        ("kabel max USD 20 min 5 meter", "20", "5"),
        ("vriezer max €200 min 18 gr", "200", "-18"),
    ] {
        let analysis = profile.analyze(query).unwrap();
        let read: Vec<&str> = analysis
            .filters
            .iter()
            .map(|f| match &f.kind {
                FilterKind::Money(m) => m.decimal_text.as_str(),
                FilterKind::Quantity(q) => q.decimal_text.as_str(),
                other => panic!("{query}: {other:?}"),
            })
            .collect();
        assert_eq!(read, [price, amount], "{query}");
    }
}
