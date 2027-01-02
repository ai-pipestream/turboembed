//! The steps from the words of a document to its country and its converted
//! money (#5091, #5083), as a client asks for them: which steps a request
//! gets, what decides the currency of an amount, and what the answer has
//! when a date, a rate or the file of rates is missing.

#![cfg(feature = "full")]

use crate::common;
#[path = "document_region/fixture.rs"]
mod fixture;
#[path = "document_region/stress.rs"]
mod stress;
#[path = "document_region/written_dollars.rs"]
mod written_dollars;

use turbo_kserve::proto::result::{
    AnalyzePipelineRequest, CurrencySource, LayerErrorKind, LayerWireStatus, MoneyConversion, MoneyCurrency,
};

use common::refusal;
use fixture::{
    answer, ask, converted, entities, evidence, home, ids, into, layer, least, money, rates, reasons, request, rows,
    serve, used, votes,
};

/// Made-up rates, units of each currency for one euro.
const RATES: &str = "Date,USD,AUD,NZD,GBP\n2011-01-28,2,4,5,N/A\n2011-01-27,1.6,1.25,2,0.5\n";

const COUNTRY: &str = "turbo-geo:document-country";
const MONEY: &str = "turbo-numeric:document-money";
const CONVERTED: &str = "turbo-numeric:converted-money";

/// A made-up report from one country, with its date.
const REPORT: &str = "27 January 2011\n\nQueensland was under water. Farmers in Tasmania sent hay, and Perth sent \
                      nurses. Australia set A$900 aside. Each Australian household gets $50, and a shop in \
                      Norway gave \u{20AC}8.";

#[tokio::test]
async fn a_report_from_one_country_gives_its_places_its_country_and_its_money() {
    let (s, mut c) = serve(Some(RATES)).await;
    let req = AnalyzePipelineRequest { money_conversion: into("EUR"), ..request(REPORT, &[COUNTRY, CONVERTED]) };
    let (doc, _) = ask(&mut c, req).await;
    assert_eq!(
        entities(&doc, ""),
        [
            "Queensland location AU",
            "Tasmania location AU",
            "Perth location -",
            "Australia location AU",
            "Australian nationality AU",
            "Norway location NO",
        ]
    );
    assert_eq!(votes(&doc), ["AU 0.82 true 5/5", "NO 0.18 false 1/1"]);
    assert_eq!(
        money(&doc, ""),
        ["A$900 = 900 AUD (written 1)", "$50 = 50 AUD (document 0.8)", "\u{20AC}8 = 8 EUR (written 1)",]
    );
    assert_eq!(
        converted(&doc),
        [
            "A$900 = 720 EUR (written 1) from AUD at 0.8 of 2011-01-27",
            "$50 = 40 EUR (document 0.8) from AUD at 0.8 of 2011-01-27",
            "\u{20AC}8 = 8 EUR (written 1) from EUR at 1 of 2011-01-27",
        ]
    );
    assert_eq!(used(&doc), "EUR 2011-01-27 document, 3/0/0/0");
    s.stop().await;
}

/// The list a request names is run as if it had named what it reads from.
#[tokio::test]
async fn a_step_brings_the_steps_it_reads_from() {
    const TOKENS: &str = "turbo-tokenize:uax29-untyped";
    let (s, mut c) = serve(Some(RATES)).await;
    let plain = |steps: &[&str]| request(REPORT, steps);
    let conversion = |steps: &[&str]| AnalyzePipelineRequest { money_conversion: into("EUR"), ..plain(steps) };
    let given = |request| AnalyzePipelineRequest { money_currency: home("AU"), ..request };
    let named = [TOKENS, "turbo-geo:names", "turbo-geo:countries"];
    let voted = [&named[..], &["turbo-geo:geocode", COUNTRY]].concat();
    let dated = ["turbo-numeric:temporal", "turbo-numeric:document-date", MONEY, CONVERTED];
    let cases = [
        (plain(&["turbo-geo:countries"]), plain(&named)),
        (plain(&["turbo-geo:geocode"]), plain(&voted[..4])),
        (plain(&[COUNTRY]), plain(&voted)),
        (plain(&[MONEY]), plain(&[&voted[..], &[MONEY]].concat())),
        (conversion(&[CONVERTED]), conversion(&[&voted[..], &dated].concat())),
        // With a home country the amounts read no countries.
        (given(conversion(&[CONVERTED])), given(conversion(&dated))),
    ];
    for (short, long) in cases {
        let steps = short.steps.clone();
        let ((short, _), (long, _)) = (ask(&mut c, short).await, ask(&mut c, long).await);
        assert_eq!(rows(&short), rows(&long), "{steps:?}");
    }
    let (doc, _) = ask(&mut c, given(plain(&[MONEY]))).await;
    assert_eq!(ids(&doc), ["turbo:money", "turbo:money-sources"]);
    let guess = Some(MoneyCurrency { home_country: "AU".into(), least_source: CurrencySource::Vote as i32 });
    let (doc, _) = ask(&mut c, AnalyzePipelineRequest { money_currency: guess, ..plain(&[MONEY]) }).await;
    assert!(ids(&doc).contains(&"turbo:country-evidence".to_owned()));
    s.stop().await;
}

/// What decides the currency of a bare `$`, by what the text has and what
/// the request says.
#[tokio::test]
async fn the_strongest_evidence_of_the_level_decides_a_bare_sign() {
    const SHOP: &str = "The shop asks $50.";
    const NAMES: &str = "Queensland and New South Wales grow it. Australia sells it, and Tasmania buys it, for $50.";
    const DATELINE: &str = "OTTAWA, Jan 27 - The shop asks $50.";
    const BOTH: &str = "Australia and Canada share the cost. Australia and Canada pay $50.";
    const AGAINST: &str =
        "Queensland and New South Wales grow it. Australia sells it, and Tasmania buys it, for US$50.";
    let (vote, dateline) = (least(CurrencySource::Vote), least(CurrencySource::Dateline));
    let au_vote = Some(MoneyCurrency { home_country: "AU".into(), least_source: CurrencySource::Vote as i32 });
    let written = least(CurrencySource::Written);
    let cases = [
        (SHOP, None, "$50 = 50 USD (default 0)"),
        (SHOP, home("AU"), "$50 = 50 AUD (given 0.9)"),
        (SHOP, home("GB"), "$50 = 50 USD (default 0)"),
        ("It sells for 50 rupees.", home("PK"), "50 rupees = 50 PKR (given 0.9)"),
        ("It sells for 50 rupees.", home("AU"), "50 rupees = 50 INR (default 0)"),
        (SHOP, vote.clone(), "$50 = 50 USD (default 0)"),
        // The names of a text decide only when the request lets them.
        (NAMES, None, "$50 = 50 USD (default 0)"),
        (NAMES, dateline.clone(), "$50 = 50 USD (default 0)"),
        (NAMES, vote.clone(), "$50 = 50 AUD (vote 1 4)"),
        (NAMES, home("CA"), "$50 = 50 CAD (given 0.9)"),
        (DATELINE, None, "$50 = 50 USD (default 0)"),
        (DATELINE, dateline, "$50 = 50 CAD (dateline 0.7)"),
        (DATELINE, vote.clone(), "$50 = 50 CAD (dateline 0.7)"),
        (DATELINE, au_vote, "$50 = 50 AUD (given 0.9)"),
        (BOTH, vote.clone(), "$50 = 50 USD (default 0)"),
        (AGAINST, vote, "US$50 = 50 USD (written 1)"),
        (AGAINST, written, "US$50 = 50 USD (written 1)"),
    ];
    let (s, mut c) = serve(None).await;
    for (text, currency, want) in cases {
        let case = format!("{text} {currency:?}");
        let (doc, _) =
            ask(&mut c, AnalyzePipelineRequest { money_currency: currency, ..request(text, &[MONEY]) }).await;
        assert_eq!(money(&doc, ""), [want], "{case}");
    }
    s.stop().await;
}

/// One foreign price says nothing of the others where the names of the text do
/// not agree, and a home country goes before both.
#[tokio::test]
async fn the_other_amounts_decide_when_the_names_agree() {
    const MILL: &str = "The Australian mill cost A$12 million. It is in Perth. ";
    let (s, mut c) = serve(None).await;
    for (rest, currency, want) in [
        ("The firm will spend $45 million.", None, "AUD (document 0.8)"),
        ("The firm will spend $45 million in Ohio.", None, "USD (default 0)"),
        ("The firm will spend $45 million in Ohio.", home("US"), "USD (given 0.9)"),
        ("The firm will spend $45 million in Ohio.", home("NZ"), "NZD (given 0.9)"),
        ("The firm will spend $45 million.", least(CurrencySource::Given), "USD (default 0)"),
        // A sign of another country that is no place.
        ("The Fed will spend $45 million.", None, "USD (default 0)"),
    ] {
        let text = format!("{MILL}{rest}");
        let request = AnalyzePipelineRequest { money_currency: currency, ..request(&text, &[MONEY]) };
        let (doc, _) = ask(&mut c, request).await;
        assert_eq!(money(&doc, "")[1], format!("$45 million = 45000000 {want}"), "{text}");
    }
    // A sentence that names the country is in every story of a foreign firm.
    let retailer = "Canadian retailer Orex of Ottawa rose to C$142.10. Delve added $3.20.";
    let (doc, _) = ask(&mut c, request(retailer, &[MONEY])).await;
    assert_eq!(money(&doc, "")[1], "$3.20 = 3.20 USD (default 0)");
    s.stop().await;
}

/// `Australia's` is one token.
#[tokio::test]
async fn a_name_before_an_apostrophe_reads_back() {
    let (s, mut c) = serve(None).await;
    let (doc, _) = ask(&mut c, request("Australia's government paid A$5 million.", &[COUNTRY, MONEY])).await;
    assert_eq!(entities(&doc, ""), ["Australia location AU"]);
    s.stop().await;
}

#[tokio::test]
async fn an_even_vote_has_no_winner_and_a_text_without_a_place_no_vote() {
    let (s, mut c) = serve(None).await;
    let (doc, _) = ask(&mut c, request("Australia and Canada share the cost.", &[COUNTRY])).await;
    assert_eq!(votes(&doc), ["AU 0.50 false 1/1", "CA 0.50 false 1/1"]);
    let (doc, _) = ask(&mut c, request("The shop is shut.", &[COUNTRY])).await;
    assert_eq!((entities(&doc, ""), votes(&doc)), (vec![], vec![]));
    assert_eq!(evidence(&doc), (None, vec![], ""));
    let (doc, _) = ask(&mut c, request("OTTAWA, Jan 27 - The shop is shut.", &[COUNTRY])).await;
    assert_eq!(evidence(&doc).0.as_deref(), Some("CA"));
    s.stop().await;
}

/// An amount is converted when its currency has the evidence the request
/// asks for, and the others are counted.
#[tokio::test]
async fn a_guess_is_converted_only_when_the_request_asks_for_guesses() {
    const TEXT: &str =
        "27 January 2011. A shop sold it. Australia, Queensland, Tasmania and New South Wales paid $50 or \u{20AC}8.";
    let (s, mut c) = serve(Some(RATES)).await;
    let eur = |least_source: CurrencySource| {
        Some(MoneyConversion { target_currency: "EUR".into(), least_source: least_source as i32, ..Default::default() })
    };
    const EUR: &str = "\u{20AC}8 = 8 EUR (written 1) from EUR at 1 of 2011-01-27";
    const VOTED: &str = "$50 = 40 EUR (vote 1 4) from AUD at 0.8 of 2011-01-27";
    const USUAL: &str = "$50 = 31.25 EUR (default 0) from USD at 0.625 of 2011-01-27";
    let vote = || least(CurrencySource::Vote);
    let cases = [
        (None, into("EUR"), vec![EUR], "1/0/1/0"),
        (vote(), into("EUR"), vec![VOTED, EUR], "2/0/0/0"),
        (vote(), eur(CurrencySource::Given), vec![EUR], "1/0/1/0"),
        (None, eur(CurrencySource::Default), vec![USUAL, EUR], "2/0/0/0"),
    ];
    for (money_currency, money_conversion, want, counts) in cases {
        let case = format!("{money_currency:?} {money_conversion:?}");
        let req = AnalyzePipelineRequest { money_currency, money_conversion, ..request(TEXT, &[CONVERTED]) };
        let (doc, _) = ask(&mut c, req).await;
        assert_eq!(converted(&doc), want, "{case}");
        assert_eq!(used(&doc), format!("EUR 2011-01-27 document, {counts}"), "{case}");
    }
    // Every amount is converted when the money step may take the default.
    let (money_currency, money_conversion) = (least(CurrencySource::Default), into("EUR"));
    let bare = request("27 January 2011. It cost $50.", &[CONVERTED]);
    let (doc, _) = ask(&mut c, AnalyzePipelineRequest { money_currency, money_conversion, ..bare }).await;
    assert_eq!(converted(&doc), [USUAL]);
    s.stop().await;
}

/// The date is the document's, then the request's, and without either no
/// amount is converted: the rate of today is wrong for an old document.
#[tokio::test]
async fn the_date_and_the_rate_of_a_conversion_or_why_there_is_none() {
    const TEXT: &str = "The farm sold \u{20AC}8 of hay and GBP 5 of milk.";
    let (s, mut c) = serve(Some(RATES)).await;
    let dated = format!("{TEXT} It was 27 January 2011.");
    let conversion = |target: &str, date: &str, round: bool| MoneyConversion {
        target_currency: target.into(),
        date_for_undated: date.into(),
        round_to_minor_unit: round,
        ..Default::default()
    };
    let published =
        |date: &str| MoneyConversion { publication_date: date.into(), ..conversion("USD", "2011-01-27", false) };
    const HAY: &str = "\u{20AC}8 = 12.8 USD (written 1) from EUR at 1.6 of 2011-01-27";
    const MILK: &str = "GBP 5 = 16 USD (written 1) from GBP at 3.2 of 2011-01-27";
    let cases = [
        (TEXT, conversion("USD", "", false), vec![], "USD - none, 0/0/0/2"),
        (TEXT, conversion("USD", "2011-01-27", false), vec![HAY, MILK], "USD 2011-01-27 request, 2/0/0/0"),
        // The date of the document goes before the one of the request.
        (&dated, conversion("USD", "2011-01-28", false), vec![HAY, MILK], "USD 2011-01-27 document, 2/0/0/0"),
        // And the day of publication before both.
        (
            &dated,
            published("2011-01-28"),
            vec!["\u{20AC}8 = 16 USD (written 1) from EUR at 2 of 2011-01-28"],
            "USD 2011-01-28 publication, 1/1/0/0",
        ),
        // The table has no pound on the 28th, and no day in 2012 or 2010.
        (
            TEXT,
            conversion("USD", "2011-01-28", false),
            vec!["\u{20AC}8 = 16 USD (written 1) from EUR at 2 of 2011-01-28"],
            "USD 2011-01-28 request, 1/1/0/0",
        ),
        (TEXT, conversion("USD", "2012-01-27", false), vec![], "USD 2012-01-27 request, 0/2/0/0"),
        (TEXT, conversion("USD", "2010-01-27", false), vec![], "USD 2010-01-27 request, 0/2/0/0"),
        // A Sunday has the rates of the Friday before it.
        (
            TEXT,
            conversion("EUR", "2011-01-30", false),
            vec!["\u{20AC}8 = 8 EUR (written 1) from EUR at 1 of 2011-01-28"],
            "EUR 2011-01-30 request, 1/1/0/0",
        ),
        // Seven yen and the like: a currency the table does not have.
        (TEXT, conversion("JPY", "2011-01-27", false), vec![], "JPY 2011-01-27 request, 0/2/0/0"),
    ];
    for (text, money_conversion, want, row) in cases {
        let case = format!("{money_conversion:?}");
        let req = AnalyzePipelineRequest { money_conversion: Some(money_conversion), ..request(text, &[CONVERTED]) };
        let (doc, _) = ask(&mut c, req).await;
        assert_eq!(
            (converted(&doc), used(&doc).as_str()),
            (want.iter().map(|w| w.to_string()).collect(), row),
            "{case}"
        );
        // The amounts of the text are there in each case.
        assert_eq!(money(&doc, "").len(), 2, "{case}");
    }
    let round = |on| AnalyzePipelineRequest {
        money_conversion: Some(conversion("GBP", "2011-01-27", on)),
        ..request("It cost US$1.", &[CONVERTED])
    };
    let mut amounts = Vec::new();
    for on in [false, true] {
        amounts.extend(converted(&ask(&mut c, round(on)).await.0));
    }
    assert_eq!(
        amounts,
        [
            "US$1 = 0.3125 GBP (written 1) from USD at 0.3125 of 2011-01-27",
            "US$1 = 0.31 GBP (written 1) from USD at 0.3125 of 2011-01-27",
        ]
    );
    s.stop().await;
}

#[tokio::test]
async fn without_the_file_of_rates_the_conversion_fails_and_the_other_steps_answer() {
    let (s, mut c) = serve(None).await;
    let req = AnalyzePipelineRequest { money_conversion: into("EUR"), ..request(REPORT, &[COUNTRY, CONVERTED]) };
    let (doc, _, failures) = answer(&mut c, req).await;
    assert_eq!(
        failures,
        ["step 'turbo-numeric:converted-money' failed: the server has no exchange rates; its operator gives it a \
          file of them with --exchange-rates"]
    );
    for (id, instance) in [("turbo:money", "converted"), ("turbo:money-rates", "")] {
        let failed = layer(&doc, id, instance);
        assert_eq!(failed.status, LayerWireStatus::Failed as i32, "{id}");
        let error = failed.error.as_ref().unwrap();
        assert_eq!(error.kind, LayerErrorKind::Unconfigured as i32, "{id}");
        assert_eq!(error.turbo_code, turbo_kserve::api::TURBO_E_INVALID_STATE, "{id}");
        assert_eq!(error.annotator, CONVERTED, "{id}");
        assert!(failed.annotations.is_empty());
    }
    assert_eq!((votes(&doc).len(), money(&doc, "").len()), (2, 3));
    s.stop().await;
}

#[tokio::test]
async fn a_request_the_steps_cannot_run_is_refused_with_its_field() {
    let (s, mut c) = serve(Some(RATES)).await;
    let conversion = |target: &str, date: &str, least_source: i32| {
        Some(MoneyConversion {
            target_currency: target.into(),
            date_for_undated: date.into(),
            least_source,
            ..Default::default()
        })
    };
    let published = |date: &str| {
        Some(MoneyConversion { target_currency: "EUR".into(), publication_date: date.into(), ..Default::default() })
    };
    let currency = |home: &str, least_source: i32| Some(MoneyCurrency { home_country: home.into(), least_source });
    let cases = [
        (CONVERTED, None, None, "turbo-numeric:converted-money requires money_conversion"),
        (MONEY, None, into("EUR"), "money_conversion is set but the steps do not include"),
        (CONVERTED, None, conversion("", "", 0), "money_conversion.target_currency must be an ISO 4217 code"),
        (CONVERTED, None, conversion("euro", "", 0), "money_conversion.target_currency must be an ISO 4217 code"),
        (CONVERTED, None, conversion("EUR", "27/1/2011", 0), "money_conversion.date_for_undated must be a date"),
        (CONVERTED, None, conversion("EUR", "2011-02-30", 0), "money_conversion.date_for_undated must be a date"),
        (CONVERTED, None, published("27 January 2011"), "money_conversion.publication_date must be a date"),
        (CONVERTED, None, published("-2011-01-01"), "money_conversion.publication_date must be a date"),
        (CONVERTED, None, published("+12011-01-01"), "money_conversion.publication_date must be a date"),
        (CONVERTED, None, conversion("EUR", "-2011-01-01", 0), "money_conversion.date_for_undated must be a date"),
        // Codes are in capital letters, those of a currency and a country.
        (CONVERTED, None, conversion("eur", "", 0), "money_conversion.target_currency must be an ISO 4217 code"),
        (MONEY, currency("au", 0), None, "money_currency.home_country must be the ISO 3166-1 code"),
        (MONEY, currency("ZZ", 0), None, "money_currency.home_country must be the ISO 3166-1 code"),
        (MONEY, currency("UK", 0), None, "the code of the United Kingdom is GB"),
        (CONVERTED, None, conversion("EUR", "", 99), "money_conversion.least_source is no CurrencySource"),
        (MONEY, currency("A1", 0), None, "money_currency.home_country must be the ISO 3166-1 code"),
        (MONEY, currency("Australia", 0), None, "money_currency.home_country must be the ISO 3166-1 code"),
        (MONEY, currency("", 99), None, "money_currency.least_source is no CurrencySource"),
        (COUNTRY, currency("AU", 0), None, "money_currency is set but no step of the request"),
        ("turbo-numeric:money", currency("AU", 0), None, "money_currency is set but no step of the request"),
    ];
    for (step, money_currency, money_conversion, want) in cases {
        let req = AnalyzePipelineRequest { money_currency, money_conversion, ..request(REPORT, &[step]) };
        let refused = c.analyze_document_progressive(req).await.expect_err(want);
        assert_eq!(refusal(&refused), (tonic::Code::InvalidArgument, turbo_kserve::api::TURBO_E_INVALID_ARGUMENT));
        assert!(refused.message().contains(want), "{want}: {refused:?}");
    }
    s.stop().await;
}

/// `US` is a country and `us` is not, so the steps read the text before
/// its case is folded, and answer in the source text.
#[tokio::test]
async fn a_folded_text_gives_the_same_answer() {
    const FOLD: &str = "turbo:normalize:case-fold";
    let (s, mut c) = serve(Some(RATES)).await;
    let text = REPORT.replace("Each", "Tell us all, gro\u{DF} or small, how each");
    let req = |steps: &[&str]| AnalyzePipelineRequest {
        money_conversion: into("EUR"),
        money_currency: least(CurrencySource::Vote),
        ..request(&text, steps)
    };
    let (plain, _) = ask(&mut c, req(&[COUNTRY, CONVERTED])).await;
    let (folded, _) = ask(&mut c, req(&[FOLD, COUNTRY, CONVERTED])).await;
    assert_eq!(entities(&folded, ""), entities(&plain, ""));
    assert_eq!(votes(&folded), votes(&plain));
    assert_eq!(money(&folded, ""), money(&plain, ""));
    assert_eq!(converted(&folded), converted(&plain));
    assert_eq!(converted(&plain).len(), 3);
    // A normalizer behind the fold works on the text with its case for the
    // money step alone too: here it makes the full-width sign a `$`.
    let wide = request("The shop asks \u{FF04}50.", &[FOLD, "turbo:normalize:unicode-form", MONEY]);
    let (one, _) = ask(&mut c, AnalyzePipelineRequest { money_currency: home("AU"), ..wide }).await;
    assert_eq!(money(&one, ""), ["\u{FF04}50 = 50 AUD (given 0.9)"]);
    // The amounts are stored on the source text, so what reads them behind
    // the step finds them there.
    assert_eq!(layer(&one, "turbo:money", "").native_view, Some(0));
    assert_eq!(layer(&one, "turbo:money-sources", "").native_view, Some(0));
    // The amounts wait for the countries, whatever the order of the list.
    let late = request("The Australian mill cost A$12. In Perth a pole cost $5.", &[FOLD, MONEY, COUNTRY]);
    let (doc, _) = ask(&mut c, late).await;
    assert_eq!(money(&doc, "")[1], "$5 = 5 AUD (document 0.8)");
    s.stop().await;
}

/// The plain money step in the list does not make each `$` a US dollar.
#[tokio::test]
async fn a_conversion_beside_the_plain_money_step_reads_the_evidence() {
    const PLAIN: &str = "turbo-numeric:money";
    let (s, mut c) = serve(Some(RATES)).await;
    let ask_for = |text: &str, steps: &[&str], money_currency| AnalyzePipelineRequest {
        money_currency,
        money_conversion: into("EUR"),
        ..request(text, steps)
    };
    let (alone, _) = ask(&mut c, ask_for(REPORT, &[CONVERTED], None)).await;
    assert_eq!(converted(&alone)[1], "$50 = 40 EUR (document 0.8) from AUD at 0.8 of 2011-01-27");
    for steps in [&[PLAIN, CONVERTED][..], &[CONVERTED, "money"], &[PLAIN, MONEY, CONVERTED, PLAIN]] {
        let (doc, _) = ask(&mut c, ask_for(REPORT, steps, None)).await;
        assert_eq!(rows(&doc), rows(&alone), "{steps:?}");
    }
    let shop = "27 January 2011. The shop asks $50.";
    let (doc, _) = ask(&mut c, ask_for(shop, &[PLAIN, CONVERTED], None)).await;
    assert_eq!(used(&doc), "EUR 2011-01-27 document, 0/0/1/0");
    let (doc, _) = ask(&mut c, ask_for(shop, &[PLAIN, CONVERTED], home("AU"))).await;
    assert_eq!(converted(&doc), ["$50 = 40 EUR (given 0.9) from AUD at 0.8 of 2011-01-27"]);
    // A stored graph with the amounts takes no second money step, this one
    // neither.
    let (_, graph) = ask(&mut c, request(shop, &[PLAIN])).await;
    let again = AnalyzePipelineRequest { initial_graph: graph, ..ask_for("", &[PLAIN, CONVERTED], None) };
    let refused = c.analyze_document_progressive(again).await.expect_err("two money steps");
    let message = refused.message();
    assert!(message.contains(PLAIN) && message.contains("both write turbo:money"), "{refused:?}");
    assert!(!message.contains(MONEY), "a step the request does not have: {refused:?}");
    s.stop().await;
}

/// The amounts of a stored graph have their currencies, and a home country
/// cannot change them.
#[tokio::test]
async fn a_home_country_is_refused_for_the_amounts_of_a_stored_graph() {
    let (s, mut c) = serve(Some(RATES)).await;
    let (_, graph) = ask(&mut c, request("27 January 2011. The shop asks $50.", &["turbo-numeric:money"])).await;
    for steps in [&[CONVERTED][..], &["turbo-numeric:money", CONVERTED]] {
        let next = AnalyzePipelineRequest {
            initial_graph: graph.clone(),
            money_conversion: into("EUR"),
            money_currency: home("AU"),
            ..request("", steps)
        };
        let refused = c.analyze_document_progressive(next).await.expect_err("the amounts are read");
        assert!(refused.message().contains("initial_graph has the amounts already"), "{steps:?} {refused:?}");
    }
    s.stop().await;
}

/// The typed result says why a bare `$` has no currency.
#[tokio::test]
async fn the_names_of_each_country_are_in_the_typed_result() {
    let (s, mut c) = serve(None).await;
    for (text, dateline, names, origin) in [
        ("Australians in Perth paid A$40. Perth and the Fed ask $65.", None, vec!["AU 3/2+0-0", "US 0/0+1-0"], ""),
        ("PERTH, March 4 (Reuters) - Orex rose to A$14 from $9.", Some("AU"), vec!["AU 1/1+0-0"], "agency"),
        (
            "PERTH, Australia - It rained in Dunedin, Auckland, Wellington and Hamilton. It cost $9.",
            None,
            vec!["AU 2/1+0-0", "CA 0/0+0-1", "NZ 3/1+0-0"],
            "abroad",
        ),
        ("The shop asks $65.", None, vec![], ""),
    ] {
        let (doc, _) = ask(&mut c, request(text, &[MONEY])).await;
        let names = names.iter().map(|n: &&str| n.to_string()).collect();
        assert_eq!(evidence(&doc), (dateline.map(str::to_owned), names, origin), "{text}");
        assert!(money(&doc, "").last().unwrap().ends_with("USD (default 0)"), "{text}");
    }
    s.stop().await;
}

/// Each amount without a currency has one reason, also where it is converted.
#[tokio::test]
async fn an_undecided_amount_says_why() {
    let (s, mut c) = serve(Some(RATES)).await;
    let (written, every) = (CurrencySource::Written, CurrencySource::Default);
    let mut convert = into("EUR").unwrap();
    (convert.least_source, convert.publication_date) = (every as i32, "2011-01-27".into());
    for (text, currency, why) in [
        ("It cost $5.", None, "none_written"),
        ("It cost $5, then A$5.", None, "bare_first"),
        ("It cost A$5, NZ$6 and $7.", None, "written_disagree"),
        ("It cost US$5 and $7.", None, "only_us_dollars"),
        ("It cost A$5 ($4).", None, "said_twice"),
        ("It cost A$5 and $4.", None, "places"),
        ("It cost A$5 and $4 in Canada.", None, "other_country CA"),
        ("PERTH (Reuters) - It cost $4.", None, "agency"),
        ("PERTH, Australia - It cost $4.", None, "foreign_dateline"),
        ("It cost $4 pesos.", home("AU"), "words"),
        ("It cost $4.", home("DE"), "home_country"),
        ("PERTH (Reuters) - It cost A$5 and $4.", least(written), "least_source"),
    ] {
        let ask_for = AnalyzePipelineRequest {
            money_currency: currency.clone(),
            money_conversion: Some(convert.clone()),
            ..request(text, &[CONVERTED])
        };
        let (doc, _) = ask(&mut c, ask_for).await;
        assert_eq!((reasons(&doc, ""), reasons(&doc, "converted")), (vec![why.into()], vec![why.into()]), "{text}");
        let deciding = if why == "least_source" { written } else { CurrencySource::Document };
        let of = rates(&doc);
        assert_eq!((of.least_source, of.least_deciding_source), (every as i32, Some(deciding as i32)), "{text}");
    }
    s.stop().await;
}

/// The amounts of a stored graph are converted once.
#[tokio::test]
async fn a_second_conversion_of_a_stored_graph_is_refused() {
    let (s, mut c) = serve(Some(RATES)).await;
    let first = AnalyzePipelineRequest { money_conversion: into("USD"), ..request(REPORT, &[CONVERTED]) };
    let (_, graph) = ask(&mut c, first).await;
    let next =
        AnalyzePipelineRequest { initial_graph: graph, money_conversion: into("EUR"), ..request("", &[CONVERTED]) };
    let refused = c.analyze_document_progressive(next).await.expect_err("the amounts are converted");
    assert!(refused.message().contains("both write turbo:money@converted"), "{refused:?}");
    s.stop().await;
}

/// A second request on a stored graph reads the layers it has.
#[tokio::test]
async fn a_stored_graph_gives_the_next_request_its_layers() {
    let (s, mut c) = serve(Some(RATES)).await;
    let vote = least(CurrencySource::Vote);
    let first = AnalyzePipelineRequest { money_currency: vote.clone(), ..request(REPORT, &[MONEY]) };
    let (stored, graph) = ask(&mut c, first).await;
    let steps = ["turbo-numeric:temporal", CONVERTED];
    let next = AnalyzePipelineRequest { initial_graph: graph, money_conversion: into("EUR"), ..request("", &steps) };
    let (doc, _) = ask(&mut c, next).await;
    assert_eq!(money(&doc, ""), money(&stored, ""));
    assert_eq!(votes(&doc), votes(&stored));
    assert_eq!(converted(&doc).len(), 3);
    assert_eq!(converted(&doc)[1], "$50 = 40 EUR (document 0.8) from AUD at 0.8 of 2011-01-27");
    s.stop().await;
}

/// The layers of a stored graph are read as those of the same request are:
/// the countries, what decided a currency, and entities of another step.
#[tokio::test]
async fn each_stored_layer_is_read() {
    const TEXT: &str = "27 January 2011. The Australian mill cost A$12. In Perth a pole cost $5.";
    let (s, mut c) = serve(Some(RATES)).await;
    let next = |graph, steps: &[&str], money_conversion| AnalyzePipelineRequest {
        initial_graph: graph,
        money_conversion,
        ..request("", steps)
    };
    let (_, graph) = ask(&mut c, request(TEXT, &[COUNTRY])).await;
    let (doc, _) = ask(&mut c, next(graph, &[MONEY], None)).await;
    assert_eq!(money(&doc, "")[1], "$5 = 5 AUD (document 0.8)");
    // A bare sign without evidence is left out.
    let (_, graph) = ask(&mut c, request("A pole cost $5 in Ohio. It was 27 January 2011.", &[MONEY])).await;
    let (doc, _) = ask(&mut c, next(graph, &[CONVERTED], into("EUR"))).await;
    assert_eq!(used(&doc), "EUR 2011-01-27 document, 0/0/1/0");
    // Also when the plain step read the amounts, which says of none how sure
    // it is.
    let plain = "It was 27 January 2011. Two poles cost $5 and A$5.";
    let (_, graph) = ask(&mut c, request(plain, &["turbo-numeric:money"])).await;
    let (doc, _) = ask(&mut c, next(graph, &[CONVERTED], into("EUR"))).await;
    assert_eq!(used(&doc), "EUR 2011-01-27 document, 1/0/1/0");
    assert_eq!(converted(&doc), ["A$5 = 4 EUR from AUD at 0.8 of 2011-01-27"]);
    assert_eq!(rates(&doc).least_deciding_source, None);
    // The country step leaves the entities of the document as they are.
    let (_, graph) = ask(&mut c, request(TEXT, &["turbo-tokenize:uax29-untyped", "turbo-geo:names"])).await;
    let (doc, _) = ask(&mut c, next(graph, &["turbo-geo:countries"], None)).await;
    assert_eq!(entities(&doc, ""), ["Perth location -"]);
    assert_eq!(entities(&doc, "countries"), ["Australian nationality AU", "Perth location -"]);
    s.stop().await;
}

/// The merged layer has the names that are places. A nationality word and a
/// doubtful name stay in the layer of the country step.
#[tokio::test]
async fn the_merged_entities_have_no_nationality_and_no_doubtful_name() {
    let (s, mut c) = serve(None).await;
    let text = "Reading is fun for an Australian. Norway paid $50.";
    let steps = ["turbo-tokenize:uax29-untyped", "turbo-geo:countries", "turbo-namefind:rule-entities"];
    let (doc, _) = ask(&mut c, request(text, &steps)).await;
    assert_eq!(entities(&doc, ""), ["Norway location -", "$50 money -"]);
    let own = entities(&doc, "countries");
    assert_eq!(own, ["Reading location -", "Australian nationality AU", "Norway location NO"]);
    s.stop().await;
}
