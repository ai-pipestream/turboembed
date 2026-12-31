//! Deliberate counterexamples, separate from any held-out estimate (#5131).
//! The writer's intended currencies are part of each invented story.
use super::*;
use turbo_kserve::proto::result::typed_annotation::Value;

struct Story {
    name: &'static str,
    text: &'static str,
    origin: &'static str,
    host: &'static str,
    amounts: [(&'static str, &'static str); 2],
}

const STORIES: [Story; 6] = [
    Story {
        name: "wire without credit",
        text: "PERTH, Dec 24 - Shares of miner Orex rose 2 percent to A$14.20. Iron ore, the main export of Australia, rose to $118 a tonne.",
        origin: "US",
        host: "AU",
        amounts: [("A$14.20", "AUD"), ("$118", "USD")],
    },
    Story {
        name: "two foreign sentences",
        text: "Shares rose in Toronto. Canadian retailer Orex closed at C$142.10. Apple added $3.20.",
        origin: "US",
        host: "US",
        amounts: [("C$142.10", "CAD"), ("$3.20", "USD")],
    },
    Story {
        name: "US price",
        text: "The Texas grocer raised prices in Dallas. Milk is US$3.10. Bread is $4.50.",
        origin: "US",
        host: "US",
        amounts: [("US$3.10", "USD"), ("$4.50", "USD")],
    },
    Story {
        name: "local sign-off",
        text: "Sydney shops sell fruit for A$10. Australian pears cost $5.\n(Reporting by Jane Doe; Editing by John Roe)",
        origin: "AU",
        host: "AU",
        amounts: [("A$10", "AUD"), ("$5", "AUD")],
    },
    Story {
        name: "two bare prices",
        text: "The shop in Sydney asks $50. The one in Dallas asks $35.",
        origin: "AU",
        host: "US",
        amounts: [("$50", "AUD"), ("$35", "USD")],
    },
    Story {
        name: "missing origin",
        text: "PERTH, Dec 24 - The ticket costs $8. Visitors paid US$6 last year.",
        origin: "",
        host: "AU",
        amounts: [("$8", "AUD"), ("US$6", "USD")],
    },
];

#[tokio::test]
async fn what_each_country_setting_converts() {
    use CurrencySource::{Dateline, Document, Given, Vote, Written};
    let (server, mut client) = serve(Some("Date,USD,AUD,CAD,NZD\n2026-12-24,2,4,3,5\n")).await;
    let mut totals = [[0; 3]; 7];
    let mut mistakes = Vec::new();
    for story in STORIES {
        let settings = [
            ("written", "", Written),
            ("origin", story.origin, Given),
            ("host", story.host, Given),
            ("incorrect", "NZ", Given),
            ("document", "", Document),
            ("dateline", "", Dateline),
            ("vote", "", Vote),
        ];
        for (counts, (policy, home, least)) in totals.iter_mut().zip(settings) {
            let req = AnalyzePipelineRequest {
                money_currency: Some(MoneyCurrency { home_country: home.into(), least_source: least as i32 }),
                money_conversion: Some(MoneyConversion {
                    target_currency: "EUR".into(),
                    publication_date: "2026-12-24".into(),
                    ..Default::default()
                }),
                ..request(story.text, &[CONVERTED])
            };
            let (doc, _) = ask(&mut client, req).await;
            let source = &layer(&doc, "turbo:money", "").annotations;
            let results = &layer(&doc, "turbo:money", "converted").annotations;
            let r = rates(&doc);
            if policy == "document" {
                match story.name {
                    "US price" => assert_eq!(reasons(&doc, ""), ["only_us_dollars"]),
                    "local sign-off" => assert_eq!(reasons(&doc, ""), ["agency"]),
                    _ => {}
                }
            }
            assert_eq!(source.len(), 2);
            assert_eq!(r.converted as usize, results.len());
            assert_eq!(r.left_out + r.converted, 2);
            for (row, (words, intended)) in source.iter().zip(story.amounts) {
                assert_eq!(fixture::words(&doc, row), words);
                let Some(Value::Money(m)) = &row.value else { panic!("no amount") };
                let answer = results.iter().find(|converted| converted.spans == row.spans);
                if m.currency_source == Some(CurrencySource::Default as i32) {
                    assert!(m.undecided.is_some() && answer.is_none());
                    counts[2] += 1;
                } else {
                    let Some(Value::Money(conversion)) = &answer.unwrap().value else { panic!("no conversion") };
                    assert_eq!(conversion.source_currency.as_deref(), Some(m.currency.as_str()));
                    assert_eq!(conversion.currency, "EUR");
                    if m.currency != intended && matches!(policy, "document" | "origin" | "host") {
                        mistakes.push((story.name, policy, words, m.currency.clone()));
                    }
                    counts[usize::from(m.currency != intended)] += 1;
                }
            }
        }
    }
    server.stop().await;
    // A baseline of known mistakes. Revisit the table in docs/currency-evaluation.md
    // when a policy changes or a counterexample is fixed.
    assert_eq!(
        mistakes,
        [
            ("wire without credit", "host", "$118", "AUD".to_owned()),
            ("wire without credit", "document", "$118", "AUD".to_owned()),
            ("two foreign sentences", "document", "$3.20", "CAD".to_owned()),
            ("two bare prices", "origin", "$35", "AUD".to_owned()),
            ("two bare prices", "host", "$50", "USD".to_owned()),
        ]
    );
    // Correct conversions, wrong conversions, abstentions, in settings order.
    assert_eq!(totals, [[5, 0, 7], [10, 1, 1], [10, 2, 0], [5, 7, 0], [5, 2, 5], [6, 2, 4], [6, 2, 4]]);
}
