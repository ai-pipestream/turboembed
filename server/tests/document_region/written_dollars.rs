//! Written currencies survive extraction and conversion even when a
//! different home country is supplied.

use super::{AnalyzePipelineRequest, CONVERTED, ask, converted, home, into, money, request, serve};

#[tokio::test]
async fn every_written_dollar_has_its_own_row_and_rate() {
    let (s, mut c) = serve(Some("Date,USD,AUD,CAD\n2011-01-27,2,4,5\n")).await;
    let text = "27 January 2011\n\nIt cost $A40, $US40 million, CDN$40 and $20 for a child.";
    let req = AnalyzePipelineRequest {
        money_conversion: into("EUR"),
        money_currency: home("US"),
        ..request(text, &[CONVERTED])
    };
    let (doc, _) = ask(&mut c, req).await;
    assert_eq!(
        money(&doc, ""),
        [
            "$A40 = 40 AUD (written 1)",
            "$US40 million = 40000000 USD (written 1)",
            "CDN$40 = 40 CAD (written 1)",
            "$20 = 20 USD (given 0.9)"
        ]
    );
    assert_eq!(
        converted(&doc),
        [
            "$A40 = 10 EUR (written 1) from AUD at 0.25 of 2011-01-27",
            "$US40 million = 20000000 EUR (written 1) from USD at 0.5 of 2011-01-27",
            "CDN$40 = 8 EUR (written 1) from CAD at 0.2 of 2011-01-27",
            "$20 = 10 EUR (given 0.9) from USD at 0.5 of 2011-01-27"
        ]
    );
    s.stop().await;
}

#[tokio::test]
async fn a_later_prefix_cannot_qualify_a_bare_price_for_written_only_conversion() {
    let (s, mut c) = serve(Some("Date,USD,AUD,CAD\n2011-01-27,2,4,5\n")).await;
    for (country, first) in [(home("CA"), "CAD (given 0.9)"), (None, "USD (default 0)")] {
        let req = AnalyzePipelineRequest {
            money_conversion: Some(super::MoneyConversion {
                target_currency: "EUR".into(),
                least_source: super::CurrencySource::Written as i32,
                ..Default::default()
            }),
            money_currency: country,
            ..request("27 January 2011\n\nIt rose $20 to $US30.", &[CONVERTED])
        };
        let (doc, _) = ask(&mut c, req).await;
        assert_eq!(money(&doc, "")[0], format!("$20 = 20 {first}"));
        assert_eq!(converted(&doc), ["$US30 = 15 EUR (written 1) from USD at 0.5 of 2011-01-27"]);
    }
    s.stop().await;
}
