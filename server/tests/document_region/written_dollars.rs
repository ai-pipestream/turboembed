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
