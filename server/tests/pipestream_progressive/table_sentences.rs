//! Rule sentences over a normalized seeded document end at table rows, and
//! only there: prose wrapped across lines stays one sentence whether or not
//! the document also holds a table.

use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis_layers::Sentences;
use turbo_kserve::proto::result::AnalyzePipelineRequest;
use turbo_kserve::results::document::codecs;

use crate::pipestream_progressive::common;
use crate::pipestream_progressive::fixtures::{Wire, ref_msg, run_progressive, text_item};

const WRAPPED: &str = "The quick brown fox jumps over\nthe lazy dog and keeps running\nfor a while longer.";

fn wrapped_prose_document(with_table: bool) -> Vec<u8> {
    let mut doc = Wire::default();
    doc.str_val(1, "DoclingDocument").str_val(2, "1.9.0").str_val(3, "wrapped.pdf");
    doc.msg(5, |body| {
        body.str_val(1, "#/body").int32(4, 1);
        body.bytes_val(3, &ref_msg("#/texts/0"));
        if with_table {
            body.bytes_val(3, &ref_msg("#/texts/1")).bytes_val(3, &ref_msg("#/tables/0"));
        }
    });
    doc.bytes_val(7, &text_item(6, "#/texts/0", 17, 1, WRAPPED, None, None));
    if with_table {
        doc.bytes_val(7, &text_item(6, "#/texts/1", 17, 1, "Figures below", None, None));
        doc.msg(9, |tbl| {
            tbl.str_val(1, "#/tables/0").int32(4, 1).int32(6, 21).msg(12, |d| {
                d.int32(2, 2).int32(3, 2);
                for (r, c, txt) in [(0, 0, "Metric"), (0, 1, "Value"), (1, 0, "Uptime"), (1, 1, "99 pct")] {
                    d.msg(1, |cell| {
                        cell.int32(2, 1).int32(3, 1).int32(4, r).int32(6, c).str_val(8, txt);
                    });
                }
            });
        });
    }
    doc.b
}

async fn rule_sentences(client: &mut common::Analysis, steps: &[&str], with_table: bool) -> Vec<String> {
    let (complete, _) = run_progressive(
        client,
        AnalyzePipelineRequest {
            doc_id: format!("wrapped-{with_table}-{}", steps.len()),
            steps: steps.iter().map(|s| (*s).to_owned()).collect(),
            pipestream_document: wrapped_prose_document(with_table),
            ..Default::default()
        },
    )
    .await;
    let doc = import(&DocumentGraph::from_bytes(&complete.graph).unwrap(), codecs()).unwrap();
    let sentences = doc.get::<Sentences>().expect("rule sentences");
    sentences.spans.iter().map(|(_, s)| doc.source()[s.range()].to_owned()).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn wrapped_prose_stays_one_sentence_beside_a_table_under_normalize() {
    let (server, mut client) = common::serve().await;
    let steps = ["turbo:normalize", "turbo-sentdetect:rules"];

    let alone = rule_sentences(&mut client, &steps, false).await;
    assert_eq!(alone, vec![WRAPPED]);

    let beside = rule_sentences(&mut client, &steps, true).await;
    assert_eq!(beside, vec![WRAPPED, "Figures below", "| Metric | Value |", "| Uptime | 99 pct |"]);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn table_rows_end_sentences_under_the_paragraph_whitespace_normalizer() {
    let (server, mut client) = common::serve().await;
    let steps = ["turbo:normalize:whitespace", "turbo-sentdetect:rules"];

    let beside = rule_sentences(&mut client, &steps, true).await;
    assert_eq!(beside, vec![WRAPPED, "Figures below", "| Metric | Value |", "| Uptime | 99 pct |"]);
    server.stop().await;
}
