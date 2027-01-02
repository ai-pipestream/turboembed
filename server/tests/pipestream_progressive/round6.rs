//! End-to-end gRPC progressive pipeline regression tests for external
//! `GraphCell` text/prov overrides over paired `#/body` `FieldKey` +
//! `FieldValueItem` leaves, overlapping `Group` and child `Text` `GraphData`
//! box deduplication, and unparented `CodeItem` attachments across
//! `GraphCell.item_ref`, `TableItem` `TableCell.ref`, and
//! `PictureItem.tabular_chart` `TableCell.ref`.

use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis_layers::{KeyValuePairs, LayoutBoxes};
use turbo_kserve::proto::result::{
    AnalyzePipelineRequest, DocumentGraphRequest, InspectDocumentGraphRequest, OffsetMode, TypedResultOptions,
};
use turbo_kserve::results::document::codecs;

use crate::pipestream_progressive::common;
use crate::pipestream_progressive::fixtures::{Wire, prov_bbox, ref_msg, run_progressive};

fn push_wrapped_text(
    doc: &mut Wire,
    tag: u32,
    self_ref: &str,
    parent: Option<&str>,
    lbl: i32,
    txt: &str,
    prov: Option<&[u8]>,
) {
    doc.msg(7, |bt| {
        bt.msg(tag, |v| {
            v.msg(1, |base| {
                base.str_val(1, self_ref).int32(4, 1).int32(6, lbl).str_val(8, txt).str_val(9, txt);
                if let Some(p) = parent {
                    base.bytes_val(2, &ref_msg(p));
                }
                if let Some(pr) = prov {
                    base.bytes_val(7, pr);
                }
            });
            if tag == 8 {
                v.str_val(2, "text");
            }
        });
    });
}

fn push_code_with_attachments(
    doc: &mut Wire,
    self_ref: &str,
    parent: &str,
    code: &str,
    caption: Option<&str>,
    footnote: Option<&str>,
) {
    doc.msg(7, |bt| {
        bt.msg(4, |c| {
            c.str_val(1, self_ref)
                .bytes_val(2, &ref_msg(parent))
                .int32(4, 1)
                .int32(6, 5)
                .str_val(8, code)
                .str_val(9, code)
                .str_val(19, "sql");
            if let Some(cap) = caption {
                c.bytes_val(14, &ref_msg(cap));
            }
            if let Some(foot) = footnote {
                c.bytes_val(16, &ref_msg(foot));
            }
        });
    });
}

fn append_round6_groups_and_texts(doc: &mut Wire) {
    doc.msg(6, |g| {
        g.str_val(1, "#/groups/0")
            .bytes_val(2, &ref_msg("#/body"))
            .bytes_val(3, &ref_msg("#/texts/2"))
            .int32(4, 1)
            .int32(7, 4);
    });

    let grp_leaf_box = prov_bbox(1, 20.0, 80.0, 120.0, 98.0, 1);
    push_wrapped_text(doc, 6, "#/texts/0", Some("#/body"), 27, "Customer", None);
    push_wrapped_text(doc, 8, "#/texts/1", Some("#/body"), 28, "", None);
    push_wrapped_text(doc, 6, "#/texts/2", Some("#/groups/0"), 17, "SharedClause", Some(&grp_leaf_box));

    push_code_with_attachments(
        doc,
        "#/texts/3",
        "#/key_value_items/0",
        "SELECT 10;",
        Some("#/texts/4"),
        Some("#/texts/5"),
    );
    push_wrapped_text(doc, 6, "#/texts/4", Some("#/texts/3"), 1, "Listing 10: KV SQL", None);
    push_wrapped_text(doc, 6, "#/texts/5", Some("#/texts/3"), 8, "KV SQL footnote", None);

    push_code_with_attachments(doc, "#/texts/6", "#/tables/0", "SELECT 20;", Some("#/texts/7"), Some("#/texts/8"));
    push_wrapped_text(doc, 6, "#/texts/7", Some("#/texts/6"), 1, "Listing 20: Table SQL", None);
    push_wrapped_text(doc, 6, "#/texts/8", Some("#/texts/6"), 8, "Table SQL footnote", None);

    push_code_with_attachments(doc, "#/texts/9", "#/pictures/0", "SELECT 30;", Some("#/texts/10"), Some("#/texts/11"));
    push_wrapped_text(doc, 6, "#/texts/10", Some("#/texts/9"), 1, "Listing 30: Chart SQL", None);
    push_wrapped_text(doc, 6, "#/texts/11", Some("#/texts/9"), 8, "Chart SQL footnote", None);
}

fn append_round6_graphs_table_and_chart(doc: &mut Wire) {
    let box_k = prov_bbox(1, 20.0, 20.0, 100.0, 38.0, 1);
    let box_v = prov_bbox(1, 110.0, 20.0, 220.0, 38.0, 1);

    doc.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").bytes_val(2, &ref_msg("#/body")).int32(4, 1).int32(6, 13).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1)
                    .int32(2, 0)
                    .str_val(3, "Customer")
                    .bytes_val(5, &box_k)
                    .bytes_val(6, &ref_msg("#/texts/0"));
            });
            g.msg(1, |c| {
                c.int32(1, 2)
                    .int32(2, 1)
                    .str_val(3, "Acme Corp")
                    .bytes_val(5, &box_v)
                    .bytes_val(6, &ref_msg("#/texts/1"));
            });
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 2).bytes_val(6, &ref_msg("#/groups/0"));
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 3).str_val(3, "GroupTag");
            });
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 4).str_val(3, "QueryRef");
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 5).bytes_val(6, &ref_msg("#/texts/3"));
            });
            for (s, d) in [(0, 1), (2, 3), (4, 5)] {
                g.msg(2, |l| {
                    l.int32(1, 1).int32(2, s).int32(3, d);
                });
            }
        });
    });

    doc.msg(11, |fm| {
        fm.str_val(1, "#/form_items/0").bytes_val(2, &ref_msg("#/body")).int32(4, 1).int32(6, 9).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 0).bytes_val(6, &ref_msg("#/texts/2"));
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 1).str_val(3, "LeafTag");
            });
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 0).int32(3, 1);
            });
        });
    });

    doc.msg(9, |tbl| {
        tbl.str_val(1, "#/tables/0").bytes_val(2, &ref_msg("#/body")).int32(4, 1).int32(6, 21).msg(12, |td| {
            td.int32(2, 1).int32(3, 2);
            td.msg(1, |c| {
                c.int32(2, 1).int32(3, 1).int32(4, 0).int32(6, 0).str_val(8, "ColA").bool_val(9, true);
            });
            td.msg(1, |c| {
                c.int32(2, 1).int32(3, 1).int32(4, 0).int32(6, 1).bytes_val(13, &ref_msg("#/texts/6"));
            });
        });
    });

    doc.msg(8, |pic| {
        pic.str_val(1, "#/pictures/0").bytes_val(2, &ref_msg("#/body")).int32(4, 1).int32(6, 2).msg(5, |meta| {
            meta.msg(5, |tc| {
                tc.str_val(3, "SQL Metrics").msg(4, |td| {
                    td.int32(2, 1).int32(3, 2);
                    td.msg(1, |c| {
                        c.int32(2, 1).int32(3, 1).int32(4, 0).int32(6, 0).str_val(8, "Metric").bool_val(9, true);
                    });
                    td.msg(1, |c| {
                        c.int32(2, 1).int32(3, 1).int32(4, 0).int32(6, 1).bytes_val(13, &ref_msg("#/texts/9"));
                    });
                });
            });
        });
    });
}

fn build_round6_doc(leaf_graph_first: bool) -> Vec<u8> {
    let mut doc = Wire::default();
    doc.str_val(1, "DoclingDocument").str_val(3, "round6-overrides-and-attachments.pdf");
    doc.msg(5, |body| {
        body.str_val(1, "#/body").int32(4, 1);
        let refs: &[&str] = if leaf_graph_first {
            &[
                "#/form_items/0",
                "#/key_value_items/0",
                "#/texts/0",
                "#/texts/1",
                "#/groups/0",
                "#/tables/0",
                "#/pictures/0",
            ]
        } else {
            &[
                "#/texts/0",
                "#/texts/1",
                "#/groups/0",
                "#/key_value_items/0",
                "#/form_items/0",
                "#/tables/0",
                "#/pictures/0",
            ]
        };
        for r in refs {
            body.bytes_val(3, &ref_msg(r));
        }
    });
    append_round6_groups_and_texts(&mut doc);
    append_round6_graphs_table_and_chart(&mut doc);
    doc.b
}

#[tokio::test(flavor = "multi_thread")]
async fn progressive_graph_overrides_overlapping_group_boxes_and_cell_ref_attachments_round_trip() {
    let (server, mut client) = common::serve().await;
    let steps: Vec<String> = [
        "turbo:normalize:whitespace",
        "turbo-structure:project",
        "turbo-structure:project-layout",
        "turbo-sentdetect:rules",
        "turbo-tokenize:uax29-untyped",
        "turbo:subwords",
        "turbo:structure-boundaries",
        "turbo:layout-boundaries",
        "turbo:weigh-layout-boundaries",
        "turbo:chunker",
        "turbo:chunk-citations",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();

    for leaf_graph_first in [false, true] {
        let (complete, _) = run_progressive(
            &mut client,
            AnalyzePipelineRequest {
                doc_id: format!("pipestream-round6-{leaf_graph_first}"),
                offsets: OffsetMode::Utf8 as i32,
                model: common::NAME.into(),
                steps: steps.clone(),
                typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: true }),
                pipestream_document: build_round6_doc(leaf_graph_first),
                ..Default::default()
            },
        )
        .await;

        let rt = client
            .round_trip_document_graph(DocumentGraphRequest { graph: complete.graph.clone(), pii_output: None })
            .await
            .unwrap()
            .into_inner();
        assert!(rt.layers.iter().any(|l| l.layer == "turbo:key-value-pairs"));
        assert!(rt.layers.iter().any(|l| l.layer == "turbo:layout-boxes"));

        let inspected = client
            .inspect_document_graph(InspectDocumentGraphRequest {
                doc_id: format!("pipestream-round6-{leaf_graph_first}"),
                graph: complete.graph.to_vec(),
                view: 0,
                offsets: OffsetMode::Utf8 as i32,
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        let _ = client.round_trip_typed_document(inspected).await.unwrap();

        let imported = import(&DocumentGraph::from_bytes(&complete.graph).unwrap(), codecs()).unwrap();
        let src = imported.source();
        for once in [
            "Customer",
            "Acme Corp",
            "Listing 10: KV SQL",
            "KV SQL footnote",
            "Listing 20: Table SQL",
            "Table SQL footnote",
            "Listing 30: Chart SQL",
            "Chart SQL footnote",
        ] {
            assert_eq!(src.matches(once).count(), 1, "leaf_graph_first={leaf_graph_first} once={once} src={src:?}");
        }

        let kv = imported.get::<KeyValuePairs>().unwrap();
        let mut pairs: Vec<(&str, &str)> =
            kv.pairs().iter().map(|p| (&src[p.key.range()], &src[p.value.range()])).collect();
        pairs.sort_unstable();
        assert_eq!(
            pairs,
            vec![
                ("Customer", "Acme Corp"),
                ("QueryRef", "SELECT 10;"),
                ("SharedClause", "GroupTag"),
                ("SharedClause", "LeafTag"),
            ]
        );

        let boxes = imported.get::<LayoutBoxes>().unwrap();
        let mut box_texts: Vec<&str> = boxes.iter().map(|b| &src[b.span.range()]).collect();
        box_texts.sort_unstable();
        assert_eq!(box_texts, vec!["Acme Corp", "Customer", "SharedClause"]);
    }
    server.stop().await;
}
