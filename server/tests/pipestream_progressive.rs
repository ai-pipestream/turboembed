//! End-to-end gRPC tests for `AnalyzePipelineRequest.pipestream_document`
//! across `AnalyzeDocumentProgressive`, `RoundTripDocumentGraph`,
//! `InspectDocumentGraph`, and `RoundTripTypedDocument` in UTF-8, UTF-16, and
//! Unicode code-point offset modes.

#![cfg(feature = "full")]

use crate::common;
#[path = "pipestream_progressive/document_limit.rs"]
mod document_limit;
#[path = "pipestream_progressive/fixtures.rs"]
mod fixtures;
#[path = "pipestream_progressive/round2.rs"]
mod round2;
#[path = "pipestream_progressive/round3.rs"]
mod round3;
#[path = "pipestream_progressive/round4.rs"]
mod round4;
#[path = "pipestream_progressive/round5.rs"]
mod round5;
#[path = "pipestream_progressive/round6.rs"]
mod round6;
#[path = "pipestream_progressive/source_items.rs"]
mod source_items;
#[path = "pipestream_progressive/table_sentences.rs"]
mod table_sentences;

use std::time::Instant;

use tonic::Code;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis_layers::{ChunkTableHeaders, Chunks, LayoutBoxes};
use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
use turbo_kserve::proto::result::{
    AnalyzePipelineRequest, ChunkBudget, DocumentGraphRequest, InputBinding, InspectDocumentGraphRequest, OffsetMode,
    PiiOutputOptions, StructureBlock, StructureBlockKind, StructureSeed, TypedResultOptions,
};
use turbo_kserve::results::document::codecs;
use turbo_structure::pipestream::{ParseIdentity, seed_document};

use fixtures::{Wire, bbox_msg, prov_bbox, ref_msg, run_progressive, sample_pipestream_document};

#[tokio::test(flavor = "multi_thread")]
async fn default_profile_derives_parse_identity_binding_and_honors_explicit_binding() {
    let (server, mut client) = common::serve().await;
    let payload = sample_pipestream_document(true);

    let expected_parse = ParseIdentity {
        producer: "grparse".into(),
        options_digest: "opt-digest-a".into(),
        settings_digest: "set-digest-b".into(),
        build: "2026.12.0".into(),
    };
    let want_id = expected_parse.artifact_id().unwrap();
    let want_digest = expected_parse.digest_hex().unwrap().into_bytes();

    let (complete, receipt) = run_progressive(
        &mut client,
        AnalyzePipelineRequest {
            doc_id: "pipestream-default-v1".into(),
            profile: "default-v1".into(),
            model: common::NAME.into(),
            pipestream_document: payload.clone(),
            typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: true }),
            ..Default::default()
        },
    )
    .await;

    let receipt_binding = receipt.input.unwrap().binding.expect("derived InputBinding on receipt");
    assert_eq!(receipt_binding.parse_artifact_id, want_id);
    assert_eq!(receipt_binding.parse_artifact_digest, want_digest);
    assert_eq!(receipt_binding.parse_artifact_digest.len(), 64);

    let typed = complete.typed.expect("typed result");
    assert_eq!(typed.input.unwrap().binding.as_ref(), Some(&receipt_binding));

    // Caller-supplied binding overrides derived ParseIdentity binding.
    let explicit = InputBinding {
        source_revision: "git-sha-42".into(),
        parse_artifact_id: "caller/override".into(),
        parse_artifact_digest: vec![0x55; 32],
    };
    let (_, override_receipt) = run_progressive(
        &mut client,
        AnalyzePipelineRequest {
            doc_id: "pipestream-explicit-binding".into(),
            profile: "minimal-v1".into(),
            binding: Some(explicit.clone()),
            pipestream_document: payload,
            ..Default::default()
        },
    )
    .await;
    assert_eq!(override_receipt.input.unwrap().binding, Some(explicit));
    server.stop().await;
}

fn assert_chunk_headers_and_locator(
    graph_bytes: &[u8],
    locator: &turbo_structure::pipestream::PipestreamLocator,
    mode: OffsetMode,
) {
    let imported = import(&DocumentGraph::from_bytes(graph_bytes).unwrap(), codecs()).unwrap();
    let chunks = imported.get::<Chunks>().unwrap();
    let headers = imported.get::<ChunkTableHeaders>().unwrap();
    let mut saw_table_header = false;
    for (ix, c_span) in chunks.spans.iter() {
        let hits = locator.locate(c_span);
        assert!(!hits.is_empty(), "chunk {c_span:?} must map back to at least one self_ref");
        if chunks.level[ix.get()] == 0
            && hits.iter().any(|h| h.item.self_ref == "#/tables/0" && h.item.cell.is_some_and(|c| c.row >= 1))
        {
            for h in headers.for_chunk(ix.get() as u32) {
                assert!(h.header_prefix.contains("Metric"), "{:?}", h.header_prefix);
                saw_table_header = true;
            }
        }
    }
    assert!(saw_table_header, "expected ChunkTableHeaders on data-row chunk in {mode:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn full_pipeline_round_trips_all_seeded_layers_and_offset_modes() {
    let (server, mut client) = common::serve().await;
    let payload = sample_pipestream_document(true);
    let (_, locator) = seed_document(&payload).unwrap();

    let steps: Vec<String> = [
        "turbo:normalize:whitespace",
        "turbo-structure:project",
        "turbo-structure:project-layout",
        "turbo-sentdetect:rules",
        "turbo-tokenize:uax29-untyped",
        "turbo:subwords",
        "turbo-geo:names",
        "turbo-pii:pii",
        "turbo:structure-boundaries",
        "turbo:layout-boundaries",
        "turbo:weigh-layout-boundaries",
        "turbo:chunker",
        "turbo:table-headers",
        "turbo:chunk-citations",
        "turbo:chunk-vectors",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();

    let full_pii = Some(PiiOutputOptions { full_text: true, ..Default::default() });
    for (mode, want_zurich_len) in [(OffsetMode::Utf8, 7u32), (OffsetMode::Utf16, 6u32), (OffsetMode::CodePoint, 6u32)]
    {
        let (complete, _) = run_progressive(
            &mut client,
            AnalyzePipelineRequest {
                doc_id: format!("pipestream-{mode:?}"),
                offsets: mode as i32,
                model: common::NAME.into(),
                steps: steps.clone(),
                pii_output: full_pii,
                chunk_budget: Some(ChunkBudget { max_tokens: 18, target_tokens: 10, size_weight: 0 }),
                typed_result: Some(TypedResultOptions { view: 0, offsets: mode as i32, chunk_text: true }),
                pipestream_document: payload.clone(),
                ..Default::default()
            },
        )
        .await;

        let rt = client
            .round_trip_document_graph(DocumentGraphRequest { graph: complete.graph.clone(), pii_output: full_pii })
            .await
            .unwrap()
            .into_inner();
        for required in [
            "turbo:structure",
            "turbo:tables",
            "turbo:layout-boxes",
            "turbo:source-items",
            "turbo:key-value-pairs",
            "turbo:boilerplate<turbo:structure>",
            "turbo:chunk-table-headers",
            "turbo:chunk-citations",
            "turbo:entities",
            "turbo:pii",
            "turbo:embeddings<turbo:chunks>",
        ] {
            assert!(rt.layers.iter().any(|l| l.layer == required), "missing layer {required} in {:?}", rt.layers);
        }

        let inspected = client
            .inspect_document_graph(InspectDocumentGraphRequest {
                doc_id: format!("pipestream-{mode:?}"),
                graph: complete.graph.to_vec(),
                view: 0,
                offsets: mode as i32,
                pii_output: full_pii,
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        let validated = client.round_trip_typed_document(inspected).await.unwrap().into_inner();

        let ent_layer = validated.layers.iter().find(|l| l.id == "turbo:entities").unwrap();
        let zurich = ent_layer
            .annotations
            .iter()
            .find(|a| a.spans.first().is_some_and(|s| s.end - s.start == want_zurich_len))
            .unwrap_or_else(|| panic!("expected Zürich entity width {want_zurich_len} in {mode:?}"));
        assert_eq!(zurich.spans[0].end - zurich.spans[0].start, want_zurich_len);
        assert_chunk_headers_and_locator(&complete.graph, &locator, mode);
    }
    server.stop().await;
}

fn build_table_bomb_and_bbox_overflow() -> (Vec<u8>, Vec<u8>) {
    let mut table_bomb = Wire::default();
    table_bomb.msg(5, |b| {
        b.str_val(1, "#/body");
        for i in 0..100 {
            b.bytes_val(3, &ref_msg(&format!("#/tables/{i}")));
        }
    });
    for i in 0..100 {
        table_bomb.msg(9, |t| {
            t.str_val(1, &format!("#/tables/{i}")).int32(6, 21).msg(12, |d| {
                d.int32(2, 1000).int32(3, 1000);
            });
        });
    }
    let mut bbox_overflow = Wire::default();
    bbox_overflow.msg(12, |entry| {
        entry.int32(1, 1).msg(2, |pg| {
            pg.msg(1, |sz| {
                sz.f64_val(1, 612.0).f64_val(2, 1.0e38);
            })
            .int32(3, 1);
        });
    });
    bbox_overflow.msg(5, |b| {
        b.str_val(1, "#/body").bytes_val(3, &ref_msg("#/tables/0"));
    });
    bbox_overflow.msg(9, |t| {
        t.str_val(1, "#/tables/0")
            .int32(6, 21)
            .msg(7, |p| {
                p.int32(1, 1);
            })
            .msg(12, |d| {
                d.int32(2, 1).int32(3, 1).msg(1, |c| {
                    c.int32(4, 0)
                        .int32(6, 0)
                        .str_val(8, "overflow")
                        .bytes_val(1, &bbox_msg(10.0, -20.0, 100.0, -3.0e38, 2));
                });
            });
    });
    (table_bomb.b, bbox_overflow.b)
}

#[tokio::test(flavor = "multi_thread")]
async fn refuses_conflicting_inputs_and_malformed_pipestream_documents_naming_field_21() {
    let (server, mut client) = common::serve().await;
    let valid = sample_pipestream_document(false);

    let seed = StructureSeed {
        text: "hello".into(),
        blocks: vec![StructureBlock {
            kind: StructureBlockKind::Paragraph as i32,
            start: 0,
            end: 5,
            level: 0,
            parent: None,
        }],
    };
    let mut cycle = Wire::default();
    cycle.msg(5, |b| {
        b.str_val(1, "#/body").bytes_val(3, &ref_msg("#/groups/0"));
    });
    cycle.msg(6, |g| {
        g.str_val(1, "#/groups/0").bytes_val(3, &ref_msg("#/groups/0"));
    });

    let (table_bomb, bbox_overflow) = build_table_bomb_and_bbox_overflow();
    let t0 = Instant::now();
    let bomb_err = match seed_document(&table_bomb) {
        Err(e) => e,
        Ok(_) => panic!("expected table budget refusal"),
    };
    let bomb_elapsed = t0.elapsed();
    assert!(
        matches!(
            &bomb_err,
            turbo_structure::pipestream::PipestreamError::Invalid { self_ref, detail }
                if self_ref == "#/tables/2" && detail.contains("2000000")
        ),
        "expected upfront #/tables/2 budget refusal, got {bomb_err:?}"
    );
    assert!(bomb_elapsed.as_millis() < 1_000, "table budget check took {bomb_elapsed:?} (expected < 1000 ms)");

    let mut remap_clear = Wire::default();
    remap_clear.msg(5, |b| {
        b.str_val(1, "#/body").bytes_val(3, &ref_msg("#/texts/0"));
    });
    remap_clear.msg(7, |bt| {
        bt.msg(6, |ti| {
            ti.msg(1, |base| {
                base.str_val(1, "#/texts/0")
                    .bytes_val(2, &ref_msg("#/body"))
                    .int32(4, 1)
                    .int32(6, 17)
                    .str_val(8, "1. AA BB CC")
                    .str_val(9, "AA BB CC")
                    .msg(7, |p| {
                        p.int32(1, 1).bytes_val(2, &bbox_msg(5.0, 10.0, 25.0, 30.0, 1)).msg(3, |cs| {
                            cs.int32(2, 2);
                        });
                    })
                    .msg(7, |p| {
                        p.int32(1, 2).bytes_val(2, &bbox_msg(30.0, 10.0, 130.0, 30.0, 1)).msg(3, |cs| {
                            cs.int32(1, 3).int32(2, 8);
                        });
                    });
            });
        });
    });

    let mut span_overflow = Wire::default();
    span_overflow.msg(5, |b| {
        b.str_val(1, "#/body").bytes_val(3, &ref_msg("#/tables/0"));
    });
    span_overflow.msg(9, |t| {
        t.str_val(1, "#/tables/0").int32(6, 21).msg(12, |d| {
            d.int32(2, 1).int32(3, 1).msg(1, |c| {
                c.int32(4, i32::MAX).int32(5, i32::MIN).int32(6, 0).str_val(8, "overflow");
            });
        });
    });

    let bad_req = |f: fn(&mut AnalyzePipelineRequest)| {
        let mut r = AnalyzePipelineRequest { pipestream_document: valid.clone(), ..Default::default() };
        f(&mut r);
        r
    };
    let cases = [
        (bad_req(|r| r.text = "conflict".into()), "text"),
        (bad_req(|r| r.source_bytes = b"conflict".to_vec()), "source_bytes"),
        (bad_req(|r| r.initial_graph = vec![1, 2, 3]), "initial_graph"),
        (
            AnalyzePipelineRequest { structure_seed: Some(seed), pipestream_document: valid, ..Default::default() },
            "structure_seed",
        ),
        (AnalyzePipelineRequest { pipestream_document: vec![0x1A, 0x09, b'x'], ..Default::default() }, "wire error"),
        (AnalyzePipelineRequest { pipestream_document: cycle.b, ..Default::default() }, "#/groups/0"),
        (AnalyzePipelineRequest { pipestream_document: table_bomb, ..Default::default() }, "#/tables/2"),
        (AnalyzePipelineRequest { pipestream_document: bbox_overflow, ..Default::default() }, "#/tables/0"),
        (AnalyzePipelineRequest { pipestream_document: remap_clear.b, ..Default::default() }, "#/texts/0"),
        (AnalyzePipelineRequest { pipestream_document: span_overflow.b, ..Default::default() }, "#/tables/0"),
    ];

    for (req, want) in cases {
        let rpc_start = Instant::now();
        let status = match client.analyze_document_progressive(req).await {
            Err(s) => s,
            Ok(_) => panic!("expected refusal containing {want:?}"),
        };
        if want == "#/tables/2" {
            let rpc_elapsed = rpc_start.elapsed();
            assert!(
                rpc_elapsed.as_millis() < 2_000,
                "table bomb RPC refusal took {rpc_elapsed:?} (expected < 2000 ms)"
            );
        }
        assert_eq!(status.code(), Code::InvalidArgument);
        assert!(status.message().contains(want), "expected {want:?} in {:?}", status.message());
        assert_eq!(
            status.metadata().get("turbo-code").and_then(|v| v.to_str().ok()),
            Some(TURBO_E_INVALID_ARGUMENT.to_string().as_str())
        );
        assert_eq!(status.metadata().get("turbo-field").and_then(|v| v.to_str().ok()), Some("21"));
    }
    server.stop().await;
}

fn build_concatenated_unplaced_wire() -> Vec<u8> {
    let mut chunk_a = Wire::default();
    chunk_a.str_val(1, "DoclingDocument").str_val(3, "merged-progressive.pdf");
    chunk_a.msg(12, |entry| {
        entry.int32(1, 1).msg(2, |pg| {
            pg.msg(1, |sz| {
                sz.f64_val(1, 612.0).f64_val(2, 800.0);
            })
            .int32(3, 1);
        });
    });
    chunk_a.msg(4, |o| {
        o.str_val(1, "application/pdf").uint64(2, 0x1122_3344);
    });
    chunk_a.msg(29, |pi| {
        pi.str_val(1, "grparse").str_val(2, "opt-chunk-a");
    });
    chunk_a.msg(5, |body| {
        body.str_val(1, "#/body").bytes_val(3, &ref_msg("#/texts/0"));
    });
    chunk_a.msg(7, |bt| {
        bt.msg(6, |ti| {
            ti.msg(1, |base| {
                base.str_val(1, "#/texts/0").int32(4, 1).int32(6, 17);
            })
            .msg(1, |base| {
                base.str_val(8, "Café 🚀 lead paragraph.").str_val(9, "Café 🚀 lead paragraph.");
            });
        });
    });
    chunk_a.msg(9, |tbl| {
        tbl.str_val(1, "#/tables/0")
            .int32(4, 1)
            .int32(6, 21)
            .bytes_val(7, &prov_bbox(1, 40.0, 100.0, 560.0, 260.0, 1))
            .msg(12, |d| {
                d.int32(2, 1);
                d.msg(1, |c| {
                    c.int32(4, 0).int32(6, 0).str_val(8, "ColAlpha").bool_val(9, true);
                });
            })
            .msg(12, |d| {
                d.int32(3, 2);
                d.msg(1, |c| {
                    c.int32(4, 0).int32(6, 1).str_val(8, "ColBeta").bool_val(9, true);
                });
                d.msg(12, |uc| {
                    uc.str_val(8, "Unplaced audit 🚀 footnote").bytes_val(1, &bbox_msg(60.0, 720.0, 340.0, 700.0, 2));
                });
            });
    });

    let mut chunk_b = Wire::default();
    chunk_b.msg(4, |o| {
        o.str_val(3, "merged-progressive.pdf").str_val(4, "s3://bucket/merged-progressive.pdf");
    });
    chunk_b.msg(29, |pi| {
        pi.str_val(3, "set-chunk-b").str_val(4, "2026.12.2");
    });
    chunk_b.msg(5, |body| {
        body.int32(4, 1).bytes_val(3, &ref_msg("#/tables/0"));
    });

    let mut wire = chunk_a.b;
    wire.extend_from_slice(&chunk_b.b);
    wire
}

#[tokio::test(flavor = "multi_thread")]
async fn concatenated_merge_from_payload_and_unplaced_table_cells_round_trip_progressive() {
    let (server, mut client) = common::serve().await;
    let wire = build_concatenated_unplaced_wire();

    let (seeded_doc, locator) = seed_document(&wire).expect("merged document seeds");
    let t0_items = locator.items_for_ref("#/tables/0");
    assert_eq!(t0_items.len(), 3, "expected 2 placed cells + 1 unplaced cell for #/tables/0");
    let unplaced_item = t0_items[2];
    assert_eq!(&seeded_doc.source()[unplaced_item.span.range()], "Unplaced audit 🚀 footnote");
    assert_eq!(unplaced_item.container_ref.as_deref(), Some("#/tables/0"));
    // Round-trip astral rocket inside unplaced cell via item_utf16_to_source.
    let rocket_hit = locator
        .try_locate(turbo_analysis::Span::new(
            unplaced_item.span.start + "Unplaced audit ".len() as u32,
            unplaced_item.span.start + "Unplaced audit 🚀".len() as u32,
        ))
        .unwrap();
    assert_eq!(rocket_hit.len(), 1);
    assert_eq!(
        locator.item_utf16_to_source(unplaced_item, rocket_hit[0].utf16.0, rocket_hit[0].utf16.1).unwrap(),
        rocket_hit[0].source_span,
    );

    let want_parse = ParseIdentity {
        producer: "grparse".into(),
        options_digest: "opt-chunk-a".into(),
        settings_digest: "set-chunk-b".into(),
        build: "2026.12.2".into(),
    };

    let (complete, receipt) = run_progressive(
        &mut client,
        AnalyzePipelineRequest {
            doc_id: "pipestream-merged-unplaced".into(),
            profile: "minimal-v1".into(),
            pipestream_document: wire,
            typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf16 as i32, chunk_text: false }),
            ..Default::default()
        },
    )
    .await;

    let binding = receipt.input.unwrap().binding.expect("merged ParseIdentity binding");
    assert_eq!(binding.parse_artifact_id, want_parse.artifact_id().unwrap());
    assert_eq!(binding.parse_artifact_digest, want_parse.digest_hex().unwrap().into_bytes());

    let typed = complete.typed.expect("typed projection");
    assert!(typed.raw_text.contains("Café 🚀 lead paragraph."));
    assert!(typed.raw_text.contains("ColAlpha"));
    assert!(typed.raw_text.contains("ColBeta"));
    assert!(typed.raw_text.contains("Unplaced audit 🚀 footnote"));

    let imported = import(&DocumentGraph::from_bytes(&complete.graph).unwrap(), codecs()).unwrap();
    let boxes = imported.get::<LayoutBoxes>().unwrap();
    let u_box = boxes.covering_at(unplaced_item.span.start).expect("unplaced cell layout box");
    assert_eq!((u_box.page, u_box.x0, u_box.y0, u_box.x1, u_box.y1), (1, 60.0, 80.0, 340.0, 100.0));

    server.stop().await;
}
