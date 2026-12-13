//! End-to-end gRPC tests for `AnalyzePipelineRequest.pipestream_document`
//! across `AnalyzeDocumentProgressive`, `RoundTripDocumentGraph`,
//! `InspectDocumentGraph`, and `RoundTripTypedDocument` in UTF-8, UTF-16, and
//! Unicode code-point offset modes.

#![cfg(feature = "full")]

mod common;

use tokio_stream::StreamExt as _;
use tonic::Code;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis_layers::{ChunkTableHeaders, Chunks};
use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::{
    AnalyzePipelineRequest, ChunkBudget, DocumentGraphRequest, DocumentGraphResponse, InputBinding,
    InspectDocumentGraphRequest, OffsetMode, PiiOutputOptions, ProcessingReceipt, StructureBlock, StructureBlockKind,
    StructureSeed, TypedResultOptions,
};
use turbo_kserve::results::document::codecs;
use turbo_structure::pipestream::{ParseIdentity, seed_document};

#[derive(Default)]
struct Wire {
    b: Vec<u8>,
}

impl Wire {
    fn varint(&mut self, mut v: u64) {
        loop {
            let mut byte = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                byte |= 0x80;
            }
            self.b.push(byte);
            if v == 0 {
                break;
            }
        }
    }

    fn tag(&mut self, field: u32, wt: u8) {
        self.varint((u64::from(field) << 3) | u64::from(wt));
    }

    fn int32(&mut self, field: u32, v: i32) -> &mut Self {
        self.tag(field, 0);
        self.varint(v as i64 as u64);
        self
    }

    fn bool_val(&mut self, field: u32, v: bool) -> &mut Self {
        self.tag(field, 0);
        self.varint(u64::from(v));
        self
    }

    fn f64_val(&mut self, field: u32, v: f64) -> &mut Self {
        self.tag(field, 1);
        self.b.extend_from_slice(&v.to_le_bytes());
        self
    }

    fn bytes_val(&mut self, field: u32, p: &[u8]) -> &mut Self {
        self.tag(field, 2);
        self.varint(p.len() as u64);
        self.b.extend_from_slice(p);
        self
    }

    fn str_val(&mut self, field: u32, s: &str) -> &mut Self {
        self.bytes_val(field, s.as_bytes())
    }

    fn msg(&mut self, field: u32, f: impl FnOnce(&mut Wire)) -> &mut Self {
        let mut sub = Wire::default();
        f(&mut sub);
        self.bytes_val(field, &sub.b)
    }
}

fn ref_msg(r: &str) -> Vec<u8> {
    let mut w = Wire::default();
    w.str_val(1, r);
    w.b
}

fn prov_bbox(page: i32, l: f64, t: f64, r: f64, b: f64, origin: i32) -> Vec<u8> {
    let mut w = Wire::default();
    if page != 0 {
        w.int32(1, page);
    }
    w.msg(2, |bb| {
        bb.f64_val(1, l).f64_val(2, t).f64_val(3, r).f64_val(4, b).int32(5, origin);
    });
    w.b
}

fn text_item(
    oneof_tag: u32,
    self_ref: &str,
    label: i32,
    layer: i32,
    text: &str,
    prov: Option<&[u8]>,
    level: Option<i32>,
) -> Vec<u8> {
    let mut w = Wire::default();
    w.msg(oneof_tag, |v| {
        v.msg(1, |base| {
            base.str_val(1, self_ref).int32(4, layer).int32(6, label).str_val(8, text).str_val(9, text);
            if let Some(p) = prov {
                base.bytes_val(7, p);
            }
        });
        if let Some(lvl) = level {
            v.int32(2, lvl);
        }
    });
    w.b
}

fn sample_pipestream_document(with_parse: bool) -> Vec<u8> {
    let mut doc = Wire::default();
    doc.str_val(1, "DoclingDocument").str_val(2, "1.9.0").str_val(3, "zurich-audit.pdf");
    doc.msg(12, |entry| {
        entry.int32(1, 1).msg(2, |pg| {
            pg.msg(1, |sz| {
                sz.f64_val(1, 612.0).f64_val(2, 800.0);
            })
            .int32(3, 1);
        });
    });
    if with_parse {
        doc.msg(29, |pi| {
            pi.str_val(1, "grparse").str_val(2, "opt-digest-a").str_val(3, "set-digest-b").str_val(4, "2026.12.0");
        });
    }
    // Reserved/extension field 30 skipped cleanly on the wire.
    doc.bytes_val(30, &[0x0A, 0x04, b's', b'k', b'i', b'p']);

    doc.msg(5, |body| {
        body.str_val(1, "#/body").int32(4, 1);
        for r in [
            "#/texts/0",
            "#/texts/1",
            "#/texts/2",
            "#/tables/0",
            "#/key_value_items/0",
            "#/field_items/0",
            "#/pictures/0",
            "#/tracks/0",
        ] {
            body.bytes_val(3, &ref_msg(r));
        }
    });
    doc.msg(13, |furn| {
        furn.str_val(1, "#/furniture")
            .int32(4, 2)
            .bytes_val(3, &ref_msg("#/texts/4"))
            .bytes_val(3, &ref_msg("#/texts/5"));
    });

    let p1_bl = prov_bbox(1, 50.0, 760.0, 520.0, 730.0, 2);
    let p1_tl = prov_bbox(1, 50.0, 120.0, 520.0, 180.0, 1);

    doc.bytes_val(7, &text_item(1, "#/texts/0", 23, 1, "Café 🚀 東京 Briefing", Some(&p1_bl), None));
    doc.bytes_val(7, &text_item(2, "#/texts/1", 20, 1, "1. Operations", Some(&p1_tl), Some(1)));
    doc.bytes_val(
        7,
        &text_item(
            6,
            "#/texts/2",
            17,
            1,
            "Zürich engineering contact alice.planted@example.com confirmed readiness.",
            Some(&p1_tl),
            None,
        ),
    );
    doc.bytes_val(7, &text_item(6, "#/texts/3", 17, 1, "Opening remarks from Zürich.", None, None));
    doc.bytes_val(7, &text_item(6, "#/texts/4", 16, 2, "INTERNAL HEADER", None, None));
    doc.bytes_val(7, &text_item(6, "#/texts/5", 15, 2, "Footer Page 1", None, None));

    doc.msg(9, |tbl| {
        tbl.str_val(1, "#/tables/0").int32(4, 1).int32(6, 21).bytes_val(7, &p1_tl).msg(12, |d| {
            d.int32(2, 3).int32(3, 2);
            for (r, c, txt, hdr) in [
                (0, 0, "Metric", true),
                (0, 1, "Q1 Value", true),
                (1, 0, "Throughput", false),
                (1, 1, "9400 rps", false),
                (2, 0, "Availability", false),
                (2, 1, "99.98 pct", false),
            ] {
                d.msg(1, |cell| {
                    cell.int32(2, 1).int32(3, 1).int32(4, r).int32(6, c).str_val(8, txt);
                    if hdr {
                        cell.bool_val(9, true);
                    }
                });
            }
        });
    });

    doc.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").int32(4, 1).int32(6, 13).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 1).str_val(3, "Owner");
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 2).str_val(3, "Platform Team");
            });
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 1).int32(3, 2);
            });
        });
    });

    doc.msg(15, |fi| {
        fi.str_val(1, "#/field_items/0").int32(4, 1).int32(6, 26).str_val(10, "Tier").str_val(16, "Production");
    });

    doc.msg(8, |pic| {
        pic.str_val(1, "#/pictures/0").int32(4, 1).int32(6, 18).msg(5, |m| {
            m.str_val(13, "System topology diagram").msg(2, |desc| {
                desc.str_val(3, "Active-active replication across two zones.");
            });
        });
    });

    doc.msg(33, |tr| {
        tr.str_val(1, "#/tracks/0")
            .int32(4, 1)
            .int32(6, 35)
            .bytes_val(3, &ref_msg("#/texts/3"))
            .msg(12, |src| {
                src.msg(1, |ts| {
                    ts.f64_val(1, 2.0).f64_val(2, 6.5).str_val(4, "Moderator");
                });
            })
            .msg(15, |media| {
                media.int32(1, 1).str_val(2, "https://cdn.example.com/briefing.mp3");
            });
    });

    doc.b
}

async fn run_progressive(
    client: &mut common::Analysis,
    req: AnalyzePipelineRequest,
) -> (DocumentGraphResponse, ProcessingReceipt) {
    let mut stream = client.analyze_document_progressive(req).await.unwrap().into_inner();
    let mut complete = None;
    let mut receipt = None;
    while let Some(ev) = stream.next().await {
        match ev.unwrap().event.unwrap() {
            Event::StepFailed(f) => panic!("step '{}' failed: {:?}", f.step_id, f.failure),
            Event::Complete(c) => complete = Some(c),
            Event::Receipt(r) => receipt = Some(r),
            Event::Started(_) | Event::LayersReady(_) => {}
        }
    }
    (complete.expect("Complete event"), receipt.expect("Receipt event"))
}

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
                chunk_budget: Some(ChunkBudget { max_tokens: 18, target_tokens: 10 }),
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

        // Import DocumentGraph and verify table header context + locator provenance on every chunk.
        let imported = import(&DocumentGraph::from_bytes(&complete.graph).unwrap(), codecs()).unwrap();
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
    server.stop().await;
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
    ];

    for (req, want) in cases {
        let status = match client.analyze_document_progressive(req).await {
            Err(s) => s,
            Ok(_) => panic!("expected refusal containing {want:?}"),
        };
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
