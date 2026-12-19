//! Regression tests for multi-page `#/body` interleaved furniture inside open
//! sections, container `BoilerplateKind` isolation, empty-text `ListItem`
//! implicit `Block::List` wrapping, linear `1-to-K` `GraphData` resolution,
//! duplicate `GraphCell.item_ref` refusal, and whitespace-inline `GraphCell`
//! `charspan` upper-bound validation.

use std::time::Instant;

use turbo_analysis::{Analyzer, Key, ModelRef, Provenance, Span, Spans, ViewId};
use turbo_analysis_layers::{
    Block, Boilerplate, BoilerplateKind, Boundaries, Chunks, Cut, KeyValuePairs, LayoutBoxes, Sentences, Structure,
    Subwords, Tokens,
};
use turbo_chunker::{Budget, Chunker, Costs, StructureBoundaries};
use turbo_structure::pipestream::{PipestreamError, ingest, seed_document};

use crate::wire_enc::{
    ProtoBuf, TextBaseSpec, enc_bbox, enc_group, enc_group_parent, enc_prov_charspan, enc_prov_page, enc_ref,
    enc_wrapped_text,
};

fn assert_invalid(bytes: &[u8], want_ref: &str, want_detail: &str) {
    let err = ingest(bytes).err().unwrap_or_else(|| panic!("expected refusal ({want_ref}: {want_detail}), got Ok"));
    match &err {
        PipestreamError::Invalid { self_ref, detail } => {
            assert!(self_ref.contains(want_ref), "expected ref {want_ref:?}, got {self_ref:?} ({detail})");
            assert!(
                detail.to_ascii_lowercase().contains(&want_detail.to_ascii_lowercase()),
                "expected {want_detail:?} in {detail:?}"
            );
        }
        other => panic!("expected PipestreamError::Invalid, got {other:?}"),
    }
}

fn append_multipage_texts(doc: &mut ProtoBuf) {
    let p1 = [enc_prov_page(1, Some(&enc_bbox(50.0, 80.0, 520.0, 120.0, 1)))];
    let p2 = [enc_prov_page(2, Some(&enc_bbox(50.0, 80.0, 520.0, 120.0, 1)))];

    doc.raw_bytes(
        7,
        &enc_wrapped_text(
            1,
            &TextBaseSpec { prov: &p1, ..TextBaseSpec::simple("#/texts/0", 23, "Multi-Page System Report") },
            |_| {},
        ),
    );
    doc.raw_bytes(
        7,
        &enc_wrapped_text(
            2,
            &TextBaseSpec { prov: &p1, ..TextBaseSpec::simple("#/texts/1", 20, "1. Architecture") },
            |m| {
                m.int32(2, 1);
            },
        ),
    );
    doc.raw_bytes(
        7,
        &enc_wrapped_text(
            6,
            &TextBaseSpec {
                prov: &p1,
                ..TextBaseSpec::simple("#/texts/2", 17, "Page one architecture overview leads into page two.")
            },
            |_| {},
        ),
    );
    doc.raw_bytes(
        7,
        &enc_wrapped_text(
            6,
            &TextBaseSpec { layer: 2, prov: &p1, ..TextBaseSpec::simple("#/texts/3", 15, "Page 1 of 2") },
            |_| {},
        ),
    );
    doc.raw_bytes(
        7,
        &enc_wrapped_text(
            6,
            &TextBaseSpec { layer: 2, prov: &p2, ..TextBaseSpec::simple("#/texts/4", 16, "RUNNING REPORT HEADER") },
            |_| {},
        ),
    );
    doc.raw_bytes(
        7,
        &enc_wrapped_text(
            6,
            &TextBaseSpec {
                prov: &p2,
                ..TextBaseSpec::simple("#/texts/5", 17, "Page two architecture continuation stays in section one.")
            },
            |_| {},
        ),
    );
}

fn append_multipage_lists_and_sec2(doc: &mut ProtoBuf) {
    doc.raw_bytes(
        7,
        &enc_wrapped_text(
            3,
            &TextBaseSpec { layer: 2, ..TextBaseSpec::simple("#/texts/6", 14, "(list continued)") },
            |_| {},
        ),
    );
    doc.raw_bytes(7, &enc_wrapped_text(3, &TextBaseSpec::simple("#/texts/7", 14, "Laminar section trees."), |_| {}));
    doc.raw_bytes(7, &enc_wrapped_text(3, &TextBaseSpec::simple("#/texts/8", 14, "Isolated container flags."), |_| {}));
    doc.raw_bytes(
        7,
        &enc_wrapped_text(
            3,
            &TextBaseSpec { children: &["#/texts/10", "#/texts/11"], ..TextBaseSpec::simple("#/texts/9", 14, "   ") },
            |_| {},
        ),
    );
    doc.raw_bytes(
        7,
        &enc_wrapped_text(
            6,
            &TextBaseSpec {
                parent: Some("#/texts/9"),
                ..TextBaseSpec::simple("#/texts/10", 17, "First child inside empty list item.")
            },
            |_| {},
        ),
    );
    doc.raw_bytes(
        7,
        &enc_wrapped_text(
            6,
            &TextBaseSpec {
                parent: Some("#/texts/9"),
                ..TextBaseSpec::simple("#/texts/11", 17, "Second child inside empty list item.")
            },
            |_| {},
        ),
    );
    doc.raw_bytes(
        7,
        &enc_wrapped_text(2, &TextBaseSpec::simple("#/texts/12", 20, "2. Verification"), |m| {
            m.int32(2, 1);
        }),
    );
    doc.raw_bytes(
        7,
        &enc_wrapped_text(
            6,
            &TextBaseSpec::simple("#/texts/13", 17, "Verification section closes the report."),
            |_| {},
        ),
    );
}

fn build_multipage_body_furniture_doc() -> Vec<u8> {
    let mut doc = ProtoBuf::new();
    doc.raw_bytes(
        5,
        &enc_group(
            "#/body",
            0,
            1,
            &[
                "#/texts/0",
                "#/texts/1",
                "#/texts/2",
                "#/texts/3",
                "#/texts/4",
                "#/texts/5",
                "#/groups/0",
                "#/texts/9",
                "#/texts/12",
                "#/texts/13",
            ],
        ),
    );
    doc.raw_bytes(6, &enc_group("#/groups/0", 1, 1, &["#/texts/6", "#/texts/7", "#/texts/8"]));
    append_multipage_texts(&mut doc);
    append_multipage_lists_and_sec2(&mut doc);
    doc.into_bytes()
}

fn seed_line_sentences_and_subwords(doc: &mut turbo_analysis::Document) {
    let src = doc.source().to_owned();
    let mut sent_spans = Spans::<Sentences>::new(ViewId::SOURCE);
    let mut tok_spans = Spans::<Tokens>::new(ViewId::SOURCE);
    let mut sub_spans = Spans::<Subwords>::new(ViewId::SOURCE);
    let mut offset = 0usize;
    for line in src.split('\n') {
        let start = offset;
        offset += line.len() + 1;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let s_start = (start + line.len() - line.trim_start().len()) as u32;
        sent_spans.push(Span::new(s_start, s_start + trimmed.len() as u32));
        for w in trimmed.split_ascii_whitespace() {
            let ws = (w.as_ptr() as usize - src.as_ptr() as usize) as u32;
            let sp = Span::new(ws, ws + w.len() as u32);
            tok_spans.push(sp);
            sub_spans.push(sp);
        }
    }
    let n = sub_spans.len();
    let model = ModelRef { id: "test-embed".into(), revision: "1".into(), sha256: "0".into() };
    doc.add(&Key::DEFAULT, Sentences { spans: sent_spans }, Provenance::by("test")).unwrap();
    doc.add(&Key::DEFAULT, Tokens { spans: tok_spans, sentence: None }, Provenance::by("test")).unwrap();
    doc.add(&Key::DEFAULT, Subwords { spans: sub_spans, ids: vec![1; n], model, token: None }, Provenance::by("test"))
        .unwrap();
}

#[test]
fn multipage_body_interleaved_furniture_list_container_and_empty_listitem_chunk_cleanly() {
    let (mut doc, locator) =
        seed_document(&build_multipage_body_furniture_doc()).expect("interleaved #/body furniture seeds cleanly");
    let src = doc.source();
    let st = doc.get::<Structure>().unwrap();
    let bp = doc.get::<Boilerplate<Structure>>().unwrap();

    // Exactly 3 blocks are flagged in Boilerplate: PageFooter, PageHeader, and first ListItem "(list continued)".
    let flagged: Vec<(Block, Option<BoilerplateKind>, &str)> = bp
        .flagged()
        .map(|ix| {
            let i = ix.get();
            (st.kind[i], bp.kind[i], &src[st.spans.get(ix).range()])
        })
        .collect();
    assert_eq!(
        flagged,
        vec![
            (Block::PageFooter, Some(BoilerplateKind::Footer), "Page 1 of 2"),
            (Block::PageHeader, Some(BoilerplateKind::Header), "RUNNING REPORT HEADER"),
            (Block::ListItem, Some(BoilerplateKind::Template), "(list continued)"),
        ]
    );
    for (i, &k) in st.kind.iter().enumerate() {
        if matches!(k, Block::Section | Block::List) {
            assert_eq!(bp.kind[i], None, "container block {i} ({k:?}) must never inherit child boilerplate");
        }
    }

    // Empty-text ListItem (#/texts/9) opened an implicit Block::List enclosing Block::ListItem -> 2 child Paragraphs.
    let child1_span = locator.items_for_ref("#/texts/10")[0].span;
    let p_ix = (0..st.kind.len())
        .find(|&i| st.kind[i] == Block::Paragraph && st.spans.get(turbo_analysis::Ix::new(i as u32)) == child1_span)
        .expect("child paragraph block");
    let li_ix = st.parent[p_ix].expect("ListItem parent").get();
    assert_eq!(st.kind[li_ix], Block::ListItem);
    assert_eq!(bp.kind[li_ix], None);
    let implicit_list_ix = st.parent[li_ix].expect("implicit List parent").get();
    assert_eq!(st.kind[implicit_list_ix], Block::List);
    assert_eq!(bp.kind[implicit_list_ix], None);
    let sec1_ix = st.parent[implicit_list_ix].expect("Section 1 parent").get();
    assert_eq!(st.kind[sec1_ix], Block::Section);

    // Verify StructureBoundaries marks Cut::Paragraph (not Cut::Section) across interleaved PageFooter/PageHeader
    // and Cut::Section right before "2. Verification", so Chunker cuts cleanly between Section 1 and Section 2.
    seed_line_sentences_and_subwords(&mut doc);
    let analyzer = Analyzer::builder()
        .given(Key::<Structure>::DEFAULT)
        .given(Key::<Sentences>::DEFAULT)
        .given(Key::<Tokens>::DEFAULT)
        .given(Key::<Subwords>::DEFAULT)
        .add(StructureBoundaries { costs: Costs::default() })
        .add(Chunker { budget: Budget { max: 48, target: 35, size_weight: 10, overhead: 0 } })
        .build()
        .unwrap();
    let mut docs = vec![doc];
    for res in analyzer.run(&mut docs) {
        res.expect("chunking across interleaved furniture succeeded");
    }
    let out = &docs[0];
    let sents = out.get::<Sentences>().unwrap();
    let bounds = out.get::<Boundaries>().unwrap();
    let footer_sent = (0..sents.spans.len())
        .find(|&i| &out.source()[sents.spans.get(turbo_analysis::Ix::new(i as u32)).range()] == "Page 1 of 2")
        .unwrap();
    assert_eq!(bounds.reason[footer_sent], Cut::Paragraph);
    let sec2_sent = (0..sents.spans.len())
        .find(|&i| &out.source()[sents.spans.get(turbo_analysis::Ix::new(i as u32)).range()] == "2. Verification")
        .unwrap();
    assert_eq!(bounds.reason[sec2_sent - 1], Cut::Section);

    let chunks = out.get::<Chunks>().unwrap();
    assert!(chunks.spans.len() >= 2);
    for (ix, sp) in chunks.spans.iter() {
        if chunks.level[ix.get()] == 0 {
            let slice = &out.source()[sp.range()];
            assert!(
                !(slice.contains("1. Architecture") && slice.contains("2. Verification")),
                "leaf chunk crossed section boundary: {slice:?}"
            );
        }
    }
}

#[test]
fn graph_data_1_to_k_nested_group_resolves_linearly_and_refuses_duplicate_item_refs() {
    // 1-to-K graph: 1 key cell targeting a 1,500-node nested Group chain (in groups of depth <= 60) + 3,000 ToValue links.
    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/key_value_items/0"]));
    // Hub group #/groups/0 under #/key_value_items/0 fanning out to 50 child groups, each with 30 child groups -> 1,551 groups!
    let branch_refs: Vec<String> = (1..=50).map(|i| format!("#/groups/{i}")).collect();
    let branch_slices: Vec<&str> = branch_refs.iter().map(String::as_str).collect();
    pb.raw_bytes(6, &enc_group_parent("#/groups/0", Some("#/key_value_items/0"), 4, 1, &branch_slices));
    for b in 1..=50usize {
        let start = 51 + (b - 1) * 30;
        let leaf_groups: Vec<String> = (start..start + 30).map(|i| format!("#/groups/{i}")).collect();
        let leaf_slices: Vec<&str> = leaf_groups.iter().map(String::as_str).collect();
        pb.raw_bytes(6, &enc_group_parent(&format!("#/groups/{b}"), Some("#/groups/0"), 4, 1, &leaf_slices));
    }
    for b in 1..=50usize {
        let b_name = format!("#/groups/{b}");
        let start = 51 + (b - 1) * 30;
        for idx in start..start + 30 {
            let children: &[&str] = if idx == 51 { &["#/texts/0"] } else { &[] };
            pb.raw_bytes(6, &enc_group_parent(&format!("#/groups/{idx}"), Some(&b_name), 4, 1, children));
        }
    }
    pb.raw_bytes(
        7,
        &enc_wrapped_text(
            6,
            &TextBaseSpec { parent: Some("#/groups/51"), ..TextBaseSpec::simple("#/texts/0", 17, "HubKey") },
            |_| {},
        ),
    );
    let k_links = 3_000i32;
    pb.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").raw_bytes(3, &enc_ref("#/groups/0")).int32(4, 1).int32(6, 13).msg(
            12,
            |g| {
                g.msg(1, |c| {
                    c.int32(1, 1).int32(2, 0).raw_bytes(6, &enc_ref("#/groups/0"));
                });
                for v in 1..=k_links {
                    g.msg(1, |c| {
                        c.int32(1, 2).int32(2, v).str_val(3, &format!("V{v}"));
                    });
                    g.msg(2, |l| {
                        l.int32(1, 1).int32(2, 0).int32(3, v);
                    });
                }
            },
        );
    });
    let wire = pb.into_bytes();
    let t0 = Instant::now();
    let (doc, _) = seed_document(&wire).expect("1-to-K nested group GraphData seeds");
    let elapsed = t0.elapsed();
    assert!(elapsed.as_millis() < 500, "1-to-K GraphData took {elapsed:?} (expected linear < 500 ms)");
    assert_eq!(doc.get::<KeyValuePairs>().unwrap().pairs().len(), k_links as usize);

    // Duplicate GraphCell.item_ref on two distinct cells in the same GraphData is refused naming owner_ref and target.
    let mut dup = ProtoBuf::new();
    dup.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/key_value_items/0"]));
    dup.raw_bytes(7, &enc_wrapped_text(6, &TextBaseSpec::simple("#/texts/0", 17, "Shared"), |_| {}));
    dup.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").int32(6, 13).msg(12, |g| {
            for cid in [1, 2] {
                g.msg(1, |c| {
                    c.int32(1, cid).int32(2, cid).raw_bytes(6, &enc_ref("#/texts/0"));
                });
            }
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 1).int32(3, 2);
            });
        });
    });
    assert_invalid(&dup.into_bytes(), "#/key_value_items/0", "#/texts/0");
}

#[test]
fn graph_cell_whitespace_inline_with_item_ref_validates_exact_charspan_without_clamping() {
    // Whitespace-only inline text ("     ", len 5) + item_ref ("OK", len 2) + out-of-range charspan [0, 4) -> refused!
    for (tag, arena) in [(10u32, "key_value_items"), (11u32, "form_items")] {
        let owner = format!("#/{arena}/0");
        let oob_prov = enc_prov_charspan(Some(1), Some(&enc_bbox(10.0, 20.0, 80.0, 40.0, 1)), Some((0, 4)));
        let mut bad_doc = ProtoBuf::new();
        bad_doc.raw_bytes(5, &enc_group("#/body", 0, 1, &[&owner]));
        bad_doc.raw_bytes(7, &enc_wrapped_text(6, &TextBaseSpec::simple("#/texts/0", 17, "  OK  "), |_| {}));
        bad_doc.msg(tag, |kv| {
            kv.str_val(1, &owner).int32(6, 13).msg(12, |g| {
                g.msg(1, |c| {
                    c.int32(1, 1).int32(2, 1).str_val(3, "Status");
                });
                g.msg(1, |c| {
                    c.int32(1, 2)
                        .int32(2, 2)
                        .str_val(3, "     ")
                        .raw_bytes(5, &oob_prov)
                        .raw_bytes(6, &enc_ref("#/texts/0"));
                });
                g.msg(2, |l| {
                    l.int32(1, 1).int32(2, 1).int32(3, 2);
                });
            });
        });
        assert_invalid(&bad_doc.into_bytes(), &owner, "charspan");
    }

    // Valid charspan [0, 2) with whitespace-only inline text ("   ") + item_ref ("  OK  ") succeeds and records box.
    let ok_prov = enc_prov_charspan(Some(1), Some(&enc_bbox(15.0, 25.0, 85.0, 45.0, 1)), Some((0, 2)));
    let mut ok_doc = ProtoBuf::new();
    ok_doc.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/key_value_items/0"]));
    ok_doc.raw_bytes(7, &enc_wrapped_text(6, &TextBaseSpec::simple("#/texts/0", 17, "  OK  "), |_| {}));
    ok_doc.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").int32(6, 13).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 1).str_val(3, "Status");
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 2).str_val(3, "   ").raw_bytes(5, &ok_prov).raw_bytes(6, &enc_ref("#/texts/0"));
            });
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 1).int32(3, 2);
            });
        });
    });
    let (seeded, _) = seed_document(&ok_doc.into_bytes()).expect("valid charspan [0, 2) on referenced 'OK' succeeds");
    assert_eq!(seeded.get::<LayoutBoxes>().unwrap().spans.len(), 1);
}
