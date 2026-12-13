//! Authentic binary protobuf wire decoding, rich multi-element `Document`
//! ingestion, normalizer projection, table-aware DP chunking, and bidirectional
//! `locate()` offset tests for `turbo_structure::pipestream`.

mod merge_from;
mod pipeline_chunk;
mod provenance_and_cells;
mod refusals;
mod regressions;
mod wire_enc;

use turbo_analysis::{Key, Span};
use turbo_analysis_layers::{Block, Boilerplate, BoilerplateKind, KeyValuePairs, LayoutBoxes, Structure, Tables};
use turbo_structure::pipestream::{SEED_ANNOTATOR, decode_document, seed_document};

use wire_enc::{
    CellSpec, ProtoBuf, TextBaseSpec, enc_bbox, enc_cell, enc_code_text, enc_group, enc_prov_page, enc_prov_time,
    enc_ref, enc_source_track, enc_wrapped_text,
};

#[allow(clippy::too_many_lines)]
pub(crate) fn build_rich_wire_document() -> Vec<u8> {
    let mut doc = ProtoBuf::new();
    doc.str_val(1, "DoclingDocument").str_val(2, "1.9.0").str_val(3, "quarterly-report.pdf");
    doc.msg(4, |o| {
        o.str_val(1, "application/pdf")
            .uint64(2, 0xCAFE_BABE_1234_5678)
            .str_val(3, "quarterly-report.pdf")
            .str_val(4, "s3://bucket/quarterly-report.pdf");
    });

    // Pages map: page 1 has size (612 x 800) for bottom-left flip; page 2 has no size.
    doc.msg(12, |entry| {
        entry.int32(1, 1).msg(2, |pg| {
            pg.msg(1, |sz| {
                sz.f64_val(1, 612.0).f64_val(2, 800.0);
            })
            .int32(3, 1);
        });
    });
    doc.msg(12, |entry| {
        entry.int32(1, 2).msg(2, |pg| {
            pg.int32(3, 2);
        });
    });

    // SourceMeta (field 16), ParseIdentity (field 29), legacy/reserved field 30, warnings (field 31),
    // and unknown wire types (varint, fixed64, fixed32, group) to verify clean skipping.
    doc.msg(16, |sm| {
        sm.str_val(1, "Quarterly Financial & Media Report").str_val(5, "en");
    });
    doc.msg(29, |pi| {
        pi.str_val(1, "grparse").str_val(2, "opt-sha-111").str_val(3, "set-sha-222").str_val(4, "2026.12.0");
    });
    doc.raw_bytes(30, &[0x0A, 0x06, b'l', b'e', b'g', b'a', b'c', b'y', 0x10, 0x2A]);
    doc.msg(31, |w| {
        w.str_val(1, "minor_ocr_skew").str_val(2, "page 1 skew 0.3 deg");
    });
    doc.uint64(90, 999).f64_val(91, 42.5).fixed32(92, 0xDEAD_BEEF).group(93, |g| {
        g.str_val(1, "skipped-group-payload");
    });

    // Body (#/body) and Furniture (#/furniture).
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
                "#/groups/0",
                "#/texts/5",
                "#/texts/6",
                "#/texts/7",
                "#/texts/8",
                "#/tables/0",
                "#/key_value_items/0",
                "#/form_items/0",
                "#/field_regions/0",
                "#/field_items/0",
                "#/pictures/0",
                "#/tracks/0",
            ],
        ),
    );
    doc.raw_bytes(13, &enc_group("#/furniture", 0, 2, &["#/texts/14", "#/texts/15"]));

    // #/groups/0: OrderedList containing #/texts/3 and #/texts/4 (which nests #/groups/1).
    doc.raw_bytes(6, &enc_group("#/groups/0", 2, 1, &["#/texts/3", "#/texts/4"]));
    doc.raw_bytes(6, &enc_group("#/groups/1", 1, 1, &["#/texts/16"]));

    let p1_bl = enc_prov_page(1, Some(&enc_bbox(72.0, 750.0, 540.0, 720.0, 2))); // bottom-left on height 800 -> y in [50, 80]
    let p1_tl = enc_prov_page(1, Some(&enc_bbox(72.0, 100.0, 540.0, 140.0, 1))); // top-left -> y in [100, 140]
    let p2_tl_no_sz = enc_prov_page(2, Some(&enc_bbox(50.0, 260.0, 400.0, 300.0, 1))); // top-left on size-less page 2 -> y in [260, 300]

    // #/texts/0: Title (bottom-left page 1)
    let t0 = TextBaseSpec {
        prov: std::slice::from_ref(&p1_bl),
        ..TextBaseSpec::simple("#/texts/0", 23, "Café 🚀 東京 Report")
    };
    doc.raw_bytes(7, &enc_wrapped_text(1, &t0, |_| {}));

    // #/texts/1: SectionHeader level 1 (top-left page 1)
    let t1 = TextBaseSpec {
        prov: std::slice::from_ref(&p1_tl),
        ..TextBaseSpec::simple("#/texts/1", 20, "1. Architecture Overview")
    };
    doc.raw_bytes(
        7,
        &enc_wrapped_text(2, &t1, |m| {
            m.int32(2, 1);
        }),
    );

    // #/texts/2: Paragraph
    let t2 = TextBaseSpec {
        prov: std::slice::from_ref(&p1_tl),
        ..TextBaseSpec::simple("#/texts/2", 17, "Zürich cluster latency dropped below two milliseconds.")
    };
    doc.raw_bytes(7, &enc_wrapped_text(6, &t2, |_| {}));

    // #/texts/3: ListItem 1
    let t3 = TextBaseSpec::simple("#/texts/3", 14, "Zero-copy binary wire framing.");
    doc.raw_bytes(
        7,
        &enc_wrapped_text(3, &t3, |m| {
            m.bool_val(2, true).str_val(3, "1.");
        }),
    );

    // #/texts/4: ListItem 2 with nested sublist #/groups/1
    let t4 = TextBaseSpec {
        children: &["#/groups/1"],
        ..TextBaseSpec::simple("#/texts/4", 14, "Bidirectional offset tables.")
    };
    doc.raw_bytes(
        7,
        &enc_wrapped_text(3, &t4, |m| {
            m.bool_val(2, true).str_val(3, "2.");
        }),
    );

    // #/texts/5: CodeItem (inlined wire tags)
    doc.raw_bytes(
        7,
        &enc_code_text(
            "#/texts/5",
            "fn sum(a: i32, b: i32) -> i32 { a + b }",
            "rust",
            std::slice::from_ref(&p1_tl),
            &[],
        ),
    );

    // #/texts/6: FormulaItem
    let t6 = TextBaseSpec::simple("#/texts/6", 10, "E = m c^2");
    doc.raw_bytes(7, &enc_wrapped_text(5, &t6, |_| {}));

    // #/texts/7: Admonition / Quote paragraph
    let t7 = TextBaseSpec {
        admonition: Some("warning"),
        ..TextBaseSpec::simple("#/texts/7", 34, "Keep every view offset reversible.")
    };
    doc.raw_bytes(7, &enc_wrapped_text(6, &t7, |_| {}));

    // #/texts/8: SectionHeader level 2 (page 2 top-left without page size)
    let t8 = TextBaseSpec {
        prov: std::slice::from_ref(&p2_tl_no_sz),
        ..TextBaseSpec::simple("#/texts/8", 20, "1.1 Regional Revenue")
    };
    doc.raw_bytes(
        7,
        &enc_wrapped_text(2, &t8, |m| {
            m.int32(2, 2);
        }),
    );

    // #/texts/9: Table caption (unparented, attached via TableItem.captions)
    let t9 = TextBaseSpec::simple("#/texts/9", 1, "Table 1: Regional metrics.");
    doc.raw_bytes(7, &enc_wrapped_text(6, &t9, |_| {}));

    // #/texts/10: Table footnote (unparented, attached via TableItem.footnotes)
    let t10 = TextBaseSpec::simple("#/texts/10", 8, "Note: values audited in EUR.");
    doc.raw_bytes(7, &enc_wrapped_text(6, &t10, |_| {}));

    // #/texts/11 & #/texts/12: Paired FieldHeading + FieldValue inside #/field_regions/0
    let t11 = TextBaseSpec::simple("#/texts/11", 25, "Reviewer");
    doc.raw_bytes(
        7,
        &enc_wrapped_text(7, &t11, |m| {
            m.int32(2, 1);
        }),
    );
    let t12 = TextBaseSpec::simple("#/texts/12", 28, "Ada Lovelace");
    doc.raw_bytes(
        7,
        &enc_wrapped_text(8, &t12, |m| {
            m.str_val(2, "text");
        }),
    );

    // #/texts/13: Picture caption
    let t13 = TextBaseSpec::simple("#/texts/13", 1, "Figure 1: Throughput curve.");
    doc.raw_bytes(7, &enc_wrapped_text(6, &t13, |_| {}));

    // #/texts/14 & #/texts/15: Furniture PageHeader & PageFooter
    let t14 = TextBaseSpec { layer: 2, ..TextBaseSpec::simple("#/texts/14", 16, "CONFIDENTIAL HEADER") };
    doc.raw_bytes(7, &enc_wrapped_text(6, &t14, |_| {}));
    let t15 = TextBaseSpec { layer: 2, ..TextBaseSpec::simple("#/texts/15", 15, "Page 1 of 2") };
    doc.raw_bytes(7, &enc_wrapped_text(6, &t15, |_| {}));

    // #/texts/16: Nested sublist item under #/groups/1
    let t16 = TextBaseSpec::simple("#/texts/16", 14, "UTF-8, UTF-16, and scalar views.");
    doc.raw_bytes(7, &enc_wrapped_text(3, &t16, |_| {}));

    // #/texts/17 & #/texts/18: Media track cue items (TrackSource seconds + ProvenanceItem.time ms)
    let cue1_src = enc_source_track(Some(1.5), Some(4.25), Some("Host"));
    let t17 = TextBaseSpec {
        sources: &[cue1_src],
        ..TextBaseSpec::simple("#/texts/17", 17, "Welcome to the quarterly call.")
    };
    doc.raw_bytes(7, &enc_wrapped_text(6, &t17, |_| {}));
    let cue2_prov = enc_prov_time(4500.0, 8750.0, Some("CFO"));
    let t18 =
        TextBaseSpec { prov: &[cue2_prov], ..TextBaseSpec::simple("#/texts/18", 17, "Revenue grew twenty percent.") };
    doc.raw_bytes(7, &enc_wrapped_text(6, &t18, |_| {}));

    // #/tables/0: 3x3 table with column headers and a 2-col span in row 2
    doc.msg(9, |tbl| {
        tbl.str_val(1, "#/tables/0")
            .int32(4, 1)
            .int32(6, 21)
            .raw_bytes(7, &p2_tl_no_sz)
            .raw_bytes(8, &enc_ref("#/texts/9"))
            .raw_bytes(10, &enc_ref("#/texts/10"))
            .msg(12, |d| {
                d.int32(2, 3).int32(3, 3);
                let cells = [
                    CellSpec::new(0, 0, 1, 1, "Region", true, false, 1),
                    CellSpec::new(0, 1, 1, 1, "Q1 EUR", true, false, 3),
                    CellSpec::new(0, 2, 1, 1, "Q2 EUR", true, false, 3),
                    CellSpec::new(1, 0, 1, 1, "EMEA", false, true, 1),
                    CellSpec::new(1, 1, 1, 1, "120", false, false, 3),
                    CellSpec::new(1, 2, 1, 1, "145", false, false, 3),
                    CellSpec::new(2, 0, 1, 1, "APAC", false, true, 1),
                    CellSpec::new(2, 1, 1, 2, "310 combined", false, false, 2),
                ];
                for cs in &cells {
                    d.raw_bytes(1, &enc_cell(cs));
                }
            });
    });

    // #/key_value_items/0: GraphData with ToValue link
    doc.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").int32(4, 1).int32(6, 13).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 10).str_val(3, "Invoice ID");
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 11).str_val(3, "INV-2026-09");
            });
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 10).int32(3, 11);
            });
        });
    });

    // #/form_items/0: GraphData with ToKey link (reversed direction)
    doc.msg(11, |fm| {
        fm.str_val(1, "#/form_items/0").int32(4, 1).int32(6, 9).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 1).str_val(3, "Status");
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 2).str_val(3, "Approved");
            });
            g.msg(2, |l| {
                l.int32(1, 2).int32(2, 2).int32(3, 1);
            });
        });
    });

    // #/field_regions/0 containing #/texts/11 + #/texts/12
    doc.msg(14, |fr| {
        fr.str_val(1, "#/field_regions/0")
            .raw_bytes(3, &enc_ref("#/texts/11"))
            .raw_bytes(3, &enc_ref("#/texts/12"))
            .int32(4, 1)
            .int32(6, 24);
    });

    // #/field_items/0: FieldItem with options + selected_index
    doc.msg(15, |fi| {
        fi.str_val(1, "#/field_items/0")
            .int32(4, 1)
            .int32(6, 26)
            .str_val(10, "Currency")
            .str_val(11, "USD")
            .str_val(11, "EUR")
            .int32(12, 1);
    });

    // #/pictures/0: PictureItem with alt_text, VLM description, tabular_chart, and caption #/texts/13
    doc.msg(8, |pic| {
        pic.str_val(1, "#/pictures/0")
            .int32(4, 1)
            .int32(6, 2)
            .raw_bytes(7, &p2_tl_no_sz)
            .raw_bytes(8, &enc_ref("#/texts/13"))
            .msg(5, |meta| {
                meta.msg(2, |d| {
                    d.str_val(3, "Line chart showing steady Q1-Q2 throughput growth.");
                })
                .msg(5, |tc| {
                    tc.str_val(3, "Throughput Series").msg(4, |td| {
                        td.int32(2, 2).int32(3, 2);
                        for cs in [
                            CellSpec::new(0, 0, 1, 1, "Quarter", true, false, 1),
                            CellSpec::new(0, 1, 1, 1, "RPS", true, false, 3),
                            CellSpec::new(1, 0, 1, 1, "Q2", false, true, 1),
                            CellSpec::new(1, 1, 1, 1, "9800", false, false, 3),
                        ] {
                            td.raw_bytes(1, &enc_cell(&cs));
                        }
                    });
                })
                .str_val(13, "Throughput line chart");
            });
    });

    // #/tracks/0: Audio TrackItem with MediaRef and child cues #/texts/17, #/texts/18
    doc.msg(33, |tr| {
        tr.str_val(1, "#/tracks/0")
            .raw_bytes(3, &enc_ref("#/texts/17"))
            .raw_bytes(3, &enc_ref("#/texts/18"))
            .int32(4, 1)
            .int32(6, 35)
            .raw_bytes(12, &enc_source_track(Some(0.0), Some(10.0), None))
            .msg(15, |m| {
                m.int32(1, 1).str_val(2, "https://cdn.example.com/call.mp3");
            });
    });

    doc.into_bytes()
}

#[test]
fn decodes_all_wire_fields_skips_tag_30_and_seeds_all_five_layers() {
    let wire = build_rich_wire_document();
    let raw = decode_document(&wire).expect("valid protobuf wire bytes");
    assert_eq!(raw.name, "quarterly-report.pdf");
    assert_eq!(raw.warnings_count, 1);
    assert_eq!(raw.source_title.as_deref(), Some("Quarterly Financial & Media Report"));
    assert_eq!(raw.source_language.as_deref(), Some("en"));
    let parse = raw.parse.as_ref().expect("ParseIdentity decoded");
    assert_eq!(parse.artifact_id().as_deref(), Some("grparse@2026.12.0"));
    let digest = parse.digest_hex().expect("non-empty digest");
    assert_eq!(digest.len(), 64);
    assert!(digest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));

    let (doc, locator) = seed_document(&wire).expect("seeded Document");
    assert_eq!(doc.provenance(Key::<Structure>::DEFAULT.id()).unwrap().annotator, SEED_ANNOTATOR);

    let st = doc.get::<Structure>().unwrap();
    assert!(st.kind.contains(&Block::Section));
    assert!(st.kind.contains(&Block::Heading));
    assert!(st.kind.contains(&Block::List));
    assert!(st.kind.contains(&Block::ListItem));
    assert!(st.kind.contains(&Block::Code));
    assert!(st.kind.contains(&Block::Quote));
    assert!(st.kind.contains(&Block::Table));
    assert!(st.kind.contains(&Block::Caption));
    assert!(st.kind.contains(&Block::Footnote));
    assert!(st.kind.contains(&Block::PageHeader));
    assert!(st.kind.contains(&Block::PageFooter));

    // Verify nested sections: title (depth 1) encloses level-1 section (depth 2) and level-2 section (depth 3).
    let section_depths: Vec<u8> =
        st.kind.iter().zip(&st.depth).filter_map(|(&k, &d)| (k == Block::Section).then_some(d)).collect();
    assert_eq!(section_depths, vec![1, 2, 3]);

    // Verify Tables: main 3x3 table (with synthesized empty (2, 2) tile for 2-col span) + chart 2x2 table.
    let tables = doc.get::<Tables>().unwrap();
    assert_eq!(tables.table_bounds.len(), 2);
    assert_eq!(tables.rows.len(), 5);
    let t0_headers: Vec<&str> = tables.headers_for_table(0).map(|c| &doc.source()[c.span.range()]).collect();
    assert_eq!(t0_headers, vec!["Region", "Q1 EUR", "Q2 EUR"]);

    // Verify LayoutBoxes: bottom-left page 1 flipped against height 800 -> y0=50, y1=80; top-left page 2 -> y0=260, y1=300.
    let boxes = doc.get::<LayoutBoxes>().unwrap();
    let first_box = boxes.iter().next().unwrap();
    assert_eq!((first_box.page, first_box.x0, first_box.y0, first_box.x1, first_box.y1), (1, 72.0, 50.0, 540.0, 80.0));
    assert!(boxes.iter().any(|b| b.page == 2 && b.y0 == 260.0 && b.y1 == 300.0));

    // Verify KeyValuePairs: KeyValueItem, FormItem, FieldRegion paired heading+value, and FieldItem selected option.
    let kv = doc.get::<KeyValuePairs>().unwrap();
    let pairs: Vec<(&str, &str)> =
        kv.pairs().iter().map(|p| (&doc.source()[p.key.range()], &doc.source()[p.value.range()])).collect();
    assert_eq!(
        pairs,
        vec![("Invoice ID", "INV-2026-09"), ("Status", "Approved"), ("Reviewer", "Ada Lovelace"), ("Currency", "EUR"),]
    );

    // Verify Boilerplate<Structure> flags on #/furniture header and footer.
    let bp = doc.get::<Boilerplate<Structure>>().unwrap();
    let flagged_kinds: Vec<BoilerplateKind> = bp.flagged().filter_map(|ix| bp.kind[ix.get()]).collect();
    assert_eq!(flagged_kinds, vec![BoilerplateKind::Header, BoilerplateKind::Footer]);

    // Verify media cue timestamps (TrackSource seconds and TimeSpan ms -> seconds).
    let cue1 = locator.items_for_ref("#/texts/17")[0];
    let mt1 = cue1.media_time.as_ref().unwrap();
    assert_eq!((mt1.start_time, mt1.end_time, mt1.speaker.as_deref()), (1.5, 4.25, Some("Host")));
    let cue2 = locator.items_for_ref("#/texts/18")[0];
    let mt2 = cue2.media_time.as_ref().unwrap();
    assert_eq!((mt2.start_time, mt2.end_time, mt2.speaker.as_deref()), (4.5, 8.75, Some("CFO")));

    // Verify exact UTF-8, UTF-16, and Unicode scalar offsets inside multi-byte TitleItem "Café 🚀 東京 Report".
    let title_item = locator.items_for_ref("#/texts/0")[0];
    let tokyo_pos = doc.source()[title_item.span.range()].find("東京").unwrap() as u32;
    let query = Span::new(title_item.span.start + tokyo_pos, title_item.span.start + tokyo_pos + "東京".len() as u32);
    let hits = locator.locate(query);
    assert_eq!(hits.len(), 1);
    // "Café 🚀 " is: 'C'(1,1,1) 'a'(1,1,1) 'f'(1,1,1) 'é'(2B,1u16,1cp) ' '(1,1,1) '🚀'(4B,2u16,1cp) ' '(1,1,1)
    // Totals before "東京": 11 UTF-8 bytes, 8 UTF-16 code units, 7 Unicode scalars.
    // "東京": 6 UTF-8 bytes, 2 UTF-16 code units, 2 Unicode scalars.
    assert_eq!(hits[0].item.self_ref, "#/texts/0");
    assert_eq!(hits[0].bytes, (11, 17));
    assert_eq!(hits[0].utf16, (8, 10));
    assert_eq!(hits[0].chars, (7, 9));
}
