//! A table that declares both `table_cells` and a `grid` places its cells from
//! `table_cells`; every grid entry is still read and must agree with the cell
//! that covers its slot, so a broken grid entry is refused instead of dropped.

use turbo_analysis_layers::Tables;
use turbo_structure::pipestream::{PipestreamError, seed_document};

use crate::wire_enc::{CellSpec, ProtoBuf, enc_cell, enc_group};

/// A 1x3 table: `table_cells` holds a 1x2 spanning cell `wide` and leaves
/// slot (0, 2) uncovered; the grid row lists `grid_row` as declared.
fn cells_and_grid(grid_row: &[CellSpec<'_>]) -> Vec<u8> {
    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0"]));
    pb.msg(9, |t| {
        t.str_val(1, "#/tables/0").int32(6, 21).msg(12, |d| {
            d.raw_bytes(1, &enc_cell(&CellSpec::new(0, 0, 1, 2, "wide", false, false, 0)));
            d.int32(2, 1).int32(3, 3);
            d.msg(4, |row| {
                for cell in grid_row {
                    row.raw_bytes(1, &enc_cell(cell));
                }
            });
        });
    });
    pb.into_bytes()
}

fn refusal(bytes: Vec<u8>) -> (String, String) {
    match seed_document(&bytes) {
        Err(PipestreamError::Invalid { self_ref, detail }) => (self_ref, detail),
        other => panic!("expected an Invalid refusal, got {:?}", other.map(|(d, _)| d.source().to_owned())),
    }
}

const WIDE: CellSpec<'static> = CellSpec::new(0, 0, 1, 2, "wide", false, false, 0);
const EMPTY_SLOT: CellSpec<'static> = CellSpec::new(0, 2, 1, 1, "", false, false, 0);

#[test]
fn a_consistent_grid_beside_table_cells_seeds() {
    let (doc, _) = seed_document(&cells_and_grid(&[WIDE, WIDE, EMPTY_SLOT])).expect("a docling-style grid seeds");
    let (cells_only, _) = seed_document(&cells_and_grid(&[])).expect("table_cells alone seeds");
    assert_eq!(doc.source(), cells_only.source());
    assert!(doc.source().contains("wide"), "{}", doc.source());
}

#[test]
fn a_dangling_grid_ref_beside_table_cells_is_refused_and_named() {
    let dangling = CellSpec { ref_item: Some("#/texts/99"), ..CellSpec::new(0, 2, 1, 1, "", false, false, 0) };
    let (self_ref, detail) = refusal(cells_and_grid(&[WIDE, WIDE, dangling]));
    assert_eq!(self_ref, "#/tables/0");
    assert!(detail.contains("$ref '#/texts/99'"), "{detail}");
}

#[test]
fn a_grid_entry_that_disagrees_with_table_cells_is_refused() {
    let other_text = CellSpec::new(0, 0, 1, 2, "narrow", false, false, 0);
    let other_span = CellSpec::new(0, 0, 1, 1, "wide", false, false, 0);
    let uncovered_text = CellSpec::new(0, 2, 1, 1, "extra", false, false, 0);
    let cases = [
        ([other_text, WIDE, EMPTY_SLOT], "grid entry at (0, 0)"),
        ([WIDE, other_span, EMPTY_SLOT], "grid entry at (0, 1)"),
        ([WIDE, WIDE, uncovered_text], "grid entry at (0, 2)"),
    ];
    for (row, want) in cases {
        let (self_ref, detail) = refusal(cells_and_grid(&row));
        assert_eq!(self_ref, "#/tables/0");
        assert!(detail.contains(want), "{want}: {detail}");
    }
}

fn enc_raw_offset_cell(
    sr: i32,
    er: Option<i32>,
    r_span: Option<i32>,
    sc: i32,
    ec: Option<i32>,
    c_span: Option<i32>,
    text: &str,
) -> Vec<u8> {
    let mut c = ProtoBuf::new();
    if let Some(rs) = r_span {
        c.int32(2, rs);
    }
    if let Some(cs) = c_span {
        c.int32(3, cs);
    }
    c.int32(4, sr);
    if let Some(end_r) = er {
        c.int32(5, end_r);
    }
    c.int32(6, sc);
    if let Some(end_c) = ec {
        c.int32(7, end_c);
    }
    c.str_val(8, text);
    c.into_bytes()
}

fn single_cell_table(nr: i32, nc: i32, raw_cell: &[u8]) -> Vec<u8> {
    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0"]));
    pb.msg(9, |t| {
        t.str_val(1, "#/tables/0").int32(6, 21).msg(12, |d| {
            d.int32(2, nr).int32(3, nc).raw_bytes(1, raw_cell);
        });
    });
    pb.into_bytes()
}

#[test]
fn overflowing_i32_cell_start_and_end_offsets_refuse_without_panicking() {
    let cases = [
        // (has_span=false, has_end=true) on row: i32::MIN - i32::MAX overflows.
        enc_raw_offset_cell(i32::MAX, Some(i32::MIN), None, 0, None, Some(1), "bad"),
        // (has_span=false, has_end=true) on col: i32::MIN - i32::MAX overflows.
        enc_raw_offset_cell(0, None, Some(1), i32::MAX, Some(i32::MIN), None, "bad"),
        // (has_span=true, has_end=true) where wrapping sub would yield 1 == row_span.
        enc_raw_offset_cell(i32::MAX, Some(i32::MIN), Some(1), 0, None, Some(1), "bad"),
        enc_raw_offset_cell(0, None, Some(1), i32::MAX, Some(i32::MIN), Some(1), "bad"),
    ];
    for cell in &cases {
        let (self_ref, detail) = refusal(single_cell_table(1, 1, cell));
        assert_eq!(self_ref, "#/tables/0");
        assert!(detail.contains("overflows") || detail.contains("inconsistent"), "{detail}");
    }

    // Grid entry checked against populated table_cells with negative start and i32::MAX end.
    let grid_overflow = enc_raw_offset_cell(i32::MIN, Some(i32::MAX), None, 0, None, Some(1), "");
    let mut both = ProtoBuf::new();
    both.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0"]));
    both.msg(9, |t| {
        t.str_val(1, "#/tables/0").int32(6, 21).msg(12, |d| {
            d.int32(2, 1).int32(3, 1);
            d.raw_bytes(1, &enc_cell(&CellSpec::new(0, 0, 1, 1, "ok", false, false, 0)));
            d.msg(4, |row| {
                row.raw_bytes(1, &grid_overflow);
            });
        });
    });
    let (g_ref, g_detail) = refusal(both.into_bytes());
    assert_eq!(g_ref, "#/tables/0");
    assert!(g_detail.contains("overflows"), "{g_detail}");

    // Picture tabular_chart cell overflow refuses naming #/pictures/0.
    let mut pic = ProtoBuf::new();
    pic.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/pictures/0"]));
    pic.msg(8, |p| {
        p.str_val(1, "#/pictures/0").int32(4, 1).int32(6, 2).msg(5, |meta| {
            meta.msg(5, |tc| {
                tc.str_val(3, "Chart").msg(4, |td| {
                    td.int32(2, 1).int32(3, 1).raw_bytes(1, &cases[0]);
                });
            });
        });
    });
    let (p_ref, p_detail) = refusal(pic.into_bytes());
    assert_eq!(p_ref, "#/pictures/0");
    assert!(p_detail.contains("overflows"), "{p_detail}");

    // Valid end offsets without overflow resolve exact spans.
    for explicit_span in [None, Some(2)] {
        let ok_cell = enc_raw_offset_cell(0, Some(2), explicit_span, 0, Some(1), None, "tall");
        let (doc, _) = seed_document(&single_cell_table(2, 1, &ok_cell)).expect("valid start..end seeds");
        let tables = doc.get::<Tables>().unwrap();
        assert_eq!(tables.cells[0].row_span, 2);
        assert_eq!(tables.cells[0].col_span, 1);
    }
}
