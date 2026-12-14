//! A table that declares both `table_cells` and a `grid` places its cells from
//! `table_cells`; every grid entry is still read and must agree with the cell
//! that covers its slot, so a broken grid entry is refused instead of dropped.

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
