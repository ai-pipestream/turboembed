use turbo::turbo_row_tokens;

use crate::api::{Failure, Result, TURBO_E_INTERNAL};

/// What a text request's rows were made of: how many were cut at the
/// token limit, how many kept no token at all, and the tokens the rows
/// kept in all. A static model answers a row of no tokens with the zero
/// vector (an encoder refuses it), which stays zero under `NORMALIZE_L2`,
/// so the answer counts those rows.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct RowCounts {
    pub truncated: usize,
    pub empty: usize,
    pub tokens: u64,
}

/// The tokens a token request's rows give the model: the positions its
/// typed mask keeps.
pub(crate) fn mask_tokens(mask: &[i32]) -> u64 {
    mask.iter().filter(|m| **m != 0).count() as u64
}

/// [`mask_tokens`] of a raw mask, little-endian int32 rows.
pub(crate) fn raw_mask_tokens(mask: &[u8]) -> u64 {
    mask.as_chunks::<4>().0.iter().filter(|m| **m != [0; 4]).count() as u64
}

pub(crate) fn row_counts(rows: &[turbo_row_tokens], texts: usize) -> Result<RowCounts> {
    if rows.len() != texts {
        return Err(Failure::new(TURBO_E_INTERNAL, 0, format!("{} row token counts for {} texts", rows.len(), texts)));
    }
    rows.iter().enumerate().try_fold(RowCounts::default(), |counts, (index, row)| {
        let canonical = match (row.seen_known, row.truncated) {
            (0, 1) => row.seen == 0,
            (1, 0) => row.kept == row.seen,
            (1, 1) => row.kept < row.seen,
            _ => false,
        };
        if !canonical {
            return Err(Failure::new(
                TURBO_E_INTERNAL,
                0,
                format!("row {index} has noncanonical token counts {row:?}"),
            ));
        }
        Ok(RowCounts {
            truncated: counts.truncated + usize::from(row.truncated == 1),
            empty: counts.empty + usize::from(row.kept == 0),
            tokens: counts.tokens + u64::from(row.kept),
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(kept: u32, seen: u32, seen_known: u32, truncated: u32) -> turbo_row_tokens {
        turbo_row_tokens { kept, seen, seen_known, truncated }
    }

    #[test]
    fn canonical_rows_count_the_cut_ones_and_the_empty_ones() {
        let rows = [row(4, 4, 1, 0), row(4, 20, 1, 1), row(4, 0, 0, 1), row(0, 0, 1, 0)];
        assert_eq!(row_counts(&rows, rows.len()), Ok(RowCounts { truncated: 2, empty: 1, tokens: 12 }));
    }

    /// A static model cutting by characters can keep none of a long text
    /// of unknown characters: that row is cut and empty at once.
    #[test]
    fn a_cut_row_that_kept_nothing_is_empty_too() {
        let rows = [row(0, 0, 0, 1), row(0, 0, 1, 0), row(2, 2, 1, 0)];
        assert_eq!(row_counts(&rows, rows.len()), Ok(RowCounts { truncated: 1, empty: 2, tokens: 2 }));
    }

    #[test]
    fn a_mask_counts_the_positions_it_keeps_typed_or_raw() {
        let mask = [1, 1, 0, 0, 7, -1, 0, 256];
        assert_eq!(mask_tokens(&mask), 5);
        let raw: Vec<u8> = mask.iter().flat_map(|m: &i32| m.to_le_bytes()).collect();
        assert_eq!(raw_mask_tokens(&raw), 5);
        assert_eq!((mask_tokens(&[]), raw_mask_tokens(&[])), (0, 0));
    }

    #[test]
    fn every_text_must_have_one_count_row() {
        let error = row_counts(&[row(4, 4, 1, 0)], 2).unwrap_err();
        assert_eq!(error.code, TURBO_E_INTERNAL);
        assert_eq!(error.message, "1 row token counts for 2 texts");
    }

    #[test]
    fn noncanonical_rows_refuse_the_whole_request() {
        for counts in [
            row(4, 4, 2, 0),
            row(4, 0, 0, 2),
            row(4, 8, 1, 2),
            row(4, 8, 0, 1),
            row(4, 0, 0, 0),
            row(4, 4, 1, 1),
            row(4, 3, 1, 0),
            row(4, 3, 1, 1),
            row(4, 20, 1, 0),
        ] {
            let error = row_counts(&[counts], 1).unwrap_err();
            assert_eq!(error.code, TURBO_E_INTERNAL, "{counts:?}");
            assert!(error.message.contains("row 0"), "{error:?}");
        }
    }
}
