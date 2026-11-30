use turbo::turbo_row_tokens;

use crate::api::{Failure, Result, TURBO_E_INTERNAL};

pub(super) fn truncated_rows(rows: &[turbo_row_tokens], texts: usize) -> Result<usize> {
    if rows.len() != texts {
        return Err(Failure::new(TURBO_E_INTERNAL, 0, format!("{} row token counts for {} texts", rows.len(), texts)));
    }
    rows.iter().enumerate().try_fold(0, |cut, (index, row)| {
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
        Ok(cut + usize::from(row.truncated == 1))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(kept: u32, seen: u32, seen_known: u32, truncated: u32) -> turbo_row_tokens {
        turbo_row_tokens { kept, seen, seen_known, truncated }
    }

    #[test]
    fn canonical_rows_count_only_the_cut_ones() {
        let rows = [row(4, 4, 1, 0), row(4, 20, 1, 1), row(4, 0, 0, 1), row(0, 0, 1, 0)];
        assert_eq!(truncated_rows(&rows, rows.len()), Ok(2));
    }

    #[test]
    fn every_text_must_have_one_count_row() {
        let error = truncated_rows(&[row(4, 4, 1, 0)], 2).unwrap_err();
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
            let error = truncated_rows(&[counts], 1).unwrap_err();
            assert_eq!(error.code, TURBO_E_INTERNAL, "{counts:?}");
            assert!(error.message.contains("row 0"), "{error:?}");
        }
    }
}
