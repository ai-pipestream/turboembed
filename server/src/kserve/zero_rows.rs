//! Rows that came back as the zero vector (issue #2986). A static model
//! answers the zero vector for a text that kept no token, which
//! `empty_rows` counts, and also for a text whose tokens all have rows of
//! zeros in its table (a distilled table leaves the special tokens it does
//! not embed so), which no token count shows. The zero vector stays zero
//! under `NORMALIZE_L2`, so this counts what the caller receives.

use turbo::TURBO_DTYPE_F32;

/// Counts rows whose returned FP32 values are all zero, including signed zero.
pub(super) fn count(bytes: &[u8], dtype: u32, batch: usize) -> Option<usize> {
    if dtype != TURBO_DTYPE_F32 || batch == 0 || bytes.is_empty() || !bytes.len().is_multiple_of(batch) {
        return None;
    }
    let row_bytes = bytes.len() / batch;
    let rows = bytes.chunks_exact(row_bytes);
    Some(rows.filter(|row| row.as_chunks::<4>().0.iter().all(|c| u32::from_le_bytes(*c) << 1 == 0)).count())
}

#[cfg(test)]
mod tests {
    use super::*;
    use turbo::{TURBO_DTYPE_I8, TURBO_DTYPE_U8};

    fn f32s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn a_row_is_zero_only_when_every_value_is_zero_of_either_sign() {
        let rows = f32s(&[0.0, -0.0, 0.0, 1e-45, 0.5, 0.0, -0.0, -0.0]);
        assert_eq!(count(&rows, TURBO_DTYPE_F32, 4), Some(2));
    }

    #[test]
    fn codes_are_not_counted() {
        assert_eq!(count(&[0, 0, 0, 0], TURBO_DTYPE_I8, 2), None);
        assert_eq!(count(&[0, 0], TURBO_DTYPE_U8, 2), None);
    }

    #[test]
    fn empty_results_have_no_count() {
        assert_eq!(count(&[], TURBO_DTYPE_F32, 0), None);
        assert_eq!(count(&[], TURBO_DTYPE_F32, 1), None);
    }
}
