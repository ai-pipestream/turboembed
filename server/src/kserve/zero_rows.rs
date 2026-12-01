//! Rows that came back as the zero vector (issue #2986). A static model
//! answers the zero vector for a text that kept no token, which
//! `empty_rows` counts, and also for a text whose tokens all have rows of
//! zeros in its table (a distilled table leaves the special tokens it does
//! not embed so), which no token count shows. The zero vector stays zero
//! under `NORMALIZE_L2`, so this counts what the caller receives.

use turbo::{TURBO_DTYPE_BF16, TURBO_DTYPE_F16, TURBO_DTYPE_F32};

/// How many of the `batch` rows of `bytes`, stored in `dtype`, are all
/// zero (either sign); None for a dtype that is not a float, whose codes
/// do not say whether the vector was zero.
pub(super) fn count(bytes: &[u8], dtype: u32, batch: usize) -> Option<usize> {
    let zero: fn(&[u8]) -> bool = match dtype {
        TURBO_DTYPE_F32 => |r| r.as_chunks::<4>().0.iter().all(|c| u32::from_le_bytes(*c) << 1 == 0),
        TURBO_DTYPE_F16 | TURBO_DTYPE_BF16 => |r| r.as_chunks::<2>().0.iter().all(|c| u16::from_le_bytes(*c) << 1 == 0),
        _ => return None,
    };
    if batch == 0 || !bytes.len().is_multiple_of(batch) {
        return None;
    }
    Some(bytes.chunks_exact(bytes.len() / batch).filter(|r| zero(r)).count())
}

#[cfg(test)]
mod tests {
    use super::*;
    use turbo::TURBO_DTYPE_I8;

    fn f32s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn a_row_is_zero_only_when_every_value_is_zero_of_either_sign() {
        let rows = f32s(&[0.0, -0.0, 0.0, 1e-45, 0.5, 0.0, -0.0, -0.0]);
        assert_eq!(count(&rows, TURBO_DTYPE_F32, 4), Some(2));
        // F16: 0x8000 is -0, 0x0001 the least subnormal.
        let half = [0x00, 0x80, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00];
        assert_eq!(count(&half, TURBO_DTYPE_F16, 2), Some(1));
        assert_eq!(count(&half, TURBO_DTYPE_BF16, 2), Some(1));
    }

    #[test]
    fn codes_are_not_counted() {
        assert_eq!(count(&[0, 0, 0, 0], TURBO_DTYPE_I8, 2), None);
        assert_eq!(count(&[], TURBO_DTYPE_F32, 0), None);
    }
}
