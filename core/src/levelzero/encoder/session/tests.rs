use super::*;
use crate::backend::TURBO_FAMILY_BERT;
use crate::{TURBO_DTYPE_BF16, TURBO_ERROR_MESSAGE_LEN, TURBO_PRECISION_EXACT};

/// Every precision on BERT and DeBERTa-v2 weights stored in F32, F16
/// and BF16. MODEL's refusal of F16 or BF16 weights points at EXACT and
/// says what FASTEST computes in, and that DeBERTa-v2 has no FASTEST;
/// FASTEST's on DeBERTa-v2 names MODEL only for F32 weights; nothing
/// else is refused here. Each reason fits the caller's buffer after the
/// core's longest "levelzero backend, <call>: ".
#[test]
fn the_refusals_name_the_precisions_that_run_the_model() {
    let fastest = "precision: FASTEST on FAMILY_DEBERTA_V2: the levelzero backend runs a DeBERTa-v2 encoder in \
                   F32 alone; ask for ";
    for family in [TURBO_FAMILY_BERT, TURBO_FAMILY_DEBERTA_V2] {
        for (dtype, name) in [(TURBO_DTYPE_F32, "F32"), (TURBO_DTYPE_F16, "F16"), (TURBO_DTYPE_BF16, "BF16")] {
            let mut d: turbo_backend_model = unsafe { std::mem::zeroed() };
            (d.family, d.dtype) = (family, dtype);
            let deberta = family == TURBO_FAMILY_DEBERTA_V2;
            for precision in [TURBO_PRECISION_MODEL, TURBO_PRECISION_FASTEST, TURBO_PRECISION_EXACT] {
                let why = match precision {
                    TURBO_PRECISION_MODEL if name != "F32" => format!(
                        "precision: MODEL computes in the weights' {name}, and the levelzero backend computes \
                         MODEL in F32 only. Use EXACT for F32. FASTEST uses F16 linear layers when the hidden \
                         and intermediate widths are multiples of 32 and no finite linear weight rounds to F16 infinity, runs in \
                         F32 otherwise, and is unavailable for DeBERTa-v2"
                    ),
                    TURBO_PRECISION_FASTEST if deberta && name == "F32" => format!("{fastest}MODEL or EXACT"),
                    TURBO_PRECISION_FASTEST if deberta => {
                        format!("{fastest}EXACT, as MODEL refuses weights stored in {name}")
                    }
                    _ => {
                        assert!(precision_allowed(&d, precision).is_ok(), "{family} {name} {precision}");
                        continue;
                    }
                };
                let e = precision_allowed(&d, precision).err().unwrap();
                assert_eq!((e.code, e.field), (UNSUPPORTED_OPTION, 3), "{family} {name} {precision}");
                assert_eq!(e.message, why, "{family} {name} {precision}");
                let prefix = "levelzero backend, session_create_tuned: ";
                assert!(prefix.len() + e.message.len() < TURBO_ERROR_MESSAGE_LEN);
            }
        }
    }
}
