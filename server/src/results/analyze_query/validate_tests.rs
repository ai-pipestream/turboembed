//! Wire validation tests for [`AnalyzeQueryResponse`] dense, Matryoshka,
//! and `TurboQuant` slice invariants (`#2662`).

use turbo_analysis::ModelRef;
use turbo_analysis_embed::{build_tier_from_unnormalized, compute_inv_norm};
use turbo_sha256::sha256;

use super::encode::tier_to_slice_proto;
use crate::api::TURBO_E_INVALID_ARGUMENT;
use crate::proto::result::{AnalyzeQueryResponse, OffsetMode, QueryDenseResultProto, QueryVectorSliceProto};
use crate::results::{Wire, f32_bytes, model_to_proto};

fn sample_model() -> ModelRef {
    ModelRef { id: "org/embed-v1".into(), revision: "main".into(), sha256: "0123456789abcdef".into() }
}

fn non_zero_row() -> [f32; 16] {
    [0.5, -1.25, 0.75, 2.0, -0.5, 1.0, -1.5, 0.25, 1.75, -0.75, 0.125, -2.25, 0.875, -0.375, 1.125, -0.625]
}

fn build_dense_response(
    raw: &[f32],
    l2: bool,
    matryoshka_dims: &[u32],
    tq: Option<(u8, bool)>,
) -> AnalyzeQueryResponse {
    let mref = sample_model();
    let full_dim = raw.len() as u32;
    let empty: &[u32] = if raw.iter().all(|&v| v == 0.0) { &[0] } else { &[] };
    let full =
        build_tier_from_unnormalized("test", &mref, raw, raw.len(), full_dim, l2, empty, true, tq).expect("full tier");
    let matryoshka = matryoshka_dims
        .iter()
        .map(|&d| {
            let tier = build_tier_from_unnormalized("test", &mref, raw, raw.len(), d, true, empty, true, None)
                .expect("matryoshka tier");
            tier_to_slice_proto(&tier)
        })
        .collect();
    AnalyzeQueryResponse {
        query: "distributed consensus".into(),
        offsets: OffsetMode::Utf8 as i32,
        detected_language: "en".into(),
        language_score: 0.95,
        fields: Vec::new(),
        filters: Vec::new(),
        residual_terms: Vec::new(),
        free_text: "distributed consensus".into(),
        dense_results: vec![QueryDenseResultProto {
            target_id: "primary".into(),
            model: Some(model_to_proto(&mref)),
            full: Some(tier_to_slice_proto(&full)),
            matryoshka,
        }],
        splade_results: Vec::new(),
    }
}

fn assert_invalid(resp: &AnalyzeQueryResponse, needle: &str) {
    let err = AnalyzeQueryResponse::from_msg(resp).expect_err("corrupted response must be rejected");
    assert_eq!(err.code, TURBO_E_INVALID_ARGUMENT, "{needle}: {err:?}");
    assert!(err.message.contains(needle), "expected {needle:?} in {:?}", err.message);
}

#[test]
fn round_trip_accepts_valid_dense_matryoshka_and_turboquant_slices() {
    let nz = non_zero_row();
    let zeros = [0.0f32; 16];
    for (raw, l2, tq) in [
        (&nz[..], true, None),
        (&nz[..], false, None),
        (&nz[..], true, Some((4, true))),
        (&nz[..], false, Some((3, false))),
        (&zeros[..], true, None),
        (&zeros[..], true, Some((4, true))),
        (&zeros[..], false, Some((2, false))),
    ] {
        let resp = build_dense_response(raw, l2, &[8], tq);
        let decoded = AnalyzeQueryResponse::from_msg(&resp.to_msg()).expect("valid response round-trips");
        assert_eq!(decoded, resp);
    }
}

#[test]
fn rejects_corrupted_slice_sha256() {
    let base = build_dense_response(&non_zero_row(), true, &[8], Some((4, false)));

    let mut bad_full = base.clone();
    bad_full.dense_results[0].full.as_mut().unwrap().sha256[0] ^= 0x01;
    assert_invalid(&bad_full, "dense.full.sha256");

    let mut bad_prefix = base;
    bad_prefix.dense_results[0].matryoshka[0].sha256[31] ^= 0x80;
    assert_invalid(&bad_prefix, "dense.matryoshka.sha256");
}

#[test]
fn rejects_inconsistent_slice_inv_norm() {
    let base = build_dense_response(&non_zero_row(), true, &[8], None);

    let mut bad_full = base.clone();
    bad_full.dense_results[0].full.as_mut().unwrap().inv_norm = 42.0;
    assert_invalid(&bad_full, "dense.full.inv_norm");

    let mut bad_prefix = base;
    bad_prefix.dense_results[0].matryoshka[0].inv_norm = 0.0;
    assert_invalid(&bad_prefix, "dense.matryoshka.inv_norm");

    let mut bad_zero = build_dense_response(&[0.0f32; 16], true, &[8], None);
    bad_zero.dense_results[0].full.as_mut().unwrap().inv_norm = 1.0;
    assert_invalid(&bad_zero, "dense.full.inv_norm");

    // A subnormal vector whose 1/||v||_2 overflows f32 must not pass with a forged finite inv_norm.
    let mut tiny = [0.0f32; 8];
    tiny[0] = f32::from_bits(1);
    let data = f32_bytes(&tiny);
    let mut subnormal = build_dense_response(&[0.0f32; 8], false, &[], None);
    subnormal.dense_results[0].full = Some(QueryVectorSliceProto {
        dim: 8,
        sha256: sha256(&data).0.to_vec(),
        data,
        inv_norm: 0.0,
        turboquant_bits: 0,
        turboquant_calibrate: false,
        turboquant_codes: Vec::new(),
    });
    assert_invalid(&subnormal, "dense.full.inv_norm");
}

#[test]
fn rejects_turboquant_fields_when_bits_zero_or_on_matryoshka() {
    let base = build_dense_response(&non_zero_row(), true, &[8], None);

    let mut cal_without_bits = base.clone();
    cal_without_bits.dense_results[0].full.as_mut().unwrap().turboquant_calibrate = true;
    assert_invalid(&cal_without_bits, "dense.full");

    let mut codes_without_bits = base.clone();
    codes_without_bits.dense_results[0].full.as_mut().unwrap().turboquant_codes = vec![1, 2, 3];
    assert_invalid(&codes_without_bits, "dense.full");

    let mref = sample_model();
    let tq_8 =
        build_tier_from_unnormalized("test", &mref, &non_zero_row()[..8], 8, 8, true, &[], true, Some((4, false)))
            .unwrap();
    let mut matryoshka_tq = base;
    matryoshka_tq.dense_results[0].matryoshka[0] = tier_to_slice_proto(&tq_8);
    assert_invalid(&matryoshka_tq, "dense.matryoshka");
}

#[test]
fn rejects_invalid_turboquant_codes_and_metadata_mismatches() {
    let nz = non_zero_row();
    let valid_tq4 = build_dense_response(&nz, true, &[8], Some((4, true)));
    let valid_codes = valid_tq4.dense_results[0].full.as_ref().unwrap().turboquant_codes.clone();

    let mut empty_codes_on_nonzero = valid_tq4.clone();
    empty_codes_on_nonzero.dense_results[0].full.as_mut().unwrap().turboquant_codes.clear();
    assert_invalid(&empty_codes_on_nonzero, "dense.full.turboquant_codes");

    let mut corrupt_codes = valid_tq4.clone();
    corrupt_codes.dense_results[0].full.as_mut().unwrap().turboquant_codes = b"not-tqpack01".to_vec();
    assert_invalid(&corrupt_codes, "dense.full.turboquant_codes");

    let mut nonzero_codes_on_zero_vec = build_dense_response(&[0.0f32; 16], true, &[], Some((4, true)));
    nonzero_codes_on_zero_vec.dense_results[0].full.as_mut().unwrap().turboquant_codes = valid_codes;
    assert_invalid(&nonzero_codes_on_zero_vec, "dense.full.turboquant_codes");

    let zero_bad_dim_data = f32_bytes(&[0.0f32; 10]);
    let mut zero_bad_dim = build_dense_response(&[0.0f32; 16], true, &[], None);
    zero_bad_dim.dense_results[0].full = Some(QueryVectorSliceProto {
        dim: 10,
        sha256: sha256(&zero_bad_dim_data).0.to_vec(),
        data: zero_bad_dim_data,
        inv_norm: 0.0,
        turboquant_bits: 4,
        turboquant_calibrate: false,
        turboquant_codes: Vec::new(),
    });
    assert_invalid(&zero_bad_dim, "dense.full.dim");

    let mut wrong_model = valid_tq4.clone();
    wrong_model.dense_results[0].model.as_mut().unwrap().id = "other/model".into();
    assert_invalid(&wrong_model, "dense.full.turboquant_codes");

    let mut wrong_bits = valid_tq4.clone();
    wrong_bits.dense_results[0].full.as_mut().unwrap().turboquant_bits = 3;
    assert_invalid(&wrong_bits, "dense.full.turboquant_codes");

    let mut wrong_calibrate = valid_tq4.clone();
    wrong_calibrate.dense_results[0].full.as_mut().unwrap().turboquant_calibrate = false;
    assert_invalid(&wrong_calibrate, "dense.full.turboquant_codes");

    let mref = sample_model();
    let tq_8 = build_tier_from_unnormalized("test", &mref, &nz[..8], 8, 8, true, &[], true, Some((4, true))).unwrap();
    let mut wrong_dim = valid_tq4.clone();
    wrong_dim.dense_results[0].full.as_mut().unwrap().turboquant_codes = tq_8.turboquant_compact;
    assert_invalid(&wrong_dim, "dense.full.turboquant_codes");

    // Codes claiming Normalization::Unit paired with a non-unit vector must be rejected.
    let unnorm_bytes = f32_bytes(&nz);
    let mut wrong_norm = valid_tq4;
    let full = wrong_norm.dense_results[0].full.as_mut().unwrap();
    full.data = unnorm_bytes.clone();
    full.inv_norm = compute_inv_norm(&nz);
    full.sha256 = sha256(&unnorm_bytes).0.to_vec();
    assert_invalid(&wrong_norm, "dense.full.turboquant_codes");
}
