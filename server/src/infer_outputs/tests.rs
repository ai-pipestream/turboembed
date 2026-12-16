use std::collections::HashMap;

use turbo::{TURBO_QUANTIZE_INT8, TURBO_QUANTIZE_UBINARY};

use super::*;
use crate::api::TURBO_E_INVALID_ARGUMENT;
use crate::proto::InferParameter;
use crate::proto::infer_parameter::ParameterChoice;
use crate::proto::model_infer_request::InferRequestedOutputTensor;

fn asking(names: &[&str]) -> ModelInferRequest {
    let outputs =
        names.iter().map(|n| InferRequestedOutputTensor { name: (*n).into(), parameters: HashMap::new() }).collect();
    ModelInferRequest { outputs, ..Default::default() }
}

fn table(min: &[f32], max: &[f32]) -> Option<Int8Ranges> {
    Some(Int8Ranges { values: min.iter().chain(max).copied().collect(), width: min.len() as u32 })
}

#[test]
fn only_a_named_code_output_makes_a_coded_request() {
    for plain in [&[][..], &[VECTORS][..]] {
        assert!(requested(&asking(plain)).unwrap().is_none(), "{plain:?}");
    }
    let got = requested(&asking(&[VECTORS_UBINARY, VECTORS, VECTORS_INT8])).unwrap().unwrap();
    assert_eq!(
        got,
        [(VECTORS_UBINARY, Quantization::UBinary), (VECTORS, Quantization::F32), (VECTORS_INT8, Quantization::Int8)],
        "the request's order"
    );
    assert_eq!(requested(&asking(&[VECTORS_INT8])).unwrap().unwrap(), [(VECTORS_INT8, Quantization::Int8)]);
}

#[test]
fn an_unknown_repeated_or_parameterized_output_is_refused_by_name() {
    for (names, says) in [
        (&["embeddings"][..], "requested output `embeddings`: the outputs are `vectors`, `vectors_int8` and"),
        (&[VECTORS, VECTORS][..], "requested output `vectors` is named more than once"),
        (&[VECTORS_INT8, VECTORS, VECTORS_INT8][..], "requested output `vectors_int8` is named more than once"),
    ] {
        let e = requested(&asking(names)).unwrap_err();
        assert_eq!((e.code, e.field), (TURBO_E_INVALID_ARGUMENT, 0), "{names:?}");
        assert!(e.message.contains(says), "{names:?}: {}", e.message);
    }
    let mut r = asking(&[VECTORS, VECTORS_UBINARY]);
    let one = InferParameter { parameter_choice: Some(ParameterChoice::Int64Param(1)) };
    r.outputs[1].parameters.insert("x".into(), one);
    let e = requested(&r).unwrap_err();
    assert_eq!(e.message, "requested output `vectors_ubinary` has parameters; none are defined");
}

#[test]
fn a_coded_request_leaves_the_run_f32() {
    let ub = || vec![(VECTORS, Quantization::F32), (VECTORS_UBINARY, Quantization::UBinary)];
    for q in [TURBO_QUANTIZE_MODEL, TURBO_QUANTIZE_NONE] {
        assert!(coded(ub(), q, None).is_ok(), "{q}");
    }
    for (q, name) in [(TURBO_QUANTIZE_INT8, "QUANTIZE_INT8"), (TURBO_QUANTIZE_UBINARY, "QUANTIZE_UBINARY")] {
        let e = coded(ub(), q, None).err().unwrap();
        assert_eq!((e.code, e.field), (TURBO_E_INVALID_ARGUMENT, 7), "{name}");
        assert!(e.message.contains(&format!("parameter quantization is {name}")), "{}", e.message);
    }
}

#[test]
fn the_table_is_the_writes_width_given_exactly_for_int8_and_codable() {
    let i8 = |r| coded(vec![(VECTORS_INT8, Quantization::Int8)], TURBO_QUANTIZE_MODEL, r).ok().unwrap();
    let ub = |r| coded(vec![(VECTORS_UBINARY, Quantization::UBinary)], TURBO_QUANTIZE_MODEL, r).ok().unwrap();
    let good = i8(table(&[-1.0, 0.0], &[1.0, 0.5]));
    assert!(good.check_width(|| Ok(2)).is_ok() && good.check_table().is_ok());
    let e = good.check_width(|| Ok(3)).unwrap_err();
    assert_eq!((e.field, e.message.as_str()), (8, "input `int8_ranges` is [2, 2] and the vectors are 3 wide"));
    // No table: no width is read, and only `vectors_int8` needs one.
    assert!(ub(None).check_width(|| panic!("no width is read")).is_ok());
    assert!(ub(None).check_table().is_ok());
    let e = i8(None).check_table().unwrap_err();
    assert_eq!((e.field, e.message.as_str()), (8, "requested output `vectors_int8` needs the `int8_ranges` input"));
    let e = ub(table(&[-1.0], &[1.0])).check_table().unwrap_err();
    assert_eq!(
        (e.field, e.message.as_str()),
        (8, "input `int8_ranges` is given, and no requested output is `vectors_int8`")
    );
    // A table the core cannot code by: the library's own words for it.
    for (min, max) in [(1.0, -1.0), (f32::NAN, 1.0), (0.0, f32::INFINITY)] {
        let e = i8(table(&[min], &[max])).check_table().unwrap_err();
        let want = quantize::check_int8_ranges(&[min, max]).unwrap_err();
        assert_eq!((e.code, e.field, e.message), (TURBO_E_INVALID_ARGUMENT, 8, want), "{min} {max}");
    }
}

#[test]
fn codes_are_the_cores_codes_of_each_row() {
    // Three rows of ten: a last ubinary byte the width does not fill, a
    // zero (no sign bit), the int8 table's ends, and a value off each end.
    let rows: [[f32; 10]; 3] = [
        [0.5, -0.25, 0.0, 1.0, -1.0, 0.125, -0.0, 0.75, -0.5, 0.3],
        [-0.9, 0.9, 0.01, -0.01, 2.0, -2.0, 0.6, -0.6, 0.0, 1e-7],
        [0.1; 10],
    ];
    let flat: Vec<f32> = rows.concat();
    let le: Vec<u8> = flat.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ranges: Vec<f32> =
        (0..10).map(|d| -1.0 + d as f32 * 0.05).chain((0..10).map(|d| 1.0 - d as f32 * 0.03)).collect();
    for (q, table) in
        [(Quantization::Int8, &ranges[..]), (Quantization::UBinary, &[][..]), (Quantization::F32, &[][..])]
    {
        let mut want = vec![0u8; 3 * q.row_bytes(10)];
        quantize::rows(q, &flat, 10, table, &mut want);
        assert_eq!(codes(q, &le, 10, table), want, "{q:?}");
    }
    assert_eq!(codes(Quantization::UBinary, &le, 10, &[])[..2], [0b1001_0101, 0b0100_0000]);
    assert!(codes(Quantization::Int8, &[], 0, &[]).is_empty());
}
