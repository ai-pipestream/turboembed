//! int8 and ubinary vectors over ModelInfer (docs/kserve.md, Quantization):
//! the `quantization` parameter and the `int8_ranges` input, against the
//! codes of the same request's f32 vectors, typed and raw, and the
//! refusals by field; and the code outputs `vectors_int8` and
//! `vectors_ubinary`, which one run answers beside `vectors`.

#[path = "kserve/mod.rs"]
mod kserve;

use kserve::*;
use turbo::quantize::{self, Quantization};

const TEXTS: [&str; 3] = ["The quick brown fox", "reset a password", "a"];

/// The per-dimension minimums, then maximums, of `rows`.
fn ranges_of(rows: &[Vec<f32>]) -> Vec<f32> {
    let dim = rows[0].len();
    let min = (0..dim).map(|d| rows.iter().map(|r| r[d]).fold(f32::INFINITY, f32::min));
    let max = (0..dim).map(|d| rows.iter().map(|r| r[d]).fold(f32::NEG_INFINITY, f32::max));
    min.chain(max).collect()
}

fn fp32(v: &[f32]) -> InferTensorContents {
    InferTensorContents { fp32_contents: v.to_vec(), ..Default::default() }
}

fn with_ranges(mut r: ModelInferRequest, ranges: &[f32], raw: bool) -> ModelInferRequest {
    let width = (ranges.len() / 2) as i64;
    if raw {
        r.inputs.push(input("int8_ranges", "FP32", &[2, width], None));
        r.raw_input_contents.push(ranges.iter().flat_map(|v| v.to_le_bytes()).collect());
    } else {
        r.inputs.push(input("int8_ranges", "FP32", &[2, width], Some(fp32(ranges))));
    }
    r
}

/// The one output's datatype, shape and bytes.
fn codes(r: &ModelInferResponse) -> (String, Vec<i64>, Vec<u8>) {
    let o = &r.outputs[0];
    (o.datatype.clone(), o.shape.clone(), r.raw_output_contents[0].to_vec())
}

#[tokio::test]
async fn int8_and_ubinary_are_the_codes_of_the_f32_vectors() {
    let (s, mut c) = serve(1).await;
    let rows = embed(&mut c, texts(&TEXTS)).await;
    let dim = rows[0].len();
    let ranges = ranges_of(&rows);
    let flat = rows.concat();
    for (q, name, datatype) in
        [(Quantization::Int8, "QUANTIZE_INT8", "INT8"), (Quantization::UBinary, "QUANTIZE_UBINARY", "UINT8")]
    {
        let mut want = vec![0u8; rows.len() * q.row_bytes(dim)];
        quantize::rows(q, &flat, dim, &ranges, &mut want);
        for raw in [false, true] {
            let base = if raw { raw_texts(&TEXTS.map(str::as_bytes)) } else { texts(&TEXTS) };
            let mut r = with(base, "quantization", st(name));
            if q == Quantization::Int8 {
                r = with_ranges(r, &ranges, raw);
            }
            let res = c.model_infer(r).await.unwrap().into_inner();
            let width = q.row_bytes(dim) as i64;
            assert_eq!(codes(&res), (datatype.to_string(), vec![3, width], want.clone()), "{name} raw {raw}");
            let p = |k: &str| res.parameters[k].parameter_choice.clone();
            assert_eq!(p("dim"), Some(int(dim as i64)), "dim counts dimensions");
            assert_eq!(p("bytes"), Some(int(want.len() as i64)));
            assert!(!res.parameters.contains_key("zero_rows"), "{name} raw {raw}");
        }
    }
    // QUANTIZE_NONE is the f32 vectors.
    assert_eq!(embed(&mut c, with(texts(&TEXTS), "quantization", st("QUANTIZE_NONE"))).await, rows);
    s.stop().await;
}

#[tokio::test]
async fn quantization_refusals_name_their_field() {
    let (s, mut c) = serve(1).await;
    let rows = embed(&mut c, texts(&TEXTS)).await;
    let ranges = ranges_of(&rows);
    let int8 = || with(texts(&TEXTS), "quantization", st("QUANTIZE_INT8"));
    // INT8 without ranges, and ranges with another quantization: the library's.
    let e = refused(&mut c, int8()).await;
    assert_eq!(refusal(&e), (Code::InvalidArgument, 256, 8), "{}", e.message());
    assert!(e.message().contains("field 8 (int8_ranges)"), "{}", e.message());
    let e =
        refused(&mut c, with_ranges(with(texts(&TEXTS), "quantization", st("QUANTIZE_UBINARY")), &ranges, false)).await;
    assert_eq!(refusal(&e), (Code::InvalidArgument, 256, 8), "{}", e.message());
    // A table narrower than the vectors: the server's, before the library reads it.
    let e = refused(&mut c, with_ranges(int8(), &ranges[..16], false)).await;
    assert_eq!(refusal(&e), (Code::InvalidArgument, 256, 8), "{}", e.message());
    assert!(e.message().contains("is [2, 8] and the vectors are 32 wide"), "{}", e.message());
    // A table of another datatype or shape.
    let mut r = with_ranges(int8(), &ranges, false);
    r.inputs[1].datatype = "FP64".into();
    let e = refused(&mut c, r).await;
    assert_eq!(refusal(&e), (Code::InvalidArgument, 256, 0), "{}", e.message());
    let mut r = with_ranges(int8(), &ranges, false);
    r.inputs[1].shape = vec![4, 16];
    let e = refused(&mut c, r).await;
    assert_eq!(refusal(&e).1, 260, "{}", e.message());
    // An unknown constant, and the parameter as a number.
    let e = refused(&mut c, with(texts(&TEXTS), "quantization", st("INT8"))).await;
    assert_eq!(refusal(&e).1, 262, "{}", e.message());
    let e = refused(&mut c, with(texts(&TEXTS), "quantization", int(2))).await;
    assert_eq!(refusal(&e), (Code::InvalidArgument, 256, 7), "{}", e.message());
    s.stop().await;
}

fn asking(mut r: ModelInferRequest, names: &[&str]) -> ModelInferRequest {
    r.outputs =
        names.iter().map(|n| InferRequestedOutputTensor { name: (*n).into(), parameters: HashMap::new() }).collect();
    r
}

/// Each output's name, datatype, shape and bytes.
fn outputs(r: &ModelInferResponse) -> Vec<(String, String, Vec<i64>, Vec<u8>)> {
    assert_eq!(r.outputs.len(), r.raw_output_contents.len());
    r.outputs
        .iter()
        .zip(&r.raw_output_contents)
        .map(|(o, b)| (o.name.clone(), o.datatype.clone(), o.shape.clone(), b.to_vec()))
        .collect()
}

/// Forward passes of the tiny model so far.
fn passes(s: &Server) -> u64 {
    let line = format!("turbo_kserve_model_device_seconds_count{{model=\"{NAME}\"}} ");
    s.metrics().lines().find_map(|l| l.strip_prefix(&line)).map_or(0, |n| n.parse().unwrap())
}

/// The acceptance test of #3814: one ModelInfer naming `vectors`,
/// `vectors_int8` and `vectors_ubinary` runs the encoder once, and each
/// output is, byte for byte, what a call with that one quantization
/// answers, in the order the request names them, typed and raw.
#[tokio::test]
async fn one_run_answers_every_named_output_as_its_own_call_would() {
    let (s, mut c) = serve(1).await;
    let f32 = c.model_infer(texts(&TEXTS)).await.unwrap().into_inner();
    let rows = vectors(&f32);
    let ranges = ranges_of(&rows);
    let i8 = c.model_infer(with_ranges(with(texts(&TEXTS), "quantization", st("QUANTIZE_INT8")), &ranges, false));
    let i8 = i8.await.unwrap().into_inner();
    let ub = c.model_infer(with(texts(&TEXTS), "quantization", st("QUANTIZE_UBINARY"))).await.unwrap().into_inner();
    let alone = |name: &str, r: &ModelInferResponse| {
        let (datatype, shape, bytes) = codes(r);
        (name.to_string(), datatype, shape, bytes)
    };
    let want = [alone("vectors_ubinary", &ub), alone("vectors", &f32), alone("vectors_int8", &i8)];
    for raw in [false, true] {
        let base = if raw { raw_texts(&TEXTS.map(str::as_bytes)) } else { texts(&TEXTS) };
        let r = asking(with_ranges(base, &ranges, raw), &["vectors_ubinary", "vectors", "vectors_int8"]);
        let before = passes(&s);
        let res = c.model_infer(r).await.unwrap().into_inner();
        assert_eq!(passes(&s), before + 1, "one encoder run, raw {raw}");
        assert_eq!(outputs(&res), want, "raw {raw}");
        // The response parameters are the F32 run's, as for `vectors` alone.
        for k in ["dim", "dtype", "bytes", "input_tokens", "truncated_rows", "zero_rows"] {
            assert_eq!(res.parameters[k], f32.parameters[k], "{k}, raw {raw}");
        }
    }
    // A code output alone, and float with packed bits: no table needed.
    let res = c.model_infer(asking(texts(&TEXTS), &["vectors_ubinary"])).await.unwrap().into_inner();
    assert_eq!(outputs(&res), want[..1]);
    let r = with(asking(texts(&TEXTS), &["vectors", "vectors_ubinary"]), "quantization", st("QUANTIZE_NONE"));
    let res = c.model_infer(r).await.unwrap().into_inner();
    assert_eq!(outputs(&res), [want[1].clone(), want[0].clone()]);
    s.stop().await;
}

/// The model lists every output it can name, each with its datatype.
#[tokio::test]
async fn metadata_lists_the_code_outputs() {
    let (s, mut c) = serve(1).await;
    let m = c.model_metadata(ModelMetadataRequest { name: NAME.into(), version: String::new() }).await.unwrap();
    let got: Vec<(String, String)> = m.into_inner().outputs.into_iter().map(|t| (t.name, t.datatype)).collect();
    let want = [("vectors", "FP32"), ("vectors_int8", "INT8"), ("vectors_ubinary", "UINT8")];
    assert_eq!(got, want.map(|(n, d)| (n.to_string(), d.to_string())));
    s.stop().await;
}

#[tokio::test]
async fn coded_refusals_name_their_field() {
    let (s, mut c) = serve(1).await;
    let rows = embed(&mut c, texts(&TEXTS)).await;
    let ranges = ranges_of(&rows);
    let both = || asking(texts(&TEXTS), &["vectors", "vectors_ubinary"]);
    let int8 = || asking(texts(&TEXTS), &["vectors", "vectors_int8"]);
    // The run must be F32: each output names its own codes.
    for q in ["QUANTIZE_INT8", "QUANTIZE_UBINARY"] {
        let e = refused(&mut c, with_ranges(with(int8(), "quantization", st(q)), &ranges, false)).await;
        assert_eq!(refusal(&e), (Code::InvalidArgument, 256, 7), "{}", e.message());
        assert!(e.message().contains(&format!("parameter quantization is {q}")), "{}", e.message());
    }
    // `int8_ranges` exactly when `vectors_int8` is named.
    let e = refused(&mut c, int8()).await;
    assert_eq!(refusal(&e), (Code::InvalidArgument, 256, 8), "{}", e.message());
    assert!(e.message().contains("`vectors_int8` needs the `int8_ranges` input"), "{}", e.message());
    let e = refused(&mut c, with_ranges(both(), &ranges, false)).await;
    assert_eq!(refusal(&e), (Code::InvalidArgument, 256, 8), "{}", e.message());
    assert!(e.message().contains("no requested output is `vectors_int8`"), "{}", e.message());
    // A table narrower than the vectors, and one the core cannot code by.
    let e = refused(&mut c, with_ranges(int8(), &ranges[..16], false)).await;
    assert_eq!(refusal(&e), (Code::InvalidArgument, 256, 8), "{}", e.message());
    assert!(e.message().contains("is [2, 8] and the vectors are 32 wide"), "{}", e.message());
    let mut upside_down = ranges.clone();
    upside_down.swap(0, 32);
    let e = refused(&mut c, with_ranges(int8(), &upside_down, false)).await;
    assert_eq!(refusal(&e), (Code::InvalidArgument, 256, 8), "{}", e.message());
    assert!(e.message().contains("dimension 0's minimum"), "{}", e.message());
    // An output named twice, and one the model does not have.
    for names in [&["vectors_ubinary", "vectors", "vectors_ubinary"][..], &["vectors", "vectors_fp16"][..]] {
        let e = refused(&mut c, asking(texts(&TEXTS), names)).await;
        assert_eq!(refusal(&e), (Code::InvalidArgument, 256, 0), "{names:?}: {}", e.message());
    }
    s.stop().await;
}

/// Where a coded request's table is checked (docs/kserve.md, Several
/// outputs from one run): its width before the write, its presence and
/// values after the write's own checks, and both before the run. So with
/// a second fault the write finds (`max_tokens` 1 leaves no room, field
/// 2), a missing or stray table is refused for that fault, where the
/// `QUANTIZE_INT8` call names field 8 from among its options; a narrow
/// table is still field 8. Nothing runs the encoder.
#[tokio::test]
async fn a_coded_table_is_checked_after_the_write_and_before_the_run() {
    let (s, mut c) = serve(1).await;
    let ranges = ranges_of(&embed(&mut c, texts(&TEXTS)).await);
    let tight = |r: ModelInferRequest| with(r, "max_tokens", int(1));
    let before = passes(&s);
    let e = refused(&mut c, tight(with(texts(&TEXTS), "quantization", st("QUANTIZE_INT8")))).await;
    assert_eq!(refusal(&e), (Code::InvalidArgument, 256, 8), "the library's table check: {}", e.message());
    let missing = tight(asking(texts(&TEXTS), &["vectors", "vectors_int8"]));
    let stray = tight(with_ranges(asking(texts(&TEXTS), &["vectors", "vectors_ubinary"]), &ranges, false));
    for r in [missing, stray] {
        let e = refused(&mut c, r).await;
        assert_eq!(refusal(&e), (Code::InvalidArgument, 256, 2), "the write's own check: {}", e.message());
        assert!(e.message().contains("max_tokens 1"), "{}", e.message());
    }
    let narrow = tight(with_ranges(asking(texts(&TEXTS), &["vectors", "vectors_int8"]), &ranges[..16], false));
    let e = refused(&mut c, narrow).await;
    assert_eq!(refusal(&e), (Code::InvalidArgument, 256, 8), "the width, before the write: {}", e.message());
    assert_eq!(passes(&s), before, "no refused request ran the encoder");
    s.stop().await;
}
