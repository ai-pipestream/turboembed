use std::path::Path;

use super::*;

#[test]
fn weights_load_rejects_out_of_bounds_artifact_index() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/tiny-bert-bundle");
    let bundle = Bundle::open(&dir).expect("tiny-bert-bundle opens");
    let err = match Weights::load(&bundle, bundle.manifest.artifacts.len()) {
        Ok(_) => panic!("out-of-bounds artifact index must fail"),
        Err(e) => e,
    };
    assert_eq!(err.code, INVALID_ARGUMENT);
}

#[test]
fn only_the_cpu_cuda_levelzero_and_metal_run_a_banded_model() {
    for b in ["cpu", "cuda", "levelzero", "metal"] {
        assert!(runs_band(b, 16).is_ok(), "{b}");
    }
    for b in ["npu", "hailo"] {
        assert!(runs_band(b, 0).is_ok());
        let e = runs_band(b, 16).err().unwrap();
        assert_eq!(e.code, UNSUPPORTED);
        assert!(e.message.contains(&format!("the {b} backend has no limited-lookahead attention")), "{}", e.message);
    }
}

#[test]
fn only_the_cpu_cuda_levelzero_and_metal_run_a_rotary_model() {
    use crate::backend::{TURBO_FAMILY_MODERNBERT, TURBO_FAMILY_NOMIC_BERT};
    for family in [TURBO_FAMILY_MODERNBERT, TURBO_FAMILY_NOMIC_BERT] {
        for b in ["cpu", "cuda", "levelzero", "metal"] {
            assert!(runs_family(b, family).is_ok());
        }
        for b in ["npu", "hailo"] {
            let e = runs_family(b, family).err().unwrap();
            assert_eq!(e.code, UNSUPPORTED);
            assert!(
                e.message
                    .contains(&format!("the {b} backend has no encoder for it yet; use cpu, cuda, levelzero or metal")),
                "{}",
                e.message
            );
        }
    }
}

#[test]
fn deberta_family_requires_a_compatible_backend() {
    for b in ["cpu", "cuda", "levelzero", "metal", "hailo", "npu"] {
        assert!(runs_family(b, TURBO_FAMILY_DEBERTA_V2).is_ok(), "{b}");
    }
    let e = runs_family("other", TURBO_FAMILY_DEBERTA_V2).err().unwrap();
    assert_eq!(e.code, UNSUPPORTED);
    assert!(e.message.contains("the other backend has no DeBERTa-v2 encoder"), "{}", e.message);
}

/// Rule 6 skips an artifact whose backend has no attention for the band
/// or no encoder for the family, with the reason runs_band or runs_family
/// gives, rather than choosing it for a load that refuses it after hashing.
#[test]
fn choose_skips_an_artifact_whose_backend_cannot_run_the_band_or_the_family() {
    use crate::manifest::{Family, PositionEmbedding};
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/tiny-bert-bundle");
    let mut bundle = Bundle::open(&dir).expect("tiny-bert-bundle opens");
    let safetensors = format_bit(crate::backend::TURBO_FORMAT_SAFETENSORS);
    let m = &mut bundle.manifest;
    assert_eq!(m.artifacts[0].backends, ["cuda", "metal", "levelzero", "cpu"]);
    for b in ["cpu", "cuda", "metal", "levelzero"] {
        assert_eq!(choose(m, b, safetensors, "").unwrap(), 0, "{b}");
    }

    m.architecture.as_mut().unwrap().lookahead = Some(4);
    m.artifacts[0].backends.push("npu".into());
    for b in ["cpu", "cuda", "levelzero", "metal"] {
        assert_eq!(choose(m, b, safetensors, "").unwrap(), 0, "{b}");
    }
    let e = choose(m, "npu", safetensors, "").unwrap_err();
    assert_eq!(e.code, BUNDLE_NO_ARTIFACT);
    let why = "weights-f32: architecture.lookahead 4: the npu backend has no limited-lookahead attention";
    assert!(e.message.contains(why), "{}", e.message);

    let a = m.architecture.as_mut().unwrap();
    a.lookahead = None;
    (a.family, a.position_embedding) = (Family::DebertaV2, PositionEmbedding::Relative);
    for b in ["cpu", "cuda", "metal", "levelzero"] {
        assert_eq!(choose(m, b, safetensors, "").unwrap(), 0, "{b}");
    }
    // A reason that comes first is the one given: npu loads no raw weights.
    let npu = format_bit(crate::backend::TURBO_FORMAT_OPENVINO_IR);
    let e = choose(m, "npu", npu, "").unwrap_err();
    assert_eq!(e.code, BUNDLE_NO_ARTIFACT);
    assert!(
        e.message.contains("weights-f32: FORMAT_SAFETENSORS is not a format the npu backend loads"),
        "{}",
        e.message
    );

    let a = m.architecture.as_mut().unwrap();
    (a.family, a.position_embedding) = (Family::Modernbert, PositionEmbedding::Rotary);
    let e = choose(m, "npu", safetensors, "").unwrap_err();
    assert_eq!(e.code, BUNDLE_NO_ARTIFACT);
    let why = "weights-f32: FAMILY_MODERNBERT: the npu backend has no encoder for it yet";
    assert!(e.message.contains(why), "{}", e.message);
}

/// A package's compiled DeBERTa-v2 encoder is the npu's artifact, on the
/// device generation it names, and every other backend keeps the weights.
#[test]
fn choose_takes_the_compiled_deberta_encoder_on_the_npu_it_names() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/tiny-deberta-bundle");
    let open = || Bundle::open(&dir).expect("tiny-deberta-bundle opens").manifest;
    let m = &mut open();
    let compiled = m.artifacts.len();
    m.artifacts.push(Artifact {
        name: "openvino".into(),
        format: Format::OpenvinoIr,
        backends: vec!["npu".into()],
        target: "arl-npu".into(),
        ..open().artifacts.remove(0)
    });
    let ir = format_bit(crate::backend::TURBO_FORMAT_OPENVINO_IR);
    assert_eq!(choose(m, "npu", ir, "arl-npu").unwrap(), compiled);
    let e = choose(m, "npu", ir, "lnl-npu").unwrap_err();
    assert_eq!(e.code, BUNDLE_NO_ARTIFACT);
    assert!(e.message.contains("openvino: target arl-npu is not this device's lnl-npu"), "{}", e.message);
    let safetensors = format_bit(crate::backend::TURBO_FORMAT_SAFETENSORS);
    for b in ["cpu", "cuda", "metal", "levelzero"] {
        assert_eq!(choose(m, b, safetensors, "").unwrap(), 0, "{b}");
    }
}

/// Two npu cuts of one model: the option takes either wherever the
/// manifest lists it, and a bundle without it has no artifact, whatever
/// else the device could load.
#[test]
fn choose_input_takes_the_artifact_that_starts_where_it_is_asked_to() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/tiny-bert-bundle");
    let open = || Bundle::open(&dir).expect("tiny-bert-bundle opens").manifest;
    let ir = format_bit(crate::backend::TURBO_FORMAT_OPENVINO_IR);
    let m = &mut open();
    let cut = |name: &str, input| Artifact {
        name: name.into(),
        format: Format::OpenvinoIr,
        backends: vec!["npu".into()],
        graph_input: input,
        ..open().artifacts.remove(0)
    };
    let cuts = [cut("ids", GraphInput::TokenIds), cut("rows", GraphInput::Embeddings)];
    m.artifacts.extend(cuts);
    let (ids, rows) = (m.artifacts.len() - 2, m.artifacts.len() - 1);

    assert_eq!(choose(m, "npu", ir, "").unwrap(), ids);
    assert_eq!(choose_input(m, "npu", ir, "", None).unwrap(), ids);
    assert_eq!(choose_input(m, "npu", ir, "", Some(GraphInput::TokenIds)).unwrap(), ids);
    assert_eq!(choose_input(m, "npu", ir, "", Some(GraphInput::Embeddings)).unwrap(), rows);

    m.artifacts.pop();
    let e = choose_input(m, "npu", ir, "", Some(GraphInput::Embeddings)).unwrap_err();
    assert_eq!(e.code, BUNDLE_NO_ARTIFACT);
    let why = "ids: graph_input INPUT_TOKEN_IDS is not the INPUT_EMBEDDINGS asked for";
    assert!(e.message.contains(why), "{}", e.message);
}

/// A backend keys on the digest the manifest recorded, so it must be
/// the bytes sha256sum prints, and never a partial parse.
#[test]
fn a_manifest_digest_is_its_bytes_or_all_zero() {
    let hex = turbo_sha256::sha256(b"weights").to_hex();
    assert_eq!(digest(&hex), turbo_sha256::sha256(b"weights").0);
    for bad in ["", &hex[..62], &hex.to_uppercase(), &format!("{}zz", &hex[..62])] {
        assert_eq!(digest(bad), [0; 32], "{bad:?}");
    }
}
