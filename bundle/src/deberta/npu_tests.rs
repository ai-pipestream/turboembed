use std::path::PathBuf;

use turbo::backend::{TURBO_FORMAT_OPENVINO_IR, TURBO_FORMAT_SAFETENSORS, format_bit};
use turbo::bundle::Bundle;
use turbo::deberta::package::ENCODER_SEAL_FILE;
use turbo::manifest::{Format, GraphInput, GraphOutput};
use turbo_scratch::Scratch;

use super::*;
use crate::torch::tests::archive;

#[path = "../../tests/gliner2_fixture/mod.rs"]
mod gliner2_fixture;
use gliner2_fixture::{Inputs, SOURCE};

/// The token ids of the export's cases: a short one and a full frame.
const CASES: [&[u32]; 2] = [&[1, 4, 2], &[1, 5, 6, 7, 8, 9, 10, 2]];

/// A GLiNER2 package of the tiny encoder and an export of it. The IR's bytes
/// are not a graph: nothing here loads them, only a device does.
struct Fixture {
    dir: Scratch,
    package: PathBuf,
    export: PathBuf,
}

impl Fixture {
    fn new(tag: &str) -> Fixture {
        let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-npu-encoder-{tag}-{}", std::process::id())));
        fs::create_dir_all(&dir).unwrap();
        let from = Inputs::write(&dir);
        let package = dir.join("package");
        crate::gliner2::convert_files(
            &from.encoder_config,
            &from.gliner2_config,
            &from.checkpoint,
            &from.added_tokens,
            &from.spm,
            SOURCE,
            &package,
        )
        .unwrap();
        let export = dir.join("export");
        fs::create_dir(&export).unwrap();
        fs::write(export.join("model.xml"), "<net/>").unwrap();
        fs::write(export.join("model.bin"), [7; 64]).unwrap();
        let made = Fixture { dir, package, export };
        made.write_cases(0.0);
        made
    }

    /// The cases with the package encoder's rows, the last value `off` by
    /// that much, and a receipt of the files as they are.
    fn write_cases(&self, off: f32) {
        let (_, encoder) = PackageManifest::load(&self.package.join(ENCODER_SUBDIR)).unwrap();
        let mut rows: Vec<f32> =
            CASES.iter().flat_map(|ids| encoder.encode(ids, &vec![true; ids.len()]).unwrap().data().to_vec()).collect();
        *rows.last_mut().unwrap() += off;
        let ids: Vec<u8> = CASES.concat().iter().flat_map(|id| id.to_le_bytes()).collect();
        let rows: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        let npy = |dtype: &str, data: &[u8]| {
            let header = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': (1,), }}\n");
            let mut out = b"\x93NUMPY\x01\x00".to_vec();
            out.extend((header.len() as u16).to_le_bytes());
            out.extend(header.as_bytes());
            out.extend(data);
            out
        };
        let (ids, rows) = (npy("<i4", &ids), npy("<f4", &rows));
        fs::write(self.export.join("cases.npz"), archive(&[("ids.npy", &ids), ("expected.npy", &rows)])).unwrap();
        self.receipt(|_| ());
    }

    /// The export's receipt, after `change`.
    fn receipt(&self, change: impl FnOnce(&mut Value)) {
        let sha256 = |name: &str| digest(&fs::read(self.export.join(name)).unwrap());
        let measured: Vec<Value> =
            CASES.iter().map(|ids| json!({"length": ids.len(), "max_abs": 0.01, "min_cosine": 0.999999})).collect();
        let mut receipt = json!({
            "model": SOURCE.0, "openvino": "2026.3.0", "fixed_batch": 1, "fixed_seq": 8,
            "xml_sha256": sha256("model.xml"), "bin_sha256": sha256("model.bin"), "cases_sha256": sha256("cases.npz"),
            "cases": measured, "f16_cases": measured,
        });
        change(&mut receipt);
        fs::write(self.export.join("cpu.json"), serde_json::to_vec(&receipt).unwrap()).unwrap();
    }

    fn out(&self) -> PathBuf {
        self.dir.join("out")
    }

    fn add(&self) -> Result<f32> {
        write_npu_package(&self.package, &self.export, "arl-npu", &self.out())
    }

    /// The refusal of the package or the export as they are now. It leaves no
    /// package behind.
    fn refused(&self) -> String {
        let why = self.add().expect_err("a refusal");
        assert!(!self.out().exists(), "{why}");
        why
    }
}

/// The IR is the npu's encoder, on the architecture it was named for, and
/// every other backend keeps the weights.
#[test]
fn a_package_takes_its_export_as_the_npus_encoder() {
    let f = Fixture::new("add");
    assert_eq!(f.add().unwrap(), 0.0, "the rows are this encoder's own");
    let out = f.out();
    crate::gliner2::verify_package(&out).unwrap();

    let bundle = Bundle::open(&out.join(CORE_BUNDLE_SUBDIR)).unwrap();
    let m = &bundle.manifest;
    let ir = format_bit(TURBO_FORMAT_OPENVINO_IR);
    let at = turbo::model::choose(m, "npu", ir, "arl-npu").unwrap();
    let a = &m.artifacts[at];
    assert_eq!((a.name.as_str(), a.format), ("openvino-arl-npu-s8", Format::OpenvinoIr));
    assert_eq!((a.fixed_seq, a.fixed_batch), (8, 1));
    assert_eq!((a.graph_input, a.graph_output), (GraphInput::TokenIds, GraphOutput::HiddenStates));
    for (file, name) in a.files.iter().zip(["model.xml", "model.bin"]) {
        assert_eq!(bundle.read_verified(file).unwrap(), fs::read(f.export.join(name)).unwrap(), "{file}");
    }
    let receipt = digest(&fs::read(f.export.join("cpu.json")).unwrap());
    assert_eq!(a.produced_by.as_ref().unwrap().args, [format!("cpu.json sha256 {receipt}")]);
    let e = turbo::model::choose(m, "npu", ir, "lnl-npu").unwrap_err();
    assert!(e.message.contains("target arl-npu is not this device's lnl-npu"), "{}", e.message);
    for backend in ["cpu", "cuda", "levelzero", "metal"] {
        let at = turbo::model::choose(m, backend, format_bit(TURBO_FORMAT_SAFETENSORS), "").unwrap();
        assert_eq!(m.artifacts[at].name, "weights-f32", "{backend}");
    }

    // Everything else is the package's.
    for name in ["config.json", "spm.model", "model.safetensors", "encoder/weights.safetensors"] {
        assert_eq!(fs::read(out.join(name)).unwrap(), fs::read(f.package.join(name)).unwrap(), "{name}");
    }
    let shared = |p: &Path| {
        same_file(&p.join("encoder/weights.safetensors"), &p.join(CORE_BUNDLE_SUBDIR).join(WEIGHTS)).unwrap()
    };
    assert_eq!(shared(&out), shared(&f.package), "one weights file stays one");
    let seal = fs::read(out.join(ENCODER_SEAL_FILE)).unwrap();
    assert!(String::from_utf8(seal).unwrap().contains("openvino-arl-npu-s8"));

    let e = write_npu_package(&out, &f.export, "arl-npu", &f.dir.join("again")).unwrap_err();
    assert!(e.contains("already has an encoder of 8 tokens for arl-npu: \"openvino-arl-npu-s8\""), "{e}");
    let both = f.dir.join("both");
    write_npu_package(&out, &f.export, "lnl-npu", &both).unwrap();
    let both = Bundle::open(&both.join(CORE_BUNDLE_SUBDIR)).unwrap();
    let at = turbo::model::choose(&both.manifest, "npu", ir, "lnl-npu").unwrap();
    assert_eq!(both.manifest.artifacts[at].name, "openvino-lnl-npu-s8");
    assert!(turbo::model::shorter_frames(&both.manifest, at).is_empty());
}

/// An encoder of each length, whatever the order they are added in: the
/// longest is the model, the others are its shorter frames, and another
/// NPU's stays apart.
#[test]
fn a_package_takes_an_encoder_of_each_length() {
    let f = Fixture::new("lengths");
    let mut package = f.package.clone();
    for (n, (seq, arch)) in
        [(16, "arl-npu"), (8, "arl-npu"), (12, "lnl-npu"), (32, "arl-npu"), (12, "arl-npu")].into_iter().enumerate()
    {
        fs::write(f.export.join("model.xml"), format!("<net seq=\"{seq}\"/>")).unwrap();
        f.receipt(|r| r["fixed_seq"] = json!(seq));
        let out = f.dir.join(format!("out{n}"));
        write_npu_package(&package, &f.export, arch, &out).unwrap();
        package = out;
    }
    let bundle = Bundle::open(&package.join(CORE_BUNDLE_SUBDIR)).unwrap();
    let m = &bundle.manifest;
    let ir = format_bit(TURBO_FORMAT_OPENVINO_IR);
    let at = turbo::model::choose(m, "npu", ir, "arl-npu").unwrap();
    assert_eq!(m.artifacts[at].name, "openvino-arl-npu-s32");
    let shorter = turbo::model::shorter_frames(m, at);
    let names: Vec<&str> = shorter.iter().map(|&i| m.artifacts[i].name.as_str()).collect();
    assert_eq!(names, ["openvino-arl-npu-s8", "openvino-arl-npu-s12", "openvino-arl-npu-s16"]);
    for &i in shorter.iter().chain([&at]) {
        let a = &m.artifacts[i];
        let xml = bundle.read_verified(&a.files[0]).unwrap();
        assert_eq!(xml, format!("<net seq=\"{}\"/>", a.fixed_seq).as_bytes(), "{}", a.name);
    }

    // An IR for any NPU is already this one's, and no frame of another.
    let core = package.join(CORE_BUNDLE_SUBDIR);
    let mut manifest: Value = serde_json::from_slice(&fs::read(core.join("manifest.json")).unwrap()).unwrap();
    manifest["artifacts"][at]["target"] = json!("");
    manifest.as_object_mut().unwrap().remove("files");
    crate::seal::seal_manifest(manifest, &core).unwrap();
    write_package_seal(&package).unwrap();
    let e = write_npu_package(&package, &f.export, "mtl-npu", &f.dir.join("any")).unwrap_err();
    assert!(e.contains("already has an encoder"), "{e}");
}

#[test]
fn an_export_of_other_weights_is_refused() {
    let f = Fixture::new("weights");
    f.write_cases(SAME_WEIGHTS / 2.0);
    let near = f.add().unwrap();
    assert!((near - SAME_WEIGHTS / 2.0).abs() < 1e-6, "{near}");
    fs::remove_dir_all(f.out()).unwrap();
    for off in [SAME_WEIGHTS * 1.01, f32::NAN, f32::INFINITY] {
        f.write_cases(off);
        let why = f.refused();
        assert!(why.contains("not of this package's encoder: case 1 differs"), "{off}: {why}");
    }
}

#[test]
fn an_export_that_was_not_checked_is_refused() {
    type Change = fn(&mut Value);
    let f = Fixture::new("receipt");
    let changes: [(&str, Change); 9] = [
        ("no F16 check", |r| drop(r.as_object_mut().unwrap().remove("f16_cases"))),
        ("no F16 check", |r| drop(r["f16_cases"].as_array_mut().unwrap().pop())),
        ("outside the limits", |r| r["f16_cases"][1]["max_abs"] = json!(0.025)),
        ("outside the limits", |r| r["cases"][0]["min_cosine"] = json!(0.99998)),
        ("model.xml: not the file", |r| r["xml_sha256"] = json!("0".repeat(64))),
        ("model.bin: not the file", |r| r["bin_sha256"] = json!("0".repeat(64))),
        ("cases.npz: not the file", |r| r["cases_sha256"] = json!("0".repeat(64))),
        ("a frame of 4096 tokens", |r| r["fixed_seq"] = json!(4096)),
        ("a batch of 2 frames", |r| r["fixed_batch"] = json!(2)),
    ];
    for (want, change) in changes {
        f.receipt(change);
        let why = f.refused();
        assert!(why.contains(want), "{want}: {why}");
    }
    // Every token of the archive belongs to a case the receipt names.
    f.receipt(|r| r["cases"][0]["length"] = json!(2));
    assert!(f.refused().contains("cases.npz: 11 tokens"));
}

#[test]
fn another_kind_of_package_or_device_is_refused() {
    let f = Fixture::new("kind");
    let there = || fs::read_dir(&*f.dir).unwrap().count();
    let before = there();
    for arch in ["arl", "-npu", "intel-npu-", "ARL-npu", "a/b-npu", "../../../arl-npu", "intel-npu-../643e"] {
        let e = write_npu_package(&f.package, &f.export, arch, &f.out()).unwrap_err();
        assert!(e.contains("not an arch label of the npu backend"), "{arch}: {e}");
        assert_eq!(there(), before, "{arch}: something was written");
    }
    // As the device lists an NPU it has no name for.
    write_npu_package(&f.package, &f.export, "intel-npu-643e", &f.out()).unwrap();
    fs::remove_dir_all(f.out()).unwrap();
    fs::create_dir(f.out()).unwrap();
    assert!(f.add().unwrap_err().contains("the output directory must be new"));
    assert!(f.out().is_dir(), "a directory that was there stays");
    fs::remove_dir(f.out()).unwrap();

    // GLiREL's encoder misses the limits on the NPU.
    fs::write(f.package.join("glirel.json"), "{}").unwrap();
    assert!(f.refused().contains("a GLiREL encoder misses the accuracy limits on the NPU"));
    let e = write_npu_package(&f.export, &f.export, "arl-npu", &f.out()).unwrap_err();
    assert!(e.contains("not a GLiNER or GLiNER2 package"), "{e}");
}
