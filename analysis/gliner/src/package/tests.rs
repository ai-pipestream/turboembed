use super::*;
use crate::{Decode, ExtractionSchema};
use turbo_scratch::Scratch;

fn fixture(tag: &str) -> Scratch {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let source = root.join("testdata/tiny-deberta-bundle");
    let pkg = Scratch::at(std::env::temp_dir().join(format!("turbo-gliner-{tag}-{}", std::process::id())));
    fs::create_dir_all(&pkg).unwrap();
    let weights = fs::read(source.join("weights/model.safetensors")).unwrap();
    let heads = include_bytes!("../../tests/fixtures/heads.safetensors");
    let spm = fs::read(root.join("testdata/sentencepiece/unigram-identity.model")).unwrap();
    let config = turbo::deberta::Config {
        hidden: 32,
        intermediate: 64,
        heads: 4,
        layers: 2,
        vocabulary: 30522,
        max_sequence: 128,
        position_buckets: 8,
        max_relative_positions: 512,
        layer_norm_eps: 1e-7,
    };
    let provenance = ("turboembed/tiny-deberta", "0000000000000000000000000000000000000001", "Apache-2.0");
    turbo_bundle::deberta::write_package(config.clone(), &weights, "", provenance, &pkg.join(ENCODER_SUBDIR)).unwrap();
    // As the converters do: the bundle gets the native file's bytes, so it shares that file.
    let native = fs::read(pkg.join(ENCODER_SUBDIR).join("weights.safetensors")).unwrap();
    turbo_bundle::deberta::write_core_bundle(&config, &native, &spm, provenance, &pkg).unwrap();
    let manifest = Manifest {
        version: 1,
        config: Config {
            hidden: 16,
            projection_factor: 4,
            prompt_factor: 4,
            out_project_mlp: true,
            token_level: false,
            prompt_projection: true,
            max_width: 3,
            entity_token: 30000,
            separator_token: 30001,
            cls_token: 101,
            eos_token: 102,
        },
        encoder_sha256: digest(&fs::read(pkg.join(ENCODER_SUBDIR).join("deberta.json")).unwrap()),
        heads_sha256: digest(heads),
        tokenizer_sha256: digest(&spm),
    };
    fs::write(pkg.join("gliner.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
    fs::write(pkg.join("heads.safetensors"), heads).unwrap();
    fs::write(pkg.join("spm.model"), spm).unwrap();
    pkg
}

#[test]
fn heads_export_can_retry_after_copy_error() {
    let source = fixture("retry-export");
    let dest = source.join("export");
    let weights = source.join("encoder/weights.safetensors");
    let backup = weights.with_extension("backup");
    let heads = fs::read(source.join("heads.safetensors")).unwrap();
    fs::rename(&weights, &backup).unwrap();

    assert!(Manifest::write_tuned(&source, &dest, &heads).is_err());
    assert!(!dest.exists());

    fs::rename(backup, weights).unwrap();
    Manifest::write_tuned(&source, &dest, &heads).unwrap();
    let marker = dest.join("keep");
    fs::write(&marker, b"existing").unwrap();
    assert!(Manifest::write_tuned(&source, &dest, &heads).is_err());
    assert_eq!(fs::read(marker).unwrap(), b"existing");
    Manifest::load(&dest).unwrap();
}

#[test]
fn write_error_reports_failed_cleanup() {
    let source = fixture("cleanup-error");
    let dest = source.join("export");
    let error = write_export(&dest, || {
        fs::remove_dir(&dest).unwrap();
        fs::write(&dest, b"replacement").unwrap();
        Err("injected write failure".into())
    })
    .unwrap_err();

    assert!(error.contains("injected write failure"), "{error}");
    assert!(error.contains("cleanup failed"), "{error}");
    assert!(error.contains(&dest.display().to_string()), "{error}");
}

#[cfg(target_os = "linux")]
#[test]
fn merged_export_can_retry_after_write_error() {
    const SOURCE: &str = "TURBO_TEST_GLINER_LIMITED_EXPORT_SOURCE";
    if let Some(source) = std::env::var_os(SOURCE) {
        let source = Path::new(&source);
        let heads = fs::read(source.join("heads.safetensors")).unwrap();
        let weights = fs::read(source.join("encoder/weights.safetensors")).unwrap();
        let error = Manifest::write_tuned_encoder(source, &source.join("export"), &heads, &weights).unwrap_err();
        let too_large = std::io::Error::from_raw_os_error(27); // Linux EFBIG.
        assert_eq!(error, too_large.to_string());
        return;
    }

    let source = fixture("retry-merged-export");
    let dest = source.join("export");
    let heads = fs::read(source.join("heads.safetensors")).unwrap();
    let weights = fs::read(source.join("encoder/weights.safetensors")).unwrap();
    // Cap file sizes only in the child. The tokenizer and manifest fit, but the weights do not.
    let limit = 64 * 1024;
    for small_file in ["spm.model", "encoder/deberta.json"] {
        assert!(fs::metadata(source.join(small_file)).unwrap().len() < limit);
    }
    assert!(weights.len() as u64 > limit);
    let child = std::process::Command::new("/bin/sh")
        .args(["-c", r#"trap '' XFSZ && ulimit -f 128 && exec "$@""#, "sh"])
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", "package::tests::merged_export_can_retry_after_write_error"])
        .env(SOURCE, source.path())
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "{}{}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr)
    );
    assert!(String::from_utf8_lossy(&child.stdout).contains("1 passed"));
    assert!(!dest.exists());

    Manifest::write_tuned_encoder(&source, &dest, &heads, &weights).unwrap();
    let marker = dest.join("keep");
    fs::write(&marker, b"existing").unwrap();
    assert!(Manifest::write_tuned_encoder(&source, &dest, &heads, &weights).is_err());
    assert_eq!(fs::read(marker).unwrap(), b"existing");
    Manifest::load(&dest).unwrap();
}

#[test]
fn heads_export_rejects_altered_encoder_files() {
    let source = fixture("altered-encoder");
    let weights = source.join("encoder/weights.safetensors");
    let original = fs::read(&weights).unwrap();
    let heads = fs::read(source.join("heads.safetensors")).unwrap();
    fs::write(&weights, b"altered weights").unwrap();

    let dest = source.join("bad-weights");
    let error = Manifest::write_tuned(&source, &dest, &heads).unwrap_err();
    assert!(!dest.exists());
    assert!(error.contains("weights SHA-256 mismatch"), "{error}");

    fs::remove_dir_all(source.join(CORE_BUNDLE_SUBDIR)).unwrap();
    let seal = source.join(ENCODER_SEAL_FILE);
    fs::remove_file(&seal).unwrap();
    let error = Manifest::write_tuned(&source, &source.join("bad-native"), &heads).unwrap_err();
    assert!(error.contains("weights SHA-256 mismatch"), "{error}");

    fs::write(weights, original).unwrap();
    Manifest::write_tuned(&source, &source.join("native"), &heads).unwrap();
    Manifest::load(&source.join("native")).unwrap();

    let source = fixture("altered-seal");
    fs::write(source.join(ENCODER_SEAL_FILE), b"invalid seal").unwrap();

    let error = Manifest::write_tuned(&source, &source.join("bad-seal"), &heads).unwrap_err();
    assert!(error.contains("encoder-seal.json"), "{error}");
}

#[test]
fn heads_export_rejects_corrupt_embedded_tokenizer_and_can_retry() {
    let source = fixture("corrupt-bundle-tokenizer");
    let dest = source.join("export");
    let tokenizer = source.join(CORE_BUNDLE_SUBDIR).join("spm.model");
    let original = fs::read(&tokenizer).unwrap();
    let mut corrupt = original.clone();
    corrupt[0] ^= 1;
    fs::write(&tokenizer, corrupt).unwrap();
    let heads = fs::read(source.join("heads.safetensors")).unwrap();

    let error = Manifest::write_tuned(&source, &dest, &heads).unwrap_err();
    assert!(error.contains("spm.model: SHA-256"), "{error}");
    assert!(!dest.exists());

    fs::write(tokenizer, original).unwrap();
    Manifest::write_tuned(&source, &dest, &heads).unwrap();
    turbo_bundle::gliner::verify_package(&dest).unwrap();
}

#[test]
fn heads_export_uses_checked_encoder_manifest_and_tokenizer() {
    let source = fixture("heads-export");
    let dest = source.join("export");
    let checked = Manifest::read_checked(&source).unwrap();
    let native = checked.encoder_metadata.bytes.clone();
    let tokenizer = checked.tokenizer.bytes.clone();
    let heads = checked.heads.clone();
    fs::write(source.join("encoder/deberta.json"), b"changed manifest").unwrap();
    fs::write(source.join("spm.model"), b"changed tokenizer").unwrap();

    Manifest::write_tuned_checked(&source, &dest, &heads, checked).unwrap();

    assert_eq!(fs::read(dest.join("encoder/deberta.json")).unwrap(), native);
    assert_eq!(fs::read(dest.join("spm.model")).unwrap(), tokenizer);
    Manifest::load(&dest).unwrap();
    Manifest::open_package_on(&dest, &EncoderOptions::default()).unwrap();
}

#[test]
fn merged_encoder_export_uses_checked_tokenizer() {
    let source = fixture("merged-export");
    let dest = source.join("export");
    let checked = Manifest::read_checked(&source).unwrap();
    let tokenizer = checked.tokenizer.bytes.clone();
    let heads = checked.heads.clone();
    let weights = fs::read(source.join("encoder/weights.safetensors")).unwrap();
    fs::write(source.join("spm.model"), b"changed tokenizer").unwrap();

    Manifest::write_tuned_encoder_checked(&dest, &heads, &weights, checked).unwrap();

    assert_eq!(fs::read(dest.join("spm.model")).unwrap(), tokenizer);
    Manifest::load(&dest).unwrap();
}

#[cfg(unix)]
#[test]
fn owner_read_rule_matches_the_owner_bits() {
    use super::source_file::owner_can_read;
    for mode in [0o400, 0o440, 0o600, 0o644, 0o777] {
        assert!(owner_can_read(mode), "{mode:o}");
    }
    for mode in [0o000, 0o040, 0o004, 0o044, 0o200, 0o377] {
        assert!(!owner_can_read(mode), "{mode:o}");
    }
}

#[cfg(unix)]
#[test]
fn tuned_exports_refuse_sources_without_owner_read() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let source = fixture("export-owner-read");
    let dest = source.join("export");
    let heads = fs::read(source.join("heads.safetensors")).unwrap();
    let weights = fs::read(source.join("encoder/weights.safetensors")).unwrap();
    // A superuser can still read the file, so the export reaches the mode
    // rule; anyone else is stopped by the read itself. Neither creates `dest`.
    let superuser = fs::metadata(source.join("spm.model")).unwrap().uid() == 0;
    let refuse = |file: &str, export: &dyn Fn() -> Result<(), String>| {
        let path = source.join(file);
        let mode = fs::metadata(&path).unwrap().permissions().mode();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o040)).unwrap();
        let error = export().unwrap_err();
        fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
        assert!(!dest.exists(), "{file}: {error}");
        if superuser {
            assert!(error.contains(file), "{error}");
        }
    };
    refuse("spm.model", &|| Manifest::write_tuned(&source, &dest, &heads));
    refuse("spm.model", &|| Manifest::write_tuned_encoder(&source, &dest, &heads, &weights));
    refuse("encoder/deberta.json", &|| Manifest::write_tuned(&source, &dest, &heads));
    Manifest::write_tuned(&source, &dest, &heads).unwrap();
}

#[cfg(unix)]
#[test]
fn tuned_exports_preserve_source_access_modes_and_bytes() {
    use std::os::unix::fs::PermissionsExt;

    let source = fixture("export-modes");
    let spm = "spm.model";
    let enc = "encoder/deberta.json";
    fs::set_permissions(source.join(spm), fs::Permissions::from_mode(0o400)).unwrap();
    fs::set_permissions(source.join(enc), fs::Permissions::from_mode(0o440)).unwrap();
    let heads = fs::read(source.join("heads.safetensors")).unwrap();
    let weights = fs::read(source.join("encoder/weights.safetensors")).unwrap();
    let tuned = source.join("heads-only");
    let merged = source.join("merged");
    Manifest::write_tuned(&source, &tuned, &heads).unwrap();
    Manifest::write_tuned_encoder(&source, &merged, &heads, &weights).unwrap();

    for (dest, file) in [(&tuned, enc), (&tuned, spm), (&merged, spm)] {
        let original = source.join(file);
        let exported = dest.join(file);
        assert_eq!(fs::read(&exported).unwrap(), fs::read(&original).unwrap());
        let mode = |p| fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(exported), mode(original), "{file} in {}", dest.display());
    }
    let cpu = EncoderOptions { device: turbo_analysis_embed::Device::Cpu, ..Default::default() };
    let sealed = Manifest::open_package_on(&tuned, &cpu).unwrap();
    let external = Manifest::open_on(&merged, &source.join(CORE_BUNDLE_SUBDIR), &cpu).unwrap();
    assert_eq!(sealed.execution().unwrap().backend, "cpu");
    assert_eq!(external.execution().unwrap().backend, "cpu");
}

#[test]
fn checked_package_keeps_manifest_for_identity_and_model() {
    let pkg = fixture("snapshot");
    let options = EncoderOptions { device: turbo_analysis_embed::Device::Cpu, ..Default::default() };
    let reference = Manifest::open_package_on(&pkg, &options).unwrap();
    let native_reference = Manifest::load(&pkg).unwrap();
    let native_checked = Manifest::read_checked(&pkg).unwrap();
    let sealed_checked = Manifest::read_checked(&pkg).unwrap();
    let external_checked = Manifest::read_checked(&pkg).unwrap();
    let native_path = pkg.join(ENCODER_SUBDIR).join("deberta.json");
    let native_bytes = fs::read(&native_path).unwrap();
    let mut native: PackageManifest = serde_json::from_slice(&native_bytes).unwrap();
    native.source_revision = "2".repeat(40);
    fs::write(&native_path, serde_json::to_vec(&native).unwrap()).unwrap();

    let native = Manifest::load_checked(&pkg, native_checked).unwrap();
    assert_eq!(native.identity(), native_reference.identity());
    let core = pkg.join(CORE_BUNDLE_SUBDIR);
    let seal = pkg.join(ENCODER_SEAL_FILE);
    let sealed = Manifest::prepare_checked(&pkg, &core, Some(&seal), sealed_checked)
        .and_then(|package| package.open(&options))
        .unwrap();
    let external = Manifest::prepare_checked(&pkg, &core, None, external_checked)
        .and_then(|package| package.open(&options))
        .unwrap();
    assert_eq!(sealed.identity(), reference.identity());
    assert_eq!(external.identity(), reference.identity());
    assert!(Manifest::load(&pkg).is_err());
    assert!(Manifest::open_package_on(&pkg, &options).is_err());
    fs::write(&native_path, native_bytes).unwrap();
    let core = pkg.join(CORE_BUNDLE_SUBDIR);
    let prepared = Manifest::prepare(&pkg, &core, Some(&pkg.join(ENCODER_SEAL_FILE))).unwrap();
    let path = core.join("manifest.json");
    let mut replacement: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    replacement["artifacts"][0]["backends"] = serde_json::json!(["cuda"]);
    fs::write(path, serde_json::to_vec(&replacement).unwrap()).unwrap();
    let loaded = prepared.open(&options).unwrap();
    assert_eq!(loaded.identity(), reference.identity());

    let schema = ExtractionSchema::new(vec!["person".into(), "location".into()], 0.0, Decode::Flat).unwrap();
    let packed = reference.pack(&["Alice", "visited", "Paris"], &schema).unwrap();
    let expected = reference.states(&packed, &schema).unwrap();
    assert!(!expected.is_empty());
    assert_eq!(loaded.states(&packed, &schema).unwrap(), expected);
    assert_eq!(sealed.states(&packed, &schema).unwrap(), expected);
    assert_eq!(external.states(&packed, &schema).unwrap(), expected);
    assert_eq!(native.states(&packed, &schema).unwrap(), native_reference.states(&packed, &schema).unwrap());
}

/// Whether `dir` can hold hard links. A filesystem that refuses them says so
/// with `Unsupported` or `PermissionDenied`; any other error fails the test.
fn hard_links_in(dir: &Path) -> bool {
    let (a, b) = (dir.join("link-probe-a"), dir.join("link-probe-b"));
    fs::write(&a, b"probe").unwrap();
    let made = fs::hard_link(&a, &b);
    let _ = fs::remove_file(&b);
    fs::remove_file(&a).unwrap();
    match made {
        Ok(()) => true,
        Err(e) if matches!(e.kind(), std::io::ErrorKind::Unsupported | std::io::ErrorKind::PermissionDenied) => false,
        Err(e) => panic!("hard link probe in {}: {e}", dir.display()),
    }
}

/// Where the filesystem has hard links, the export keeps the source's one
/// weights file; where it has none, both are separate copies that still load.
#[test]
fn heads_export_keeps_one_weights_file_for_the_encoder_and_its_bundle() {
    let source = fixture("shared-weights");
    let links = hard_links_in(&source);
    let pair = |dir: &Path| {
        let native = dir.join(ENCODER_SUBDIR).join("weights.safetensors");
        let bundled = dir.join(CORE_BUNDLE_SUBDIR).join("weights/model.safetensors");
        assert_eq!(fs::read(&native).unwrap(), fs::read(&bundled).unwrap());
        turbo::deberta::package::same_file(&native, &bundled).unwrap()
    };
    let shared = cfg!(unix) && links;
    assert_eq!(pair(&source), shared);
    let dest = source.join("export");
    Manifest::write_tuned(&source, &dest, &fs::read(source.join("heads.safetensors")).unwrap()).unwrap();
    assert_eq!(pair(&dest), shared);
    Manifest::open_package_on(
        &dest,
        &EncoderOptions { device: turbo_analysis_embed::Device::Cpu, ..Default::default() },
    )
    .unwrap();
}

#[test]
fn hailo_projection_requires_both_digests_and_verified_contents() {
    let pkg = fixture("hailo-projection");
    let dir = pkg.join(CORE_BUNDLE_SUBDIR);
    let heads = b"source heads";
    let hef = digest(b"compiled encoder");
    let path = format!("hailo/gliner-projections/{hef}/{}.safetensors", digest(heads));
    let data = b"projection bytes";
    fs::create_dir_all(dir.join(&path).parent().unwrap()).unwrap();
    fs::write(dir.join(&path), data).unwrap();
    let mp = dir.join("manifest.json");
    let mut manifest: serde_json::Value = serde_json::from_slice(&fs::read(&mp).unwrap()).unwrap();
    manifest["files"].as_array_mut().unwrap().push(serde_json::json!({
        "path": path, "sha256": digest(data), "size": data.len()
    }));
    fs::write(&mp, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let b = turbo::bundle::Bundle::open(&dir).unwrap();
    let load = |backend: &str, encoder: &str, base: &[u8]| crate::hailo_projection::read(&b, backend, encoder, base);
    assert_eq!(
        load("hailo", &hef, heads).unwrap().unwrap(),
        (data.to_vec(), crate::hailo_projection::WindowPolicy::Direct)
    );
    assert!(load("cpu", &hef, heads).unwrap().is_none());
    // The bundle carries projections, so a mismatch refuses rather than
    // silently running with the uncalibrated projection.
    assert!(load("hailo", &digest(b"other encoder"), heads).is_err());
    assert!(load("hailo", &hef, b"other heads").is_err());
    let centered = path.replace(".safetensors", ".centered-v1.safetensors");
    fs::write(dir.join(&centered), data).unwrap();
    manifest["files"].as_array_mut().unwrap().push(serde_json::json!({
        "path": centered, "sha256": digest(data), "size": data.len()
    }));
    fs::write(&mp, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let reopened = || turbo::bundle::Bundle::open(&dir).unwrap();
    assert!(crate::hailo_projection::read(&reopened(), "hailo", &hef, heads).is_err());
    manifest["files"].as_array_mut().unwrap().retain(|f| f["path"] != path);
    fs::write(&mp, serde_json::to_vec(&manifest).unwrap()).unwrap();
    assert_eq!(
        crate::hailo_projection::read(&reopened(), "hailo", &hef, heads).unwrap().unwrap(),
        (data.to_vec(), crate::hailo_projection::WindowPolicy::Centered)
    );
    let confirmed = path.replace(".safetensors", ".centered-confirm-v2.safetensors");
    fs::write(dir.join(&confirmed), data).unwrap();
    manifest["files"].as_array_mut().unwrap().push(serde_json::json!({
        "path": confirmed, "sha256": digest(data), "size": data.len()
    }));
    fs::write(&mp, serde_json::to_vec(&manifest).unwrap()).unwrap();
    assert!(crate::hailo_projection::read(&reopened(), "hailo", &hef, heads).is_err());
    manifest["files"].as_array_mut().unwrap().retain(|f| f["path"] != centered);
    fs::write(&mp, serde_json::to_vec(&manifest).unwrap()).unwrap();
    assert_eq!(
        crate::hailo_projection::read(&reopened(), "hailo", &hef, heads).unwrap().unwrap(),
        (data.to_vec(), crate::hailo_projection::WindowPolicy::ConfirmTies)
    );
    fs::write(dir.join(&confirmed), b"wrong blob bytes").unwrap();
    assert!(crate::hailo_projection::read(&reopened(), "hailo", &hef, heads).is_err());
    fs::write(dir.join(path), b"wrong blob bytes").unwrap();
    assert!(load("hailo", &hef, heads).is_err());
}
