//! GLiNER2 relations and GLiREL with the encoder through the backend table
//! against the CPU encoder (#920): the reduced heads fixtures (width 32)
//! over the tiny DeBERTa-v2 bundle, every count equal and every logit
//! within BOUND, on the device the environment names (device_support).

mod device_support;

use device_support::*;
use turbo::safetensors::File;
use turbo_analysis::ModelRef;
use turbo_relation::encoder::{DebertaEncoder, EncoderStates};
use turbo_relation::gliner2::heads::sigmoid;
use turbo_relation::{gliner2, glirel};
use turbo_scratch::Scratch;

fn model() -> ModelRef {
    ModelRef { id: "turboembed/tiny-deberta".into(), revision: "1".into(), sha256: String::new() }
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/fixtures/{name}/reduced.safetensors", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn gliner2_on(encoder: DebertaEncoder) -> gliner2::Gliner2Relations {
    let heads = gliner2::heads::Heads::load(&File::parse("reduced", &fixture("gliner2")).unwrap(), 32, 8).unwrap();
    let tokenizer = turbo::sentencepiece::SentencePiece::parse(&spm()).unwrap();
    let specials = gliner2::prompt::Specials { sep_struct: 30000, sep_text: 30001, p: 30002, r: 30003 };
    gliner2::Gliner2Relations::new(encoder, heads, tokenizer, specials, model()).unwrap()
}

fn glirel_on(encoder: DebertaEncoder) -> glirel::GlirelRelations {
    let heads = glirel::heads::Heads::load(&File::parse("reduced", &fixture("glirel")).unwrap(), 32).unwrap();
    let tokenizer = turbo::sentencepiece::SentencePiece::parse(&spm()).unwrap();
    let specials = glirel::prompt::Specials { cls: 101, sep: 102, rel: 30000 };
    glirel::GlirelRelations::new(encoder, heads, tokenizer, specials, model(), 512).unwrap()
}

/// Times each tiny-bundle test runs its passes, so a receipt counts runs:
/// DEVICE_REPS, default 20.
fn reps() -> usize {
    std::env::var("DEVICE_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(20)
}

#[test]
fn gliner2_relations_score_as_on_the_cpu_encoder() {
    let bnd = logit_bound();
    let (cpu, on) = (gliner2_on(cpu()), gliner2_on(device()));
    let labels = ["founded", "located in", "works for"];
    let (mut largest, mut held, mut found) = (0f32, Vec::new(), 0);
    for _ in 0..reps() {
        for text in TEXTS {
            let (want, got) = (cpu.pass(text, &labels).unwrap(), on.pass(text, &labels).unwrap());
            assert_eq!(want.prompt.ids, got.prompt.ids, "{text}: ids");
            let size = want.prompt.words.len() * want.width;
            for (l, (a, b)) in want.labels.iter().zip(&got.labels).enumerate() {
                assert_eq!(a.count, b.count, "{text}: label {l}: instance count");
                let d = worst(&a.logits, &b.logits, text);
                assert!(d <= bnd, "{text}: label {l}: span logits {d}");
                largest = largest.max(d);
            }
            // Each query's best span: the decisions the heads make.
            let rows = |p: &gliner2::Pass| -> Vec<Vec<f32>> {
                p.labels.iter().flat_map(|l| l.logits.chunks(size).map(<[f32]>::to_vec)).collect()
            };
            let (a, b) = (rows(&want), rows(&got));
            let (a, b): (Vec<&[f32]>, Vec<&[f32]>) =
                (a.iter().map(Vec::as_slice).collect(), b.iter().map(Vec::as_slice).collect());
            if a.len() > 1 {
                held.extend(same_decisions(&a, &b, bnd, text));
            }
            // Extraction at a threshold half of the spans pass.
            let t = midpoint(a.iter().flat_map(|r| r.iter().map(|&x| sigmoid(x))).collect());
            let (x, y) = (cpu.extract(text, &labels, t).unwrap(), on.extract(text, &labels, t).unwrap());
            let counts: Vec<usize> = want.labels.iter().map(|l| l.count).collect();
            found += same_extractions(&counts, &a, &b, t, (&x, &y), text);
        }
    }
    assert!(found > 0, "no relation extracted on either side");
    varied(&held, "gliner2 best spans");
    let held = held.len();
    let x = on.execution().unwrap();
    println!(
        "gliner2 relations on {} {} ({}): {} runs, largest logit difference from the cpu encoder {largest:e}, {held} \
         best spans held, {found} relations extracted alike",
        x.backend,
        x.device,
        x.precision,
        reps()
    );
}

/// The relations `extract` gave at `t` on the CPU (`x.0`) and the device
/// (`x.1`), instance by instance in the order it gives them, from the head
/// and tail rows `a` and `b` of each label's `counts` instances. They are
/// compared where the CPU's choice is clear: the best span of the head row
/// and of the tail row each holds its margin ([`decisions`]), and each
/// row's best logit is more than twice the bound from `t`'s. A device
/// within the bound may take either side of a closer call, as
/// [`same_decisions`] allows. Returns the relations compared.
fn same_extractions(
    counts: &[usize],
    a: &[&[f32]],
    b: &[&[f32]],
    t: f32,
    x: (&[gliner2::Extracted], &[gliner2::Extracted]),
    text: &str,
) -> usize {
    let bnd = logit_bound();
    let held = decisions(a, bnd);
    let at_t = (t / (1.0 - t)).ln();
    let top = |r: &[f32]| r.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    // Whether `decode` extracts from the row: a span at or over `t`.
    let over = |r: &[f32]| r.iter().any(|&v| v.is_finite() && sigmoid(v) >= t);
    let clear = |r: &[f32]| (top(r) - at_t).abs() > 2.0 * bnd * top(r).abs().max(1.0);
    let ends = |e: &gliner2::Extracted| (e.label, e.head.start, e.head.end, e.tail.start, e.tail.end);
    let (mut xs, mut ys) = (x.0.iter(), x.1.iter());
    let (mut row, mut compared) = (0, 0);
    for (label, &count) in counts.iter().enumerate() {
        for inst in 0..count {
            let (h, tl) = (row, row + 1);
            let want = (over(a[h]) && over(a[tl])).then(|| xs.next().expect("a cpu relation per instance"));
            let got = (over(b[h]) && over(b[tl])).then(|| ys.next().expect("a device relation per instance"));
            if held[h].is_some() && held[tl].is_some() && clear(a[h]) && clear(a[tl]) {
                assert_eq!(want.map(ends), got.map(ends), "{text}: label {label} instance {inst}: relation at {t}");
                compared += usize::from(want.is_some());
            }
            row += 2;
        }
    }
    assert!(xs.next().is_none() && ys.next().is_none(), "{text}: relations past the instances");
    compared
}

#[test]
fn glirel_scores_as_on_the_cpu_encoder() {
    let bnd = logit_bound();
    let (cpu, on) = (glirel_on(cpu()), glirel_on(device()));
    let labels = ["founded", "located in", "works for", "born in", "married to"];
    let (mut largest, mut held, mut decisive) = (0f32, Vec::new(), Vec::new());
    for _ in 0..reps() {
        for text in TEXTS {
            let (want, got) = (cpu.pass(text, &labels).unwrap(), on.pass(text, &labels).unwrap());
            let n = want.prompt().words.len();
            if n < 2 {
                continue;
            }
            // Every single word an entity, every ordered pair of distinct ones.
            let entities: Vec<(usize, usize)> = (0..n).map(|i| (i, i)).collect();
            let pairs: Vec<(usize, usize)> =
                (0..n).flat_map(|a| (0..n).filter(move |&b| b != a).map(move |b| (a, b))).collect();
            let (a, b) = (cpu.logits(&want, &entities, &pairs).unwrap(), on.logits(&got, &entities, &pairs).unwrap());
            let d = worst(&a, &b, text);
            assert!(d <= bnd, "{text}: relation logits {d}");
            largest = largest.max(d);
            // Each label's best pair: which relation the scorer ranks first
            // for it. (Each pair's best label is the same label everywhere
            // over the tiny fixture, so that decision would vary nothing.)
            let m = labels.len();
            let column = |v: &[f32], l: usize| -> Vec<f32> { v.chunks(m).map(|r| r[l]).collect() };
            let (x, y): (Vec<Vec<f32>>, Vec<Vec<f32>>) =
                ((0..m).map(|l| column(&a, l)).collect(), (0..m).map(|l| column(&b, l)).collect());
            let (x, y): (Vec<&[f32]>, Vec<&[f32]>) =
                (x.iter().map(Vec::as_slice).collect(), y.iter().map(Vec::as_slice).collect());
            // The decisions the fixture itself carries, at the F32 bound: its
            // margins are a property of its weights, not of the precision a
            // run asks for, so they prove the test is not vacuous even where
            // F16 noise legitimately ties every ranking at the run's bound.
            decisive.extend(decisions(&x, BOUND).into_iter().flatten());
            held.extend(same_decisions(&x, &y, bnd, text));
        }
    }
    varied(&decisive, "glirel best pairs");
    let held = held.len();
    let x = on.execution().unwrap();
    println!(
        "glirel on {} {} ({}): {} runs, largest logit difference from the cpu encoder {largest:e}, {held} best pairs \
         held",
        x.backend,
        x.device,
        x.precision,
        reps()
    );
}

/// A bundle of another family is refused by name.
#[test]
fn a_bert_bundle_is_not_a_deberta_encoder() {
    let o = turbo_relation::encoder::EncoderOptions::default();
    let e = DebertaEncoder::open(&root().join("testdata/tiny-bert-bundle"), &o).err().unwrap();
    assert!(e.contains("not FAMILY_DEBERTA_V2"), "{e}");
}

/// A package written from the bundle's own weights binds; one of other
/// weights is refused before any session is opened.
#[test]
fn a_bundle_is_bound_to_the_package_its_heads_were_converted_with() {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-relation-bound-{}", std::process::id())));
    let (same, other) = (dir.join("same"), dir.join("other"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let weights = std::fs::read(bundle().join("weights/model.safetensors")).unwrap();
    let source = ("turboembed/tiny-deberta", "f040d8d433e742f26023553192e8a29aa066358a", "Apache-2.0");
    turbo_bundle::deberta::write_package(cpu().config().clone(), &weights, "", source, &same).unwrap();
    let o = turbo_relation::encoder::EncoderOptions::default();
    let bound = DebertaEncoder::open_bound(&same, &bundle(), &o);
    assert!(bound.is_ok_and(|e| e.execution().is_some()), "the package of the bundle's own weights binds");
    let reduced = fixture("gliner2");
    let shape = turbo::deberta::Config {
        vocabulary: 16,
        intermediate: 48,
        heads: 2,
        max_sequence: 32,
        ..cpu().config().clone()
    };
    let shape = turbo::deberta::Config { max_relative_positions: 32, ..shape };
    turbo_bundle::deberta::write_package(shape, &reduced, "encoder.", source, &other).unwrap();
    let e = DebertaEncoder::open_bound(&other, &bundle(), &o).err().expect("a package of other weights");
    assert!(e.contains("encoder bundle") || e.contains("shape"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn open_bound_refuses_repacked_native_weights_with_mismatched_sha256() {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-relation-repacked-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let pkg = dir.join("pkg");
    let orig = std::fs::read(bundle().join("weights/model.safetensors")).unwrap();
    let header_len = u64::from_le_bytes(orig[..8].try_into().unwrap()) as usize;
    let mut repacked = Vec::with_capacity(orig.len() + 8);
    repacked.extend_from_slice(&((header_len + 8) as u64).to_le_bytes());
    repacked.extend_from_slice(&orig[8..8 + header_len]);
    repacked.extend_from_slice(b"        ");
    repacked.extend_from_slice(&orig[8 + header_len..]);
    let source = ("turboembed/tiny-deberta", "f040d8d433e742f26023553192e8a29aa066358a", "Apache-2.0");
    turbo_bundle::deberta::write_package(cpu().config().clone(), &repacked, "", source, &pkg).unwrap();

    let o = turbo_relation::encoder::EncoderOptions::default();
    assert!(DebertaEncoder::open_bound(&pkg, &bundle(), &o).is_ok());

    let meta_path = pkg.join("deberta.json");
    let mut meta: serde_json::Value = serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
    let cur = meta["weights_sha256"].as_str().unwrap().to_owned();
    let bad = format!("{}{}", if cur.starts_with('0') { '1' } else { '0' }, &cur[1..]);
    meta["weights_sha256"] = serde_json::Value::String(bad);
    std::fs::write(&meta_path, serde_json::to_vec_pretty(&meta).unwrap()).unwrap();

    let err = DebertaEncoder::open_bound(&pkg, &bundle(), &o).err().expect("mismatched weights_sha256");
    assert!(err.contains("deberta weights SHA-256 mismatch"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A GLiREL package laid out as `turbo-bundle glirel-convert` writes one,
/// from the tiny fixtures: glirel.json, the reduced heads, and encoder/ the
/// DeBERTa package of the tiny bundle's own weights. The real device test's
/// paths (glirel_pair) open it on the CPU and the device, so a path the
/// licensed checkpoint alone would reach is traced here.
#[test]
fn a_glirel_package_opens_by_the_real_tests_paths() {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-relation-glirel-{}", std::process::id())));
    std::fs::create_dir_all(&dir).unwrap();
    let (package, spm_path) = (dir.join("package"), dir.join("spm.model"));
    std::fs::create_dir_all(&package).unwrap();
    let weights = std::fs::read(bundle().join("weights/model.safetensors")).unwrap();
    let source = ("turboembed/tiny-deberta", "f040d8d433e742f26023553192e8a29aa066358a", "Apache-2.0");
    turbo_bundle::deberta::write_package(cpu().config().clone(), &weights, "", source, &package.join("encoder"))
        .unwrap();
    let heads = fixture("glirel");
    std::fs::write(package.join("heads.safetensors"), &heads).unwrap();
    std::fs::write(&spm_path, spm()).unwrap();
    let digest = turbo::deberta::package::digest;
    // The converter and the external bundle serialize the same tensors differently.
    let native: turbo::deberta::package::PackageManifest =
        serde_json::from_slice(&std::fs::read(package.join("encoder/deberta.json")).unwrap()).unwrap();
    assert_ne!(native.weights_sha256, digest(&weights));
    let meta = serde_json::json!({
        "version": 1, "cls": 101, "sep": 102, "rel": 30000, "max_words": 512,
        "repository": "turboembed/tiny-glirel", "revision": "1", "sha256": digest(&heads), "license": "Apache-2.0",
        "heads_sha256": digest(&heads), "spm_sha256": digest(&spm()),
    });
    std::fs::write(package.join("glirel.json"), serde_json::to_vec(&meta).unwrap()).unwrap();
    let [cpu, on] = glirel_pair(&package, &bundle(), &spm_path);
    assert!(cpu.execution().is_none() && on.execution().is_some(), "the CPU encoder and the backend table");
    let labels = ["founded", "works for"];
    let text = TEXTS[0];
    let (a, b) = (cpu.pass(text, &labels).unwrap(), on.pass(text, &labels).unwrap());
    let n = a.prompt().words.len();
    let pairs: Vec<(usize, usize)> = (1..n).map(|i| (0, i)).collect();
    let entities: Vec<(usize, usize)> = (0..n).map(|i| (i, i)).collect();
    let (x, y) = (cpu.logits(&a, &entities, &pairs).unwrap(), on.logits(&b, &entities, &pairs).unwrap());
    assert!(worst(&x, &y, text) <= logit_bound());
    let _ = std::fs::remove_dir_all(&dir);
}

fn flip_one_tensor_and_reseal(core_bundle: &std::path::Path, tensor_name: &str) {
    let weights_path = core_bundle.join("weights/model.safetensors");
    let raw = std::fs::read(&weights_path).unwrap();
    let n = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let hdr: serde_json::Value = serde_json::from_slice(&raw[8..8 + n]).unwrap();
    let off = hdr[tensor_name]["data_offsets"][0].as_u64().unwrap() as usize + 8 + n;
    let mut tampered = raw;
    tampered[off + 3] ^= 0x01;
    // A new file: the native weights the bundle may share stay as they were.
    std::fs::remove_file(&weights_path).unwrap();
    std::fs::write(&weights_path, tampered).unwrap();
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(core_bundle.join("manifest.json")).unwrap()).unwrap();
    manifest.as_object_mut().unwrap().remove("files");
    turbo_bundle::seal::seal_manifest(manifest, core_bundle).unwrap();
}

#[test]
fn gliner2_and_glirel_packages_open_from_single_path_and_refuse_tamper_or_missing_backend() {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-relation-core-pkg-{}", std::process::id())));
    let weights = std::fs::read(bundle().join("weights/model.safetensors")).unwrap();
    let spm_bytes = spm();
    let cfg = cpu().config().clone();
    let source = ("turboembed/tiny-deberta", "f040d8d433e742f26023553192e8a29aa066358a", "Apache-2.0");

    // 1. Self-contained GLiREL package.
    let glirel_pkg = dir.join("glirel");
    std::fs::create_dir_all(&glirel_pkg).unwrap();
    turbo_bundle::deberta::write_package(cfg.clone(), &weights, "", source, &glirel_pkg.join("encoder")).unwrap();
    turbo_bundle::deberta::write_core_bundle(&cfg, &weights, &spm_bytes, source, &glirel_pkg).unwrap();
    let rel_heads = fixture("glirel");
    std::fs::write(glirel_pkg.join("heads.safetensors"), &rel_heads).unwrap();
    let digest = turbo::deberta::package::digest;
    let rel_meta = serde_json::json!({
        "version": 1, "cls": 101, "sep": 102, "rel": 30000, "max_words": 512,
        "repository": "turboembed/tiny-glirel", "revision": "1", "sha256": digest(&rel_heads), "license": "Apache-2.0",
        "heads_sha256": digest(&rel_heads), "spm_sha256": digest(&spm_bytes),
    });
    std::fs::write(glirel_pkg.join("glirel.json"), serde_json::to_vec(&rel_meta).unwrap()).unwrap();

    turbo_bundle::glirel::verify_package(&glirel_pkg).unwrap();
    let heads_path = glirel_pkg.join("heads.safetensors");
    let meta_path = glirel_pkg.join("glirel.json");
    std::fs::write(&heads_path, &weights).unwrap();
    let mut encoder_only = rel_meta.clone();
    encoder_only["heads_sha256"] = serde_json::json!(digest(&weights));
    std::fs::write(&meta_path, serde_json::to_vec(&encoder_only).unwrap()).unwrap();
    let verification = turbo_bundle::glirel::verify_package(&glirel_pkg);
    std::fs::write(&heads_path, &rel_heads).unwrap();
    std::fs::write(&meta_path, serde_json::to_vec(&rel_meta).unwrap()).unwrap();
    assert!(verification.is_err(), "a matching digest cannot replace the required heads");

    let rel_cpu = glirel::GlirelRelations::load(&glirel_pkg, &glirel_pkg.join("encoder-bundle/spm.model")).unwrap();
    let rel_pkg_cpu = glirel::GlirelRelations::open_package(&glirel_pkg).unwrap();
    let rel_pkg_dev = glirel::GlirelRelations::open_package_on(&glirel_pkg, &test_options()).unwrap();
    assert!(rel_pkg_dev.execution().is_some());
    let labels = ["founded", "works for"];
    let text = TEXTS[0];
    let (a, b, c) = (
        rel_cpu.pass(text, &labels).unwrap(),
        rel_pkg_cpu.pass(text, &labels).unwrap(),
        rel_pkg_dev.pass(text, &labels).unwrap(),
    );
    assert_eq!(a.lstm(), b.lstm());
    assert!(worst(a.lstm(), c.lstm(), text) <= BOUND);

    // 2. Self-contained GLiNER2 package.
    let gliner2_pkg = dir.join("gliner2");
    std::fs::create_dir_all(&gliner2_pkg).unwrap();
    turbo_bundle::deberta::write_package(cfg.clone(), &weights, "", source, &gliner2_pkg.join("encoder")).unwrap();
    turbo_bundle::deberta::write_core_bundle(&cfg, &weights, &spm_bytes, source, &gliner2_pkg).unwrap();
    std::fs::write(gliner2_pkg.join("model.safetensors"), fixture("gliner2")).unwrap();
    std::fs::write(gliner2_pkg.join("spm.model"), &spm_bytes).unwrap();
    std::fs::write(
        gliner2_pkg.join("config.json"),
        serde_json::to_vec(&serde_json::json!({
            "counting_layer": "count_lstm_v2",
            "token_pooling": "first",
            "max_width": 8,
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        gliner2_pkg.join("added_tokens.json"),
        serde_json::to_vec(&serde_json::json!({
            "[SEP_STRUCT]": 30000,
            "[SEP_TEXT]": 30001,
            "[P]": 30002,
            "[R]": 30003,
        }))
        .unwrap(),
    )
    .unwrap();
    for pkg in [&glirel_pkg, &gliner2_pkg] {
        let seal = pkg.join(turbo::deberta::package::ENCODER_SEAL_FILE);
        let bytes = std::fs::read(&seal).unwrap();
        std::fs::remove_file(&seal).unwrap();
        let result = DebertaEncoder::open_package_on(pkg, &turbo_relation::encoder::EncoderOptions::default());
        std::fs::write(&seal, bytes).unwrap();
        assert_eq!(result.err().expect("missing seal must fail").code, turbo::status::BUNDLE_NOT_FOUND);
    }

    let g2_cpu =
        gliner2::Gliner2Relations::load(&gliner2_pkg.join("encoder"), &gliner2_pkg, source.0, source.1).unwrap();
    let g2_pkg_cpu = gliner2::Gliner2Relations::open_package(&gliner2_pkg).unwrap();
    let g2_pkg_dev = gliner2::Gliner2Relations::open_package_on(&gliner2_pkg, &test_options()).unwrap();
    assert!(g2_pkg_dev.execution().is_some());
    assert_eq!(
        g2_cpu.pass(text, &labels).unwrap().labels[0].logits,
        g2_pkg_cpu.pass(text, &labels).unwrap().labels[0].logits
    );
    assert!(
        worst(
            &g2_cpu.pass(text, &labels).unwrap().labels[0].logits,
            &g2_pkg_dev.pass(text, &labels).unwrap().labels[0].logits,
            text
        ) <= BOUND
    );

    // 3. Missing backend artifact returns TURBO_E_UNSUPPORTED_OPTION naming the backend.
    for pkg in [&glirel_pkg, &gliner2_pkg] {
        let core_dir = pkg.join(turbo::deberta::package::CORE_BUNDLE_SUBDIR);
        let mut core_m: serde_json::Value =
            serde_json::from_slice(&std::fs::read(core_dir.join("manifest.json")).unwrap()).unwrap();
        core_m["artifacts"][0]["backends"] = serde_json::json!(["cuda"]);
        core_m.as_object_mut().unwrap().remove("files");
        turbo_bundle::seal::seal_manifest(core_m, &core_dir).unwrap();
        turbo::deberta::package::write_package_seal(pkg).unwrap();
    }
    let e1 = glirel::GlirelRelations::open_package_on(&glirel_pkg, &turbo_relation::encoder::EncoderOptions::default())
        .err()
        .unwrap();
    assert_eq!(e1.code, turbo::status::UNSUPPORTED_OPTION, "{e1:?}");
    assert!(e1.message.contains("cpu"), "{e1:?}");
    let e2 =
        gliner2::Gliner2Relations::open_package_on(&gliner2_pkg, &turbo_relation::encoder::EncoderOptions::default())
            .err()
            .unwrap();
    assert_eq!(e2.code, turbo::status::UNSUPPORTED_OPTION, "{e2:?}");
    assert!(e2.message.contains("cpu"), "{e2:?}");

    // 4. 1-tensor weight tamper in core bundle is refused even after re-sealing.
    for pkg in [&glirel_pkg, &gliner2_pkg] {
        let core_dir = pkg.join(turbo::deberta::package::CORE_BUNDLE_SUBDIR);
        flip_one_tensor_and_reseal(&core_dir, "encoder.layer.0.output.dense.bias");
        turbo::deberta::package::write_package_seal(pkg).unwrap();
    }
    let t1 = glirel::GlirelRelations::open_package_on(&glirel_pkg, &test_options()).err().unwrap();
    assert_eq!(t1.code, turbo::status::BUNDLE_INVALID, "{t1:?}");
    assert!(t1.message.contains("encoder.layer.0.output.dense.bias"), "{t1:?}");
    let t2 = gliner2::Gliner2Relations::open_package_on(&gliner2_pkg, &test_options()).err().unwrap();
    assert_eq!(t2.code, turbo::status::BUNDLE_INVALID, "{t2:?}");
    assert!(t2.message.contains("encoder.layer.0.output.dense.bias"), "{t2:?}");
}

fn test_options() -> turbo_relation::encoder::EncoderOptions {
    let device = match std::env::var("TURBO_TEST_DEVICE").as_deref() {
        Err(_) | Ok("cpu") => turbo_relation::encoder::Device::Cpu,
        Ok(d) => turbo_relation::encoder::Device::Backend(d.to_owned()),
    };
    turbo_relation::encoder::EncoderOptions { device, ..Default::default() }
}
