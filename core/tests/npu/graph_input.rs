//! A load's graph_input on the NPU: each cut the bundle holds runs when it
//! is named, and one it does not hold is refused.

use turbo::manifest::GraphInput;

use super::*;

/// The bundle's npu artifact whose graph starts at `input`, by its hash.
fn npu_artifact(input: GraphInput) -> Option<String> {
    let opened = turbo::bundle::Bundle::open(&required_bundle()).unwrap_or_else(|e| panic!("{e}"));
    let m = &opened.manifest;
    let named = m.artifacts.iter().find(|a| a.graph_input == input && a.backends.iter().any(|b| b == "npu"));
    named.map(|a| turbo::model::artifact_sha256(m, a))
}

/// The hash the load reports is the artifact asked for, LOOKUP runs where
/// that cut looks tokens up, and the two cuts of one model agree on the
/// same texts within the F16 floor.
#[test]
#[ignore = "needs an Intel NPU and TURBO_TEST_BUNDLE with an OpenVINO IR for it"]
fn each_cut_runs_when_it_is_named_and_an_absent_one_is_refused() {
    let _turn = device_turn();
    let texts = ["The quick brown fox jumps over the lazy dog.", "how do I reset a password"];
    let mut runs: Vec<Vec<Vec<f32>>> = Vec::new();
    for (input, lookup) in [(GraphInput::TokenIds, TURBO_STAGE_DEVICE), (GraphInput::Embeddings, TURBO_STAGE_HOST)] {
        let name = input.name();
        let pick = |rt| first_of(rt, "npu").expect("an npu device");
        let loaded = Loaded::load_input(&required_bundle(), pick, input.value());
        let Some(sha) = npu_artifact(input) else {
            let f = loaded.err().unwrap_or_else(|| panic!("{name} loaded from a bundle without it"));
            assert!(f.is(BUNDLE_NO_ARTIFACT, &format!("is not the {name} asked for")), "{f:?}");
            println!("{name}: the bundle has no such npu artifact, refused");
            continue;
        };
        let l = loaded.unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_eq!(field(&l.info().artifact_sha256), sha, "{name}");
        let s = Session::create(l.m, Some(&session_desc(2, 0, TURBO_PRECISION_MODEL))).unwrap();
        s.write_text(&texts, None).unwrap();
        let r = s.run().unwrap();
        assert_eq!(r.info().stage[TURBO_EMBED_STAGE_LOOKUP], lookup, "{name}");
        assert_eq!(r.info().stage[TURBO_EMBED_STAGE_ENCODE], TURBO_STAGE_DEVICE, "{name}");
        runs.push(r.rows());
        println!("{name}: ran on the npu");
    }
    assert!(!runs.is_empty(), "the bundle has no npu artifact");
    let floor = record::tolerance(TURBO_DTYPE_F16).expect("F16 has a tolerance").min_cosine;
    if let [ids, rows] = &runs[..] {
        for (i, (a, b)) in ids.iter().zip(rows).enumerate() {
            let cos: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
            println!("text {i}: cosine {cos} between the cuts");
            assert!(cos >= floor, "text {i}: cosine {cos} between the cuts, floor {floor}");
        }
    }
}
