//! turbo_model_load_desc: which of a bundle's artifacts a load takes, by
//! where the artifact's graph starts.

use super::*;

/// The small BERT with a second cpu weights artifact after the first.
fn two_weights(name: &str) -> Fixture {
    let mut f = Fixture::model(name);
    f.weights("weights/other.safetensors", &tiny_weights(1));
    let mut other = f.manifest["artifacts"][0].clone();
    other["name"] = json!("weights-other");
    other["files"] = json!(["weights/other.safetensors"]);
    f.manifest["artifacts"].as_array_mut().unwrap().push(other);
    f
}

fn load(f: &Fixture, graph_input: u32) -> std::result::Result<Loaded, Failure> {
    Loaded::load_input(f.write(), cpu, graph_input)
}

#[test]
fn the_default_and_the_input_every_artifact_has_load_the_first() {
    let f = two_weights("input-default");
    let first = f.sha256("weights/model.safetensors");
    for graph_input in [TURBO_GRAPH_INPUT_DEFAULT, TURBO_GRAPH_INPUT_TOKEN_IDS] {
        let l = load(&f, graph_input).unwrap_or_else(|e| panic!("{graph_input}: {e:?}"));
        assert_eq!(field(&l.info().artifact_sha256), first, "{graph_input}");
    }
}

/// A bundle without the input asked for is refused, naming what each
/// artifact has: another cut is never loaded in its place.
#[test]
fn an_input_no_artifact_has_is_no_artifact() {
    let e = load(&two_weights("input-none"), TURBO_GRAPH_INPUT_EMBEDDINGS).err().expect("refused");
    assert_eq!(e.code, BUNDLE_NO_ARTIFACT);
    for name in ["weights-f32", "weights-other"] {
        let why = format!("{name}: graph_input INPUT_TOKEN_IDS is not the INPUT_EMBEDDINGS asked for");
        assert!(e.message.contains(&why), "{e:?}");
    }
}

#[test]
fn an_unknown_input_and_a_wrong_struct_size_are_refused() {
    let f = two_weights("input-unknown");
    let e = load(&f, 3).err().expect("refused");
    assert!(e.is(INVALID_ARGUMENT, "graph_input 3") && e.field == 1, "{e:?}");

    let l = load(&f, TURBO_GRAPH_INPUT_DEFAULT).unwrap_or_else(|e| panic!("{e:?}"));
    let dir = f.write();
    let desc = turbo_model_desc { struct_size: 4, graph_input: TURBO_GRAPH_INPUT_TOKEN_IDS };
    let (mut m, mut err) = (ptr::null_mut(), new_error());
    let rc = unsafe { turbo_model_load_desc(l.ctx, text(dir.to_str().unwrap()), &desc, &mut m, &mut err) };
    assert!(m.is_null());
    assert!(failure(rc, &err).is(INVALID_STRUCT_SIZE, "turbo_model_desc.struct_size is 4"), "{:?}", failure(rc, &err));

    let rc = unsafe { turbo_model_load_desc(l.ctx, text(dir.to_str().unwrap()), ptr::null(), &mut m, &mut err) };
    assert_eq!(rc, 0, "NULL is 0 in every field: {:?}", failure(rc, &err));
    let l = Loaded::model(m);
    assert_eq!(field(&l.info().artifact_sha256), f.sha256("weights/model.safetensors"));
}
