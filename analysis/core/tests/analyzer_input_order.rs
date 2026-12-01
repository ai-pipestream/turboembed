use std::sync::atomic::AtomicBool;
use turbo_analysis::{Analyzer, Annotator, Bound, Document, Error, Key, Provenance, export};
use turbo_analysis_layers::{Language, Strs, export::codecs};

struct First;
impl Annotator for First {
    const ID: &'static str = "probe:first";
    type Reads = (Option<Language>,);
    type Writes = (Language,);
    fn annotate(&self, _: (Option<&Language>,)) -> Result<(Language,), Error> {
        Ok((Language { code: Strs::default(), score: vec![] },))
    }
}

struct Second;
impl Annotator for Second {
    const ID: &'static str = "probe:second";
    type Reads = (Language,);
    type Writes = (Language,);
    fn annotate(&self, (_value,): (&Language,)) -> Result<(Language,), Error> {
        Ok((Language { code: Strs::default(), score: vec![] },))
    }
}

#[test]
fn an_input_layer_hidden_from_an_optional_read_keeps_its_position() {
    let a = Analyzer::builder()
        .step(Bound::new(First).read(0, "second").write(0, "first"))
        .step(Bound::new(Second).read(0, "first").write(0, "second"))
        .build()
        .unwrap();
    let key = Key::<Language>::named("second").id();
    let mut input = Document::new("hello");
    input.skip(key, "input".into(), Provenance::by("probe:input")).unwrap();
    input.skip(Key::<Language>::named("other").id(), "input".into(), Provenance::by("probe:input")).unwrap();
    let mut staged = [input.clone()];
    let mut sequential = [input.clone()];
    let mut pooled = [input.clone()];
    let mut progressive = [input];
    assert_eq!(a.run_staged(&mut staged), [Err(Error::Duplicate(key))]);
    assert_eq!(a.run_sequential(&mut sequential), [Err(Error::Duplicate(key))]);
    assert_eq!(a.run_with_workers(&mut pooled, 2), [Err(Error::Duplicate(key))]);
    assert_eq!(a.run_progressive(&mut progressive, &AtomicBool::new(false), |_| {}), [Err(Error::Duplicate(key))]);
    let graph = |docs: &[Document]| export(&docs[0], &codecs()).unwrap();
    let stage_graph = graph(&staged);
    let order: Vec<_> = stage_graph.layers.iter().map(|layer| layer.instance.as_str()).collect();
    assert_eq!(order, ["second", "other", "first"]);
    let stage_bytes = stage_graph.to_bytes().unwrap();
    assert_eq!(graph(&sequential).to_bytes().unwrap(), stage_bytes);
    assert_eq!(graph(&pooled).to_bytes().unwrap(), stage_bytes);
    assert_eq!(graph(&progressive).to_bytes().unwrap(), stage_bytes);
}

/// The hidden layer goes back to the place it came in, not to the front:
/// here another input layer comes before it.
#[test]
fn an_input_layer_hidden_behind_another_goes_back_behind_it() {
    let a = Analyzer::builder()
        .step(Bound::new(First).read(0, "second").write(0, "first"))
        .step(Bound::new(Second).read(0, "first").write(0, "second"))
        .build()
        .unwrap();
    let key = Key::<Language>::named("second").id();
    let mut input = Document::new("hello");
    input.skip(Key::<Language>::named("other").id(), "input".into(), Provenance::by("probe:input")).unwrap();
    input.skip(key, "input".into(), Provenance::by("probe:input")).unwrap();
    let order = |docs: &[Document]| -> Vec<String> {
        export(&docs[0], &codecs()).unwrap().layers.iter().map(|layer| layer.instance.clone()).collect()
    };
    let (mut staged, mut pooled, mut progressive) = ([input.clone()], [input.clone()], [input.clone()]);
    let mut sequential = [input];
    assert_eq!(a.run_staged(&mut staged), [Err(Error::Duplicate(key))]);
    assert_eq!(a.run_sequential(&mut sequential), [Err(Error::Duplicate(key))]);
    assert_eq!(a.run_with_workers(&mut pooled, 2), [Err(Error::Duplicate(key))]);
    assert_eq!(a.run_progressive(&mut progressive, &AtomicBool::new(false), |_| {}), [Err(Error::Duplicate(key))]);
    for docs in [&staged, &sequential, &pooled, &progressive] {
        assert_eq!(order(docs), ["other", "second", "first"]);
    }
}
