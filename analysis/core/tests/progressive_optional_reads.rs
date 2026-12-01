use std::sync::atomic::AtomicBool;
use turbo_analysis::{Analyzer, Annotator, Bound, Document, Error, Key, Provenance};
use turbo_analysis_layers::{Language, Strs};

struct First;
impl Annotator for First {
    const ID: &'static str = "probe:first";
    type Reads = (Option<Language>,);
    type Writes = (Language,);
    fn annotate(&self, (optional,): (Option<&Language>,)) -> Result<(Language,), Error> {
        let mut code = Strs::default();
        code.push(if optional.is_some() { "en" } else { "fr" });
        Ok((Language { code, score: vec![1.0] },))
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
fn progressive_masks_an_optional_read_from_a_later_stage() {
    let a = Analyzer::builder()
        .step(Bound::new(First).read(0, "second").write(0, "first"))
        .step(Bound::new(Second).read(0, "first").write(0, "second"))
        .build()
        .unwrap();
    let key = Key::<Language>::named("second").id();
    let mut input = Document::new("hello");
    let mut code = Strs::default();
    code.push("de");
    input
        .add(&Key::<Language>::named("second"), Language { code, score: vec![1.0] }, Provenance::by("probe:input"))
        .unwrap();
    let mut staged = [input.clone()];
    let mut pooled = [input.clone()];
    let mut progressive = [input];
    assert_eq!(a.run_staged(&mut staged), [Err(Error::Duplicate(key))]);
    assert_eq!(a.run_with_workers(&mut pooled, 2), [Err(Error::Duplicate(key))]);
    assert_eq!(a.run_progressive(&mut progressive, &AtomicBool::new(false), |_| {}), [Err(Error::Duplicate(key))]);
    for docs in [&staged, &pooled, &progressive] {
        assert_eq!(docs[0].get_key(&Key::<Language>::named("first")).unwrap().best(), Some(("fr", 1.0)));
        assert_eq!(docs[0].get_key(&Key::<Language>::named("second")).unwrap().best(), Some(("de", 1.0)));
        assert!(!docs[0].provenance(Key::<Language>::named("first").id()).unwrap().reads.contains(&key));
    }
}
