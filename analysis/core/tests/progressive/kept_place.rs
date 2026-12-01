//! The order of a document's layers after a run, when a layer a step
//! writes came with the document.

use super::*;

/// A layer that came with the document under a key a step writes keeps
/// its place however the pipeline runs: the store onto it is refused, so
/// no run put it there (#2839). The second document shows the order of
/// a run that stores everything is as it was.
#[test]
fn a_layer_that_came_with_the_document_keeps_its_place_in_every_run() {
    let build = |pooled: bool| {
        let steps = Analyzer::builder().add(Sentencer).add(Tokenizer { fail_on_marker: false }).add(Stemmer);
        if pooled { steps.workers(2).build().unwrap() } else { steps.build().unwrap() }
    };
    let tokens = Key::<Tokens>::DEFAULT.id();
    let documents = || {
        let mut came = Document::new("Hello world");
        came.skip(tokens, "it came skipped".into(), Provenance::by("test:given")).unwrap();
        vec![came, Document::new("Rust pipelines")]
    };
    let exported = |docs: &[Document]| -> Vec<Vec<u8>> {
        docs.iter().map(|d| export(d, &codecs()).unwrap().to_bytes().unwrap()).collect()
    };
    let layers = |d: &Document| -> Vec<String> {
        export(d, &codecs()).unwrap().layers.iter().map(|l| l.layer.clone()).collect()
    };
    let refused = [Err(Error::Duplicate(tokens)), Ok(())];

    let mut staged = documents();
    assert_eq!(build(false).run(&mut staged), refused);
    assert_eq!(layers(&staged[0]), ["turbo:tokens", "turbo:sentences", "turbo:stems"]);
    assert_eq!(layers(&staged[1]), ["turbo:sentences", "turbo:tokens", "turbo:stems"]);

    let mut pooled = documents();
    assert_eq!(build(true).run(&mut pooled), refused);
    assert_eq!(exported(&pooled), exported(&staged));

    let mut progressive = documents();
    assert_eq!(build(false).run_progressive(&mut progressive, &AtomicBool::new(false), |_| {}), refused);
    assert_eq!(exported(&progressive), exported(&staged));
}
