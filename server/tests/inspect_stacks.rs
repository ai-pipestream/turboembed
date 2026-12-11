//! Term stacks over layers bound to another view.

#![cfg(feature = "full")]

#[path = "inspect_safety/common.rs"]
#[allow(dead_code)]
mod common;
use common::*;
use turbo_analysis::{Document, Key, Provenance, Span, View, ViewBuilder};
use turbo_analysis_layers::SparseTerms;
use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
use turbo_kserve::inspect::project_chunks;
use turbo_kserve::proto::result::OffsetMode;

/// `base()` ("é 😀", source Sentences and Tokens) plus a longer
/// normalized view and document SparseTerms bound to it, with an entry
/// span past the end of the source text.
fn sparse_on_a_longer_view() -> Document {
    let mut d = base();
    let source = d.get::<View>().unwrap().clone();
    let mut b = ViewBuilder::new(source.text());
    b.replace(2, "e with acute");
    b.keep(source.text().len());
    let (text, alignment) = b.finish();
    let plain = Key::<View>::named("plain");
    d.add(&plain, View::derived(&source, text, alignment), Provenance::by("review-fixture")).unwrap();
    let mut terms = SparseTerms::<View>::new(model());
    terms.push(7, 1.5, Some(Span::new(13, 17)));
    terms.unit();
    let mut p = Provenance::by("review-fixture");
    p.on.push(plain.id());
    d.add(&Key::<SparseTerms<View>>::DEFAULT, terms, p).unwrap();
    d
}

#[test]
fn document_sparse_terms_on_another_view_are_refused_not_misplaced() {
    let bytes = graph(&sparse_on_a_longer_view());
    for mode in [OffsetMode::Utf8, OffsetMode::Utf16, OffsetMode::CodePoint] {
        let mut req = project(bytes.clone());
        req.offsets = mode as i32;
        let out = std::panic::catch_unwind(|| project_chunks(&req));
        let Ok(out) = out else { panic!("{mode:?}: ProjectChunks panicked on a request") };
        let err = out.expect_err("view-1 spans placed on view-0 text");
        assert_eq!(err.code, TURBO_E_INVALID_ARGUMENT, "{mode:?}");
    }
}
