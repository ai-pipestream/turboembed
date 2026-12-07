//! Optional CPU check on an already converted package. The expected word IDs
//! are from the pinned publisher tokenizer with special token wrapping off.

use turbo_relation::{Gliner2Relations, gliner2::tokenizer};
use turbo_schema_extract::{Cardinality, EntityType, ExtractionSchema, Gliner2Extractor};

#[test]
#[ignore = "requires TURBO_GLINER2_FAST_PACKAGE converted with --upstream-tokenizer"]
fn both_cpu_consumers_use_the_packaged_unknown_piece_policy() {
    let package =
        turbo_pins::require(std::env::var_os("TURBO_GLINER2_FAST_PACKAGE").expect("a converted fast package"));
    let expected_pin =
        turbo_pins::named("fastino/gliner2-base-v1 fused-unknown CPU test package").expect("fast package pin");
    let (kind, digest) = turbo_pins::digest(&package).unwrap();
    assert_eq!((kind, digest.as_str()), (turbo_pins::Kind::Tree, expected_pin.sha256), "wrong pinned GLiNER2 package");
    let encoder = package.join("encoder");
    let text = "Steve İ 𐐀 ΟΣ.";
    let expected: &[&[u32]] = &[&[63278], &[584, 115544], &[507, 3], &[507, 64174]];
    let check = |ids: &[u32], starts: &[usize]| {
        for (i, want) in expected.iter().enumerate() {
            assert_eq!(&ids[starts[i]..starts[i + 1]], *want);
        }
    };
    let relations = Gliner2Relations::load(&encoder, &package, tokenizer::REPOSITORY, tokenizer::REVISION).unwrap();
    assert!(relations.execution().is_none());
    let relation = relations.pass(text, &["located in"]).unwrap();
    check(&relation.prompt.ids, &relation.prompt.word_first);
    let identity = relations.model().sha256.clone();
    drop(relations);

    let extractor = Gliner2Extractor::load(&encoder, &package, tokenizer::REPOSITORY, tokenizer::REVISION).unwrap();
    assert!(extractor.execution().is_none());
    assert_eq!(extractor.model().sha256, identity);
    let schema = ExtractionSchema {
        entities: vec![EntityType {
            name: "person".into(),
            description: None,
            threshold: None,
            cardinality: Cardinality::Repeated,
            checks: vec![],
        }],
        ..Default::default()
    };
    let pass = extractor.pass(text, &schema).unwrap();
    check(&pass.prompt().ids, &pass.prompt().token_first);
}
