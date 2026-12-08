//! Optional CPU check on a package converted with the pinned publisher tokenizer.

use turbo_relation::{
    Gliner2Relations,
    gliner2::{tokenizer, words::WordSpan},
};
use turbo_schema_extract::{Cardinality, EntityType, ExtractionSchema, Gliner2Extractor};

// Publisher tokenizer IDs, encoded per prompt component without special-token wrapping.
const RELATION_PREFIX: &[u32] = &[287, 128003, 1137, 267, 287, 128006, 761, 128006, 6214, 1263, 1263, 128002];
const ENTITY_PREFIX: &[u32] = &[287, 128003, 6967, 287, 128005, 604, 1263, 1263, 128002];
const ASCII_IDS: &[u32] = &[266, 36041, 4894, 47136, 1084];
const UNICODE_IDS: &[u32] = &[63278, 584, 115544, 507, 3, 507, 64174, 323];
const FUSED_IDENTITY: &str = "fd53c7e0d4f367ebb4e945f09ed4196728c944b375ab6f7f84848702c12f25f0";

struct Case {
    text: &'static str,
    text_ids: &'static [u32],
    word_ranges: &'static [(usize, usize)],
}

const CASES: &[Case] = &[
    Case { text: "Alice visits Paris!", text_ids: ASCII_IDS, word_ranges: &[(0, 5), (6, 12), (13, 18), (18, 19)] },
    Case {
        text: "Steve İ 𐐀𐐀 ΟΣ",
        text_ids: UNICODE_IDS,
        // The final period is virtual and starts at the end of the original text.
        word_ranges: &[(0, 5), (6, 8), (9, 17), (18, 22), (22, 23)],
    },
];

fn check(case: &Case, prefix: &[u32], ids: &[u32], words: &[WordSpan<'_>]) {
    assert_eq!(ids, [prefix, case.text_ids].concat(), "{}", case.text);
    let ranges: Vec<_> = words.iter().map(|word| (word.start, word.end)).collect();
    assert_eq!(ranges, case.word_ranges, "{}", case.text);
}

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
    let relations = Gliner2Relations::load(&encoder, &package, tokenizer::REPOSITORY, tokenizer::REVISION).unwrap();
    assert!(relations.execution().is_none());
    for case in CASES {
        let pass = relations.pass(case.text, &["located in"]).unwrap();
        check(case, RELATION_PREFIX, &pass.prompt.ids, &pass.prompt.words);
    }
    // The policy has its own identity: the SHA-256 of the policy name and the
    // weights, SentencePiece and publisher tokenizer digests, one per line,
    // never the weights digest (845fc4bd...) that a raw package reports.
    let identity = relations.model().sha256.clone();
    assert_eq!(identity, FUSED_IDENTITY);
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
    for case in CASES {
        let pass = extractor.pass(case.text, &schema).unwrap();
        check(case, ENTITY_PREFIX, &pass.prompt().ids, &pass.prompt().words);
    }
}
