//! The auxiliary government's bounded look-back.

mod common;

use turbo_analysis::{Document, Ix, Key, Layer, Provenance, TagSet};
use turbo_analysis_layers::{Dependencies, GrammarChecker, Tokens};

use common::{adverbs, build_doc};

fn with_verb_subject(doc: &mut Document) {
    let verb = doc.get::<Tokens>().unwrap().len() - 1;
    let relations = TagSet::new("ud", &["root", "nsubj", "dep"]);
    let deps = Dependencies {
        head: (0..=verb).map(|i| (i != verb).then(|| Ix::new(verb as u32))).collect(),
        relation: (0..=verb)
            .map(|i| {
                relations
                    .tag(if i == 0 {
                        "nsubj"
                    } else if i == verb {
                        "root"
                    } else {
                        "dep"
                    })
                    .unwrap()
            })
            .collect(),
        relations,
    };
    doc.add(&Key::<Dependencies>::DEFAULT, deps, Provenance::by("test:deps")).unwrap();
}

#[test]
fn auxiliary_government_stops_after_three_preceding_tokens() {
    for (distance, expected) in [(1, 1), (4, 2)] {
        let tagged = format!("They/PRP has/VBZ {}is/VBZ", adverbs(distance));
        let mut doc = build_doc(&tagged, &tagged);
        with_verb_subject(&mut doc);
        let d = GrammarChecker::new().check_document(&doc).unwrap();
        assert_eq!(d.iter().filter(|x| x.rule_id == "SVA-001").count(), expected, "{tagged}: {d:?}");
    }
}
