//! RerankScoresResult: the turbo-analysis-embed `Reranked` layer (issue
//! #707) with its document-local indices and keys made plain, the model
//! identity riding along, not a bare float.

use std::collections::BTreeSet;

use turbo_analysis::{Layer, ModelRef};
use turbo_analysis_embed::Reranked;

use super::{MAX_RERANK_ITEMS, Wire, mismatched, model_from_proto, model_to_proto, over};
use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT};
use crate::proto::result::{InputTokens, RerankScoresResult};

/// The reranked shortlist unbundled from its layer: the source layer's
/// name and the instance the key names (two instances of one layer
/// index different items under one type), its items in relevance order,
/// one finite descending score per item, and the scoring model's
/// identity.
#[derive(Debug)]
pub struct RerankScores {
    pub model: ModelRef,
    /// The layer the items index, its full name (turbo:levels, say).
    pub source: String,
    /// The source key's instance name; empty is the default instance.
    pub instance: String,
    pub items: Vec<u32>,
    pub scores: Vec<f32>,
    pub query: Option<InputTokens>,
}

impl RerankScores {
    /// The layer result the rerank came from.
    pub fn new<L: Layer>(r: &Reranked<L>) -> RerankScores {
        debug_assert!(r.check().is_ok(), "invalid Reranked layer: {:?}", r.check().err());
        let query = r.query_tokens.map(|t| InputTokens {
            kept: t.kept,
            seen: (t.seen_known != 0).then_some(t.seen),
            truncated: t.truncated != 0,
        });
        RerankScores {
            model: r.model.clone(),
            source: r.source.id().layer.to_string(),
            instance: r.source.name.to_string(),
            items: r.items.iter().map(|i| i.get() as u32).collect(),
            scores: r.scores.clone(),
            query,
        }
    }

    /// The layer's own check, re-proved on the plain columns: one finite
    /// score per item, descending, the items unique.
    fn check(&self) -> Result<(), Failure> {
        if self.scores.len() != self.items.len() {
            return Err(mismatched("score", self.scores.len(), self.items.len()));
        }
        if self.scores.iter().any(|s| !s.is_finite()) {
            return Err(Failure::new(TURBO_E_INVALID_ARGUMENT, 0, "one finite relevance score per item"));
        }
        if self.scores.windows(2).any(|w| w[0] < w[1]) {
            return Err(Failure::new(TURBO_E_INVALID_ARGUMENT, 0, "reranked scores must be descending"));
        }
        if self.items.iter().collect::<BTreeSet<_>>().len() != self.items.len() {
            return Err(Failure::new(TURBO_E_INVALID_ARGUMENT, 0, "reranked items must be unique"));
        }
        if let Some(q) = &self.query {
            if self.scores.is_empty() {
                return Err(Failure::new(
                    TURBO_E_INVALID_ARGUMENT,
                    0,
                    "rerank query token counts require a scored item",
                ));
            }
            let valid = match q.seen {
                Some(seen) => q.kept <= seen && q.truncated == (q.kept < seen),
                None => q.truncated,
            };
            if !valid {
                return Err(Failure::new(TURBO_E_INVALID_ARGUMENT, 0, "rerank query token counts disagree"));
            }
        }
        Ok(())
    }
}

impl Wire for RerankScores {
    type Msg = RerankScoresResult;

    fn to_msg(&self) -> RerankScoresResult {
        RerankScoresResult {
            model: Some(model_to_proto(&self.model)),
            source: self.source.clone(),
            source_instance: self.instance.clone(),
            item: self.items.clone(),
            score: self.scores.clone(),
            query: self.query,
        }
    }

    fn from_msg(msg: &RerankScoresResult) -> Result<Self, Failure> {
        if msg.item.len() as u64 > MAX_RERANK_ITEMS {
            return Err(over("max_rerank_items", "reranked items", msg.item.len() as u64));
        }
        let out = RerankScores {
            model: msg.model.as_ref().map(model_from_proto).unwrap_or(ModelRef {
                id: String::new(),
                revision: String::new(),
                sha256: String::new(),
            }),
            source: msg.source.clone(),
            instance: msg.source_instance.clone(),
            items: msg.item.clone(),
            scores: msg.score.clone(),
            query: msg.query,
        };
        out.check()?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::TURBO_E_CAPACITY;
    use turbo_analysis::Key;
    use turbo_analysis_layers::Chunks;

    fn model() -> ModelRef {
        ModelRef { id: "org/reranker".into(), revision: "v2".into(), sha256: "f00d".into() }
    }

    /// The layer result a rerank annotator writes, over two chunks.
    fn sample() -> Reranked<Chunks> {
        let r = Reranked {
            source: Key::named("candidates"),
            items: vec![turbo_analysis::Ix::new(7), turbo_analysis::Ix::new(2)],
            scores: vec![9.5, 1.25],
            model: model(),
            query_tokens: Some(turbo::turbo_row_tokens { kept: 4, seen: 20, seen_known: 1, truncated: 1 }),
        };
        r.check().unwrap();
        r
    }

    #[test]
    fn the_wire_round_trip_is_unchanged() {
        let r = sample();
        let m = RerankScores::new(&r);
        assert_eq!(m.source, "turbo:chunks");
        assert_eq!(m.instance, "candidates");
        let back = RerankScores::from_msg(&m.to_msg()).unwrap();
        assert_eq!(back.model, r.model);
        assert_eq!(back.items, r.items.iter().map(|i| i.get() as u32).collect::<Vec<_>>());
        assert_eq!(back.scores, r.scores);
        assert_eq!(back.instance, "candidates");
        assert_eq!(back.query, m.query);
        assert_eq!(back.query.unwrap().seen, Some(20));
    }

    #[test]
    fn query_counts_agree_in_the_layer_and_typed_result() {
        let row =
            |kept, seen, seen_known, truncated| Some(turbo::turbo_row_tokens { kept, seen, seen_known, truncated });
        for (scored, counts, accepted) in [
            (false, None, true),
            (false, row(0, 0, 1, 0), false),
            (false, row(4, 20, 1, 1), false),
            (true, None, true), // Legacy results carry no counts.
            (true, row(0, 0, 1, 0), true),
            (true, row(4, 4, 1, 0), true),
            (true, row(4, 20, 1, 1), true),
            (true, row(4, 0, 0, 1), true),
            (true, row(4, 0, 0, 0), false),
            (true, row(4, 3, 1, 0), false),
            (true, row(4, 4, 1, 1), false),
            (true, row(4, 20, 1, 0), false),
        ] {
            let mut layer = sample();
            if !scored {
                layer.items.clear();
                layer.scores.clear();
            }
            layer.query_tokens = counts;
            let raw_typed = RerankScores {
                model: layer.model.clone(),
                source: layer.source.id().layer.to_string(),
                instance: layer.source.name.to_string(),
                items: layer.items.iter().map(|i| i.get() as u32).collect(),
                scores: layer.scores.clone(),
                query: counts.map(|t| InputTokens {
                    kept: t.kept,
                    seen: (t.seen_known != 0).then_some(t.seen),
                    truncated: t.truncated != 0,
                }),
            };
            assert_eq!(
                (layer.check().is_ok(), raw_typed.check().is_ok()),
                (accepted, accepted),
                "{scored}, {counts:?}"
            );
            if accepted {
                assert!(RerankScores::new(&layer).check().is_ok(), "{scored}, {counts:?}");
            } else if cfg!(debug_assertions) {
                assert!(std::panic::catch_unwind(|| RerankScores::new(&layer)).is_err(), "{scored}, {counts:?}");
            } else {
                assert_eq!(RerankScores::new(&layer).query, raw_typed.query, "{scored}, {counts:?}");
            }
        }
    }

    #[test]
    fn the_layer_requires_canonical_row_token_fields() {
        let mut layer = sample();
        for counts in [
            turbo::turbo_row_tokens { kept: 4, seen: 4, seen_known: 2, truncated: 0 },
            turbo::turbo_row_tokens { kept: 4, seen: 0, seen_known: 0, truncated: 2 },
            turbo::turbo_row_tokens { kept: 4, seen: 8, seen_known: 1, truncated: 2 },
            turbo::turbo_row_tokens { kept: 4, seen: 8, seen_known: 0, truncated: 1 },
        ] {
            layer.query_tokens = Some(counts);
            assert!(layer.check().is_err(), "{counts:?}");
            if cfg!(debug_assertions) {
                assert!(std::panic::catch_unwind(|| RerankScores::new(&layer)).is_err(), "{counts:?}");
            } else {
                let _ = RerankScores::new(&layer);
            }
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    fn new_requires_a_valid_layer_in_debug_builds() {
        let base = || {
            let mut r = sample();
            r.query_tokens = None;
            r
        };
        let mut short_scores = base();
        short_scores.scores.pop();
        let mut nan_score = base();
        nan_score.scores[0] = f32::NAN;
        let mut unsorted = base();
        unsorted.scores.swap(0, 1);
        let mut duplicate = base();
        duplicate.items[1] = duplicate.items[0];
        for bad in [short_scores, nan_score, unsorted, duplicate] {
            assert!(bad.check().is_err());
            assert!(std::panic::catch_unwind(|| RerankScores::new(&bad)).is_err());
        }
    }

    #[test]
    fn the_source_instance_distinguishes_two_instances_of_one_layer() {
        // Item 0 of one instance can be a different chunk than item 0 of
        // the other; the name keeps them apart on the wire.
        for name in ["shortlist-a", "shortlist-b"] {
            let r = Reranked {
                source: Key::<Chunks>::named(name),
                items: vec![turbo_analysis::Ix::new(0)],
                scores: vec![1.0],
                model: model(),
                query_tokens: None,
            };
            r.check().unwrap();
            let m = RerankScores::new(&r);
            assert_eq!(m.instance, name);
            let back = RerankScores::from_msg(&m.to_msg()).unwrap();
            assert_eq!((back.source.as_str(), back.instance.as_str()), ("turbo:chunks", name));
        }
        // The default instance is empty on the wire.
        let r = Reranked {
            source: Key::<Chunks>::DEFAULT,
            items: vec![turbo_analysis::Ix::new(3)],
            scores: vec![2.0],
            model: model(),
            query_tokens: None,
        };
        let m = RerankScores::new(&r);
        assert_eq!(m.instance, "");
        assert_eq!(RerankScores::from_msg(&m.to_msg()).unwrap().instance, "");
    }

    fn refused(mut f: impl FnMut(&mut RerankScoresResult)) -> Failure {
        let mut msg = RerankScores::new(&sample()).to_msg();
        f(&mut msg);
        RerankScores::from_msg(&msg).unwrap_err()
    }

    #[test]
    fn garbage_is_refused_without_panicking() {
        let e = refused(|m| {
            m.score.pop();
        });
        assert!(e.message.contains("score"), "{e:?}");
        let e = refused(|m| {
            m.score[0] = f32::INFINITY;
        });
        assert!(e.message.contains("finite"), "{e:?}");
        let e = refused(|m| {
            m.score.swap(0, 1);
        });
        assert!(e.message.contains("descending"), "{e:?}");
        let e = refused(|m| {
            m.item[1] = 7;
        });
        assert!(e.message.contains("unique"), "{e:?}");
        let e = refused(|m| {
            m.query = Some(InputTokens { kept: 5, seen: Some(4), truncated: false });
        });
        assert!(e.message.contains("counts"), "{e:?}");
        // Equal scores are allowed; the layer's own check agrees.
        let mut msg = RerankScores::new(&sample()).to_msg();
        msg.score[1] = msg.score[0];
        let back = RerankScores::from_msg(&msg).unwrap();
        assert_eq!(back.scores[0], back.scores[1]);
        // Nothing at all: an empty rerank is a valid abstention.
        let back = RerankScores::from_msg(&RerankScoresResult::default()).unwrap();
        assert!(back.items.is_empty() && back.scores.is_empty() && back.instance.is_empty());
    }

    #[test]
    fn over_the_item_limit_names_it() {
        let msg = RerankScoresResult {
            item: vec![1; MAX_RERANK_ITEMS as usize + 1],
            score: vec![1.0; MAX_RERANK_ITEMS as usize + 1],
            ..Default::default()
        };
        let e = RerankScores::from_msg(&msg).unwrap_err();
        assert_eq!(e.code, TURBO_E_CAPACITY);
        assert!(e.message.contains("max_rerank_items"), "{e:?}");
    }
}
