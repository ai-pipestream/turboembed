//! RerankScoresResult: the turbo-analysis-embed `Reranked` layer (issue
//! #707) with its document-local indices and keys made plain, the model
//! identity riding along, not a bare float.

use std::collections::BTreeSet;

use turbo_analysis::{Layer, ModelRef};
use turbo_analysis_embed::Reranked;

use super::{MAX_RERANK_ITEMS, Wire, mismatched, model_from_proto, model_to_proto, over};
use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT};
use crate::proto::result::{InputTokens, RerankScoresResult};
use crate::stream::run::input_tokens;

/// The reranked shortlist unbundled from its layer: the source layer's
/// name and the instance the key names (two instances of one layer
/// index different items under one type), its items in relevance order,
/// one finite descending score per item, and the scoring model's
/// identity. The fields are private and read through accessors, so every
/// value comes from `new` or `from_msg`, each of which checks it.
#[derive(Debug)]
pub struct RerankScores {
    model: ModelRef,
    /// The layer the items index, its full name (turbo:levels, say).
    source: String,
    /// The source key's instance name; empty is the default instance.
    instance: String,
    items: Vec<u32>,
    scores: Vec<f32>,
    query: Option<InputTokens>,
}

impl RerankScores {
    pub fn model(&self) -> &ModelRef {
        &self.model
    }

    /// The layer the items index, its full name (turbo:levels, say).
    pub fn source(&self) -> &str {
        &self.source
    }

    /// The source key's instance name; empty is the default instance.
    pub fn instance(&self) -> &str {
        &self.instance
    }

    pub fn items(&self) -> &[u32] {
        &self.items
    }

    pub fn scores(&self) -> &[f32] {
        &self.scores
    }

    pub fn query(&self) -> Option<InputTokens> {
        self.query
    }

    /// The layer result projected as is, unchecked; only `new` calls it.
    fn project<L: Layer>(r: &Reranked<L>) -> RerankScores {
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

    /// The layer result projected, refused unless its raw query token
    /// counts are canonical and its columns pass the typed check, so a
    /// layer failing `Reranked::check` never becomes a result that passes.
    /// More than `MAX_RERANK_ITEMS` items is `TURBO_E_CAPACITY`, and a
    /// score count that is not the item count is refused, both before
    /// either column is copied.
    pub fn new<L: Layer>(r: &Reranked<L>) -> Result<Self, Failure> {
        column_bounds(r.items.len(), r.scores.len())?;
        if let Some(t) = r.query_tokens {
            input_tokens(&t)
                .map_err(|_| Failure::new(TURBO_E_INVALID_ARGUMENT, 0, "rerank query token counts disagree"))?;
        }
        let out = Self::project(r);
        out.check()?;
        Ok(out)
    }

    /// The layer's own check, re-proved on the plain columns: one finite
    /// score per item, descending, the items unique, and no more items
    /// than the wire allows.
    fn check(&self) -> Result<(), Failure> {
        if self.items.len() as u64 > MAX_RERANK_ITEMS {
            return Err(over("max_rerank_items", "reranked items", self.items.len() as u64));
        }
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

/// The item limit and one score per item, checked on the borrowed
/// columns so an oversized or mismatched input is refused before a copy.
fn column_bounds(items: usize, scores: usize) -> Result<(), Failure> {
    if items as u64 > MAX_RERANK_ITEMS {
        return Err(over("max_rerank_items", "reranked items", items as u64));
    }
    if scores != items {
        return Err(mismatched("score", scores, items));
    }
    Ok(())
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
        column_bounds(msg.item.len(), msg.score.len())?;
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
        let m = RerankScores::new(&r).unwrap();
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
            let checked = RerankScores::new(&layer);
            assert_eq!((layer.check().is_ok(), checked.is_ok()), (accepted, accepted), "{scored}, {counts:?}");
            if accepted {
                let typed = checked.unwrap();
                assert!(typed.check().is_ok(), "{scored}, {counts:?}");
                assert_eq!(typed.query, RerankScores::project(&layer).query, "{scored}, {counts:?}");
            } else {
                assert_eq!(checked.unwrap_err().code, TURBO_E_INVALID_ARGUMENT, "{scored}, {counts:?}");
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
            assert_eq!(RerankScores::new(&layer).unwrap_err().code, TURBO_E_INVALID_ARGUMENT, "{counts:?}");
            // The plain projection folds these fields to values the typed
            // check accepts, which is why only the refusing `new` is public.
            let projected = RerankScores::project(&layer);
            assert!(projected.check().is_ok(), "{counts:?}");
        }
    }

    #[test]
    fn new_refuses_every_column_fault_the_layer_refuses() {
        type Fault = fn(&mut Reranked<Chunks>);
        let faults: [(&str, Fault); 5] = [
            ("score", |r| r.scores.truncate(1)),
            ("finite", |r| r.scores[1] = f32::NAN),
            ("descending", |r| r.scores.swap(0, 1)),
            ("unique", |r| r.items[1] = r.items[0]),
            ("scored item", |r| {
                r.items.clear();
                r.scores.clear();
            }),
        ];
        for (word, fault) in faults {
            let mut layer = sample();
            fault(&mut layer);
            assert!(layer.check().is_err(), "{word}");
            let e = RerankScores::new(&layer).unwrap_err();
            assert_eq!(e.code, TURBO_E_INVALID_ARGUMENT, "{word}");
            assert!(e.message.contains(word), "{word}: {e:?}");
        }
    }

    #[test]
    fn both_checked_paths_share_the_item_limit() {
        let n = MAX_RERANK_ITEMS as usize + 1;
        let layer = Reranked {
            source: Key::<Chunks>::DEFAULT,
            items: (0..n as u32).map(turbo_analysis::Ix::new).collect(),
            scores: vec![1.0; n],
            model: model(),
            query_tokens: None,
        };
        let e = RerankScores::new(&layer).unwrap_err();
        assert_eq!(e.code, TURBO_E_CAPACITY);
        assert!(e.message.contains("max_rerank_items"), "{e:?}");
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
            let m = RerankScores::new(&r).unwrap();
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
        let m = RerankScores::new(&r).unwrap();
        assert_eq!(m.instance, "");
        assert_eq!(RerankScores::from_msg(&m.to_msg()).unwrap().instance, "");
    }

    fn refused(mut f: impl FnMut(&mut RerankScoresResult)) -> Failure {
        let mut msg = RerankScores::new(&sample()).unwrap().to_msg();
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
        let mut msg = RerankScores::new(&sample()).unwrap().to_msg();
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
