//! A map in many shared parts. A clone shares every part with the original,
//! and a write copies only the part it falls in, so the store can be handed
//! to a save or a training run without holding up the documents behind it.

use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

const PARTS: usize = 4096;

#[derive(Clone, Debug)]
pub(super) struct Shards<K, V> {
    parts: Vec<Arc<BTreeMap<K, V>>>,
    len: usize,
}

impl<K: Clone + Ord + Hash, V: Clone> Shards<K, V> {
    pub(super) fn new() -> Self {
        Self { parts: (0..PARTS).map(|_| Arc::default()).collect(), len: 0 }
    }

    fn part_of(key: &K) -> usize {
        let mut hasher = DefaultHasher::new();
        key.hash(&mut hasher);
        (hasher.finish() % PARTS as u64) as usize
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn get(&self, key: &K) -> Option<&V> {
        self.parts[Self::part_of(key)].get(key)
    }

    pub(super) fn get_or_insert_with(&mut self, key: K, new: impl FnOnce() -> V) -> &mut V {
        let part = Arc::make_mut(&mut self.parts[Self::part_of(&key)]);
        let len = &mut self.len;
        part.entry(key).or_insert_with(|| {
            *len += 1;
            new()
        })
    }

    /// Every row in key order.
    pub(super) fn sorted(&self) -> BTreeMap<&K, &V> {
        self.parts.iter().flat_map(|part| part.iter()).collect()
    }
}

impl<K: Clone + Ord + Hash, V: Clone> FromIterator<(K, V)> for Shards<K, V> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(rows: I) -> Self {
        let mut out = Self::new();
        for (key, value) in rows {
            out.get_or_insert_with(key, || value);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A clone copies nothing, and a write after it copies one part and
    /// leaves the clone as it was.
    #[test]
    fn a_write_after_a_clone_copies_one_part_and_not_the_clone() {
        let mut rows: Shards<u32, u32> = (0..100_000).map(|i| (i, i)).collect();
        let taken = rows.clone();
        let shared = |a: &Shards<u32, u32>, b: &Shards<u32, u32>| {
            a.parts.iter().zip(&b.parts).filter(|(a, b)| Arc::ptr_eq(a, b)).count()
        };
        assert_eq!(shared(&rows, &taken), PARTS);
        *rows.get_or_insert_with(7, || 0) = 1;
        *rows.get_or_insert_with(7, || 0) += 1;
        assert_eq!(shared(&rows, &taken), PARTS - 1);
        assert_eq!((rows.get(&7), taken.get(&7), rows.len()), (Some(&2), Some(&7), 100_000));
        assert!(taken.sorted().into_keys().copied().eq(0..100_000), "in key order");
    }
}
