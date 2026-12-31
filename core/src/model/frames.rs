//! One encoder compiled at several lengths. A compiled graph costs its
//! whole frame whatever a row holds, so a bundle may carry the same graph at
//! shorter ones too, and a write runs in the shortest its rows fit.

use crate::manifest::{Artifact, Format, Manifest};

/// The artifacts that are `index`'s graph at a shorter `fixed_seq`, shortest
/// first: OpenVINO IRs for the same backends and target, from the same input
/// to the same output, in the same dtype and frame of rows. Of two at one
/// length the first counts, as in rule 6. A longer one is not used: `index`
/// is what the manifest prefers, and it sets the model's length.
pub fn shorter_frames(m: &Manifest, index: usize) -> Vec<usize> {
    fn graph(a: &Artifact) -> impl PartialEq + '_ {
        (&a.backends, &a.target, a.graph_input, a.graph_output, a.compute_dtype, a.fixed_batch, &a.host_weights)
    }
    let whole = &m.artifacts[index];
    if whole.format != Format::OpenvinoIr {
        return Vec::new();
    }
    let mut shorter: Vec<usize> = (0..m.artifacts.len())
        .filter(|&i| {
            let a = &m.artifacts[i];
            a.format == Format::OpenvinoIr && a.fixed_seq < whole.fixed_seq && graph(a) == graph(whole)
        })
        .collect();
    shorter.sort_by_key(|&i| m.artifacts[i].fixed_seq);
    shorter.dedup_by_key(|&mut i| m.artifacts[i].fixed_seq);
    shorter
}
