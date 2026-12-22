//! The Stage 5 analysis result kinds as wire messages
//! (proto/turbo_analysis.proto): each in-process result layer's columns
//! with its model identity, the conversion both ways, and the message
//! limits the capability listing names. Decoding rebuilds the layer and
//! re-proves its own check, so a malformed message is refused the way the
//! layer refuses a malformed column, never a panic.

// The light build reaches only part of this module (lib.rs).
#![cfg_attr(not(feature = "full"), allow(dead_code, unused_imports))]

use turbo_analysis::ModelRef;

use crate::api::{Failure, TURBO_E_CAPACITY, TURBO_E_INVALID_ARGUMENT};
use crate::proto::result as proto;

#[cfg(feature = "full")]
pub mod analyze_query;
pub mod codecs;
pub mod disclosure;
#[cfg(feature = "full")]
pub mod document;
#[cfg(feature = "full")]
pub mod extraction;
#[cfg(feature = "full")]
pub mod layers;
#[cfg(feature = "full")]
pub mod multires;
#[cfg(feature = "full")]
pub mod receipt;
#[cfg(feature = "full")]
pub mod records;
#[cfg(feature = "full")]
pub mod rerank;
#[cfg(feature = "full")]
pub mod rerank_highlight;
#[cfg(feature = "full")]
pub mod search_projection;
pub mod sparse;
pub mod tokens;
#[cfg(feature = "full")]
pub mod typed;
#[cfg(feature = "full")]
pub(crate) mod wire_names;
#[cfg(feature = "full")]
pub mod withheld_identity;

/// The most a result message may carry; the capability listing shows
/// these and a larger message is TURBO_E_CAPACITY naming the limit.
/// Nothing is truncated to fit.
pub const MAX_SPARSE_ENTRIES: u64 = 1 << 20;
pub const MAX_SPARSE_OCCURRENCES: u64 = 1 << 22;
pub const MAX_TOKEN_VECTOR_BYTES: u64 = 32 << 20;
pub const MAX_RERANK_ITEMS: u64 = 1 << 20;
pub const MAX_ANSWERS: u64 = 1 << 16;
pub const MAX_ANSWER_FRAGMENTS: u64 = 1 << 20;
pub const MAX_WINDOWS: u64 = 1 << 20;
pub const MAX_CHUNKS: u64 = 1 << 20;
pub const MAX_LEVELS: u64 = 1 << 20;
pub const MAX_FRAGMENTS: u64 = 1 << 22;
pub const MAX_GRAPH_BYTES: u64 = 64 << 20;
/// Native edits in one TypedDocumentResult's inline mapping, over every
/// view (issue #1907). A document over it is refused, never cut down.
pub const MAX_MAPPING_EDITS: u64 = 1 << 22;
/// Record values, records, closed-choice values or support rows in one
/// RecordsResult, each counted on its own.
pub const MAX_RECORD_VALUES: u64 = 1 << 20;

/// `values` as little-endian bytes, in one copy on a little-endian target.
pub(crate) fn f32_bytes(values: &[f32]) -> Vec<u8> {
    if cfg!(target_endian = "little") {
        // SAFETY: an f32 is 4 bytes with no padding, each readable as a u8.
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4) }.to_vec()
    } else {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
}

/// The whole little-endian f32 values of `bytes`, in one copy on a
/// little-endian target; a trailing part of a value is not read.
pub(crate) fn f32s(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 4;
    if cfg!(target_endian = "little") {
        let mut out = Vec::<f32>::with_capacity(n);
        // SAFETY: out has room for n values, written in full before the
        // length is set; every bit pattern is an f32.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast::<u8>(), n * 4);
            out.set_len(n);
        }
        out
    } else {
        bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }
}

/// `x`, with `-0.0` read as `0.0`. `total_cmp` orders `-0.0` below
/// `0.0`, so a relevance sort reads its scores through here first: two
/// scores of zero are then a tie, and keep the order a tie keeps. NaN
/// passes as it is.
pub(crate) fn one_zero<F: Copy + Default + PartialEq>(x: F) -> F {
    if x == F::default() { F::default() } else { x }
}

/// One result kind's wire form: to the message, and back with the
/// message's own validation, whose refusal names what it found.
///
/// This is the shared layer's Rust client surface too: a caller holding
/// an in-process result builds the message with `to_msg`, and reads a
/// received message back with `from_msg`.
pub trait Wire: Sized {
    type Msg;
    fn to_msg(&self) -> Self::Msg;
    fn from_msg(msg: &Self::Msg) -> Result<Self, Failure>;
}

/// A count over a listed limit: TURBO_E_CAPACITY naming the limit, the
/// way the server answers OUT_OF_RANGE for a request past a published
/// limit, and nothing is cut down to fit.
pub(crate) fn over(limit: &str, what: &str, n: u64) -> Failure {
    Failure::new(TURBO_E_CAPACITY, 0, format!("{what} is {n}, over the {limit} limit"))
}

/// A column count that must match another's, or the refusal names both.
fn mismatched(what: &str, got: usize, want: usize) -> Failure {
    Failure::new(
        TURBO_E_INVALID_ARGUMENT,
        0,
        format!("{what} has {got} values and should match the {want} of the column beside it"),
    )
}

/// An index built from a wire `u32`. `u32::MAX` is `Ix`'s absent
/// sentinel and `Ix::new` panics on it, so no wire value reaches
/// `Ix::new` unchecked: the sentinel (and, for `ix_bounded`, any
/// index at or past `n`) refuses naming the field, before any
/// layer is constructed.
pub fn ix_from_wire<L>(what: &str, i: u32) -> Result<turbo_analysis::Ix<L>, Failure> {
    if i == u32::MAX {
        return Err(Failure::new(TURBO_E_INVALID_ARGUMENT, 0, format!("{what}: index {i} is the absent sentinel")));
    }
    Ok(turbo_analysis::Ix::new(i))
}

pub fn ix_bounded<L>(what: &str, i: u32, n: usize) -> Result<turbo_analysis::Ix<L>, Failure> {
    if i as usize >= n {
        return Err(Failure::new(TURBO_E_INVALID_ARGUMENT, 0, format!("{what}: index {i} is outside the {n} items")));
    }
    ix_from_wire(what, i)
}

pub(crate) fn model_to_proto(m: &ModelRef) -> proto::ModelRef {
    proto::ModelRef { id: m.id.clone(), revision: m.revision.clone(), sha256: m.sha256.clone() }
}

pub(crate) fn model_from_proto(m: &proto::ModelRef) -> ModelRef {
    ModelRef { id: m.id.clone(), revision: m.revision.clone(), sha256: m.sha256.clone() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_limit_refusal_names_it() {
        let f = over("max_answers", "answers", 5);
        assert_eq!(f.code, TURBO_E_CAPACITY);
        assert!(f.message.contains("max_answers"), "{}", f.message);
        assert!(f.message.contains('5'), "{}", f.message);
        let f = mismatched("span_start", 2, 3);
        assert_eq!(f.code, TURBO_E_INVALID_ARGUMENT);
        assert!(f.message.contains("span_start"), "{}", f.message);
    }

    #[test]
    fn the_model_identity_crosses_both_ways() {
        let m = ModelRef { id: "org/model".into(), revision: "v1".into(), sha256: "abc".into() };
        let p = model_to_proto(&m);
        assert_eq!((p.id.as_str(), p.revision.as_str(), p.sha256.as_str()), ("org/model", "v1", "abc"));
        assert_eq!(model_from_proto(&p), m);
    }

    #[test]
    fn a_score_of_minus_zero_reads_as_zero_and_nothing_else_changes() {
        assert_eq!(one_zero(-0.0f32).to_bits(), 0.0f32.to_bits());
        assert_eq!(one_zero(-0.0f64).to_bits(), 0.0f64.to_bits());
        for x in [0.0f32, 1.5, -1.5, f32::MIN_POSITIVE, -f32::MIN_POSITIVE, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(one_zero(x).to_bits(), x.to_bits());
        }
        let nan = f32::from_bits(0xffc0_1234);
        assert_eq!(one_zero(nan).to_bits(), nan.to_bits());
    }
}

#[cfg(test)]
mod f32_tests {
    use super::{f32_bytes, f32s};

    #[test]
    fn f32_values_cross_as_their_little_endian_bits() {
        let values = [0.0f32, -0.0, 1.5, f32::MIN_POSITIVE, f32::INFINITY, f32::from_bits(0x7fc0_1234)];
        let bytes = f32_bytes(&values);
        let expected: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(bytes, expected);
        let back = f32s(&bytes);
        assert_eq!(back.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), values.map(f32::to_bits));
        // A trailing part of a value is not read.
        assert_eq!(f32s(&bytes[..9]).len(), 2);
        assert!(f32s(&[]).is_empty());
    }
}
