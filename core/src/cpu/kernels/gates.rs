//! The gates of an LSTM step, over one sequence's row of gate sums.

use super::Isa;
use crate::head::{sigmoid, tanh};

/// One step of a sequence: from `sums` [4 * hidden], its gates (i, f, g,
/// o) before their sigmoids and tanh, the next `cell` and `state`, each
/// `hidden` wide. The same bits on every instruction set: no multiply is
/// fused with an add on any.
pub(in crate::cpu) fn lstm_gates(isa: Isa, sums: &[f32], state: &mut [f32], cell: &mut [f32]) {
    match isa {
        Isa::Portable => gates(sums, state, cell),
        // SAFETY: an Isa other than Portable is one this processor has.
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => unsafe { avx2(sums, state, cell) },
        // SAFETY: as above.
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 => unsafe { avx512(sums, state, cell) },
        // SAFETY: as above.
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => unsafe { neon(sums, state, cell) },
    }
}

#[inline(always)]
fn gates(sums: &[f32], state: &mut [f32], cell: &mut [f32]) {
    let h = state.len();
    let (i, rest) = sums.split_at(h);
    let (f, rest) = rest.split_at(h);
    let (g, o) = rest.split_at(h);
    for ((((s, c), (i, f)), g), o) in state.iter_mut().zip(cell).zip(i.iter().zip(f)).zip(g).zip(o) {
        *c = sigmoid(*f) * *c + sigmoid(*i) * tanh(*g);
        *s = sigmoid(*o) * tanh(*c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn avx2(sums: &[f32], state: &mut [f32], cell: &mut [f32]) {
    gates(sums, state, cell)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
fn avx512(sums: &[f32], state: &mut [f32], cell: &mut [f32]) {
    gates(sums, state, cell)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn neon(sums: &[f32], state: &mut [f32], cell: &mut [f32]) {
    gates(sums, state, cell)
}

#[cfg(test)]
mod tests {
    use super::super::isas;
    use super::*;

    /// A step computed gate by gate, each value on its own.
    #[test]
    fn a_step_is_the_same_bits_on_every_instruction_set() {
        let hidden = 67;
        // Past both tails of the sigmoid, and through zero.
        let sums: Vec<f32> = (0..4 * hidden).map(|n| (n as f32 * 0.731).sin() * 120.0 * (n % 7) as f32 / 6.0).collect();
        let before: Vec<f32> = (0..hidden).map(|n| (n as f32 * 0.37).cos() * 3.0).collect();
        let (mut want_state, mut want_cell) = (vec![0.0f32; hidden], before.clone());
        for j in 0..hidden {
            let c = sigmoid(sums[hidden + j]) * before[j] + sigmoid(sums[j]) * tanh(sums[2 * hidden + j]);
            (want_cell[j], want_state[j]) = (c, sigmoid(sums[3 * hidden + j]) * tanh(c));
        }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for isa in isas() {
            let (mut state, mut cell) = (vec![0.0; hidden], before.clone());
            lstm_gates(isa, &sums, &mut state, &mut cell);
            assert_eq!(bits(&cell), bits(&want_cell), "{isa:?}: cell");
            assert_eq!(bits(&state), bits(&want_state), "{isa:?}: state");
        }
    }
}
