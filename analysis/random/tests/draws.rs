//! The generator against an independent model of the 48-bit specification.
//!
//! Gaussians are held to one unit in the last place: the method takes a
//! logarithm, whose rounding can differ between math libraries.

use turbo_random::JavaRng;

const MULTIPLIER: u64 = 0x5_DEEC_E66D;
const ADDEND: u64 = 0xB;
const MASK: u64 = (1 << 48) - 1;
const DOUBLE_UNIT: f64 = 1.0 / (1u64 << 53) as f64;
const FLOAT_UNIT: f32 = 1.0 / (1u32 << 24) as f32;

struct ReferenceRng {
    state: u64,
    cached_gaussian: Option<f64>,
}

impl ReferenceRng {
    fn new(seed: i64) -> Self {
        Self { state: (seed as u64 ^ MULTIPLIER) & MASK, cached_gaussian: None }
    }

    fn set_seed(&mut self, seed: i64) {
        *self = Self::new(seed);
    }

    fn next(&mut self, bits: u32) -> i32 {
        assert!((1..=32).contains(&bits));
        self.state = (self.state.wrapping_mul(MULTIPLIER).wrapping_add(ADDEND)) & MASK;
        (self.state >> (48 - bits)) as i32
    }

    fn next_int(&mut self) -> i32 {
        self.next(32)
    }

    fn next_int_bounded(&mut self, bound: i32) -> i32 {
        assert!(bound > 0);
        let mut r = self.next(31);
        let m = bound - 1;
        if bound & m == 0 {
            return ((bound as i64 * r as i64) >> 31) as i32;
        }
        let mut u = r;
        loop {
            r = u % bound;
            if u.wrapping_sub(r).wrapping_add(m) >= 0 {
                return r;
            }
            u = self.next(31);
        }
    }

    fn next_long(&mut self) -> i64 {
        ((self.next(32) as i64) << 32).wrapping_add(self.next(32) as i64)
    }

    fn next_boolean(&mut self) -> bool {
        self.next(1) != 0
    }

    fn next_float(&mut self) -> f32 {
        self.next(24) as f32 * FLOAT_UNIT
    }

    fn next_double(&mut self) -> f64 {
        let high = (self.next(26) as i64) << 27;
        (high + self.next(27) as i64) as f64 * DOUBLE_UNIT
    }

    fn next_gaussian(&mut self) -> f64 {
        if let Some(g) = self.cached_gaussian.take() {
            return g;
        }
        let (v1, v2, s) = loop {
            let v1 = 2.0 * self.next_double() - 1.0;
            let v2 = 2.0 * self.next_double() - 1.0;
            let s = v1 * v1 + v2 * v2;
            if s < 1.0 && s != 0.0 {
                break (v1, v2, s);
            }
        };
        let multiplier = (-2.0 * s.ln() / s).sqrt();
        self.cached_gaussian = Some(v2 * multiplier);
        v1 * multiplier
    }

    fn shuffle(&mut self, items: &mut [i32]) {
        for i in (2..=items.len() as i32).rev() {
            let j = self.next_int_bounded(i);
            items.swap((i - 1) as usize, j as usize);
        }
    }
}

#[test]
fn every_method_matches_the_independent_model() {
    let seeds = [0, 1, 23, 42, 429, 20260905, -1, i64::MIN, i64::MAX, (1 << 48) + 5];
    let bounds = [1, 2, 3, 7, 10, 16, 1000, 1 << 30, (1 << 30) + 1, i32::MAX];
    for seed in seeds {
        let (mut actual, mut reference) = (JavaRng::new(seed), ReferenceRng::new(seed));
        for _ in 0..8 {
            assert_eq!(actual.next_int(), reference.next_int(), "{seed} next_int");
        }
        for bound in bounds {
            let (mut actual, mut reference) = (JavaRng::new(seed), ReferenceRng::new(seed));
            for _ in 0..8 {
                assert_eq!(actual.next_int_bounded(bound), reference.next_int_bounded(bound), "{seed} bound {bound}");
            }
        }
        let (mut actual, mut reference) = (JavaRng::new(seed), ReferenceRng::new(seed));
        for _ in 0..8 {
            assert_eq!(actual.next_long(), reference.next_long(), "{seed} next_long");
        }
        let (mut actual, mut reference) = (JavaRng::new(seed), ReferenceRng::new(seed));
        for _ in 0..8 {
            assert_eq!(actual.next_boolean(), reference.next_boolean(), "{seed} next_boolean");
        }
        let (mut actual, mut reference) = (JavaRng::new(seed), ReferenceRng::new(seed));
        for _ in 0..8 {
            assert_eq!(actual.next_float().to_bits(), reference.next_float().to_bits(), "{seed} next_float");
        }
        let (mut actual, mut reference) = (JavaRng::new(seed), ReferenceRng::new(seed));
        for _ in 0..8 {
            assert_eq!(actual.next_double().to_bits(), reference.next_double().to_bits(), "{seed} next_double");
        }
        let (mut actual, mut reference) = (JavaRng::new(seed), ReferenceRng::new(seed));
        for _ in 0..8 {
            let (a, b) = (actual.next_gaussian().to_bits(), reference.next_gaussian().to_bits());
            assert!(a.abs_diff(b) <= 1, "{seed} next_gaussian: {a:x} against {b:x}");
        }
        let (mut actual, mut reference) = (JavaRng::new(seed), ReferenceRng::new(seed));
        let first = (actual.next_gaussian().to_bits(), reference.next_gaussian().to_bits());
        assert!(first.0.abs_diff(first.1) <= 1, "{seed} reseed first");
        actual.set_seed(seed);
        reference.set_seed(seed);
        for _ in 0..2 {
            let (a, b) = (actual.next_gaussian().to_bits(), reference.next_gaussian().to_bits());
            assert!(a.abs_diff(b) <= 1, "{seed} reseed: {a:x} against {b:x}");
        }
        for size in [0, 1, 2, 3, 10, 100] {
            let mut actual_items: Vec<i32> = (0..size).collect();
            let mut reference_items = actual_items.clone();
            JavaRng::new(seed).shuffle(&mut actual_items);
            ReferenceRng::new(seed).shuffle(&mut reference_items);
            assert_eq!(actual_items, reference_items, "{seed} shuffle {size}");
        }
    }
}

#[test]
fn a_seed_keeps_only_its_low_48_bits() {
    let mut low = JavaRng::new(5);
    let mut high = JavaRng::new((1 << 48) + 5);
    for _ in 0..16 {
        assert_eq!(low.next_long(), high.next_long());
    }
}

#[test]
fn a_bounded_draw_is_below_its_bound() {
    let mut r = JavaRng::new(1);
    for bound in [1, 2, 3, 7, 16, 1000] {
        for _ in 0..1000 {
            assert!((0..bound).contains(&r.next_int_bounded(bound)));
        }
    }
}

#[test]
fn a_clone_draws_on_from_where_it_was_made() {
    let mut r = JavaRng::new(42);
    r.next_gaussian();
    let mut twin = r.clone();
    assert_eq!(r.next_gaussian().to_bits(), twin.next_gaussian().to_bits());
    assert_eq!(r.next_long(), twin.next_long());
}

#[test]
#[should_panic(expected = "bound must be positive, got 0")]
fn a_bound_of_zero_is_refused() {
    JavaRng::new(0).next_int_bounded(0);
}

#[test]
#[should_panic(expected = "next(33)")]
fn more_than_32_bits_are_refused() {
    JavaRng::new(0).next(33);
}

#[test]
#[should_panic(expected = "next(0)")]
fn no_bits_are_refused() {
    JavaRng::new(0).next(0);
}
