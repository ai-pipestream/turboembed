//! The generator against an independent model of the 48-bit specification.
//!
//! The independent Gaussian model is compared bit for bit. Literal Gaussian
//! anchors allow one unit in the last place for math-library rounding.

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
        let bound = bound as u32;
        if bound.is_power_of_two() {
            return (self.next(31) as u32 >> (31 - bound.trailing_zeros())) as i32;
        }
        let limit = (1u64 << 31) - ((1u64 << 31) % bound as u64);
        loop {
            let u = self.next(31) as u64;
            if u < limit {
                return (u % bound as u64) as i32;
            }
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
            let x = actual.next_float();
            assert!((0.0..1.0).contains(&x), "{seed} next_float out of range: {x}");
            assert_eq!(x.to_bits(), reference.next_float().to_bits(), "{seed} next_float");
        }
        let (mut actual, mut reference) = (JavaRng::new(seed), ReferenceRng::new(seed));
        for _ in 0..8 {
            let x = actual.next_double();
            assert!((0.0..1.0).contains(&x), "{seed} next_double out of range: {x}");
            assert_eq!(x.to_bits(), reference.next_double().to_bits(), "{seed} next_double");
        }
        let (mut actual, mut reference) = (JavaRng::new(seed), ReferenceRng::new(seed));
        for _ in 0..8 {
            assert_eq!(actual.next_gaussian().to_bits(), reference.next_gaussian().to_bits(), "{seed} next_gaussian");
        }
        let (mut actual, mut reference) = (JavaRng::new(seed), ReferenceRng::new(seed));
        assert_eq!(actual.next_gaussian().to_bits(), reference.next_gaussian().to_bits(), "{seed} reseed first");
        actual.set_seed(seed);
        reference.set_seed(seed);
        for _ in 0..2 {
            assert_eq!(actual.next_gaussian().to_bits(), reference.next_gaussian().to_bits(), "{seed} reseed");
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
fn seed_42_has_literal_sequence_anchors() {
    let mut r = JavaRng::new(42);
    let ints: Vec<i32> = (0..8).map(|_| r.next_int()).collect();
    assert_eq!(ints, [-1170105035, 234785527, -1360544799, 205897768, 1325939940, -248792245, 1190043011, -1255373459]);
    let mut r = JavaRng::new(42);
    let bounded: Vec<i32> = (0..8).map(|_| r.next_int_bounded(10)).collect();
    assert_eq!(bounded, [0, 3, 8, 4, 0, 5, 5, 8]);
    let mut r = JavaRng::new(42);
    let bounded: Vec<i32> = (0..8).map(|_| r.next_int_bounded(16)).collect();
    assert_eq!(bounded, [11, 0, 10, 0, 4, 15, 4, 11]);
    let mut r = JavaRng::new(42);
    let longs: Vec<i64> = (0..3).map(|_| r.next_long()).collect();
    assert_eq!(longs, [-5025562857975149833, -5843495416241995736, 5694868678511409995]);
    let mut r = JavaRng::new(42);
    let booleans: Vec<bool> = (0..8).map(|_| r.next_boolean()).collect();
    assert_eq!(booleans, [true, false, true, false, false, true, false, true]);
    let mut r = JavaRng::new(42);
    let floats: Vec<u32> = (0..8).map(|_| r.next_float().to_bits()).collect();
    assert_eq!(
        floats,
        [0x3f3a419d, 0x3d5fe8a0, 0x3f2ee7bb, 0x3d445c00, 0x3e9e1078, 0x3f712bbb, 0x3e8ddd3a, 0x3f352c85]
    );
    let mut r = JavaRng::new(42);
    let doubles: Vec<u64> = (0..8).map(|_| r.next_double().to_bits()).collect();
    assert_eq!(
        doubles,
        [
            0x3fe74833a06ff457,
            0x3fe5dcf778622e01,
            0x3fd3c20f3f12bbb4,
            0x3fd1bba76b52c856,
            0x3fe54c2d50bb0864,
            0x3fece86cf39c2cbe,
            0x3fd79a23a61b35c8,
            0x3fd1a5db3b0bfbe2,
        ]
    );
    let mut r = JavaRng::new(42);
    let gaussians: Vec<u64> = (0..4).map(|_| r.next_gaussian().to_bits()).collect();
    for (got, want) in
        gaussians.iter().zip([0x3ff2453e82115d87, 0x3fed6bca38120848, 0xbfee654eb7a040c2, 0xbff1b63b72513280])
    {
        assert!(got.abs_diff(want) <= 1, "Gaussian {got:x} against {want:x}");
    }
    let mut r = JavaRng::new(42);
    r.next_int();
    r.set_seed(42);
    assert_eq!(r.next_int(), -1170105035);
    let mut items: Vec<i32> = (0..10).collect();
    JavaRng::new(42).shuffle(&mut items);
    assert_eq!(items, [4, 6, 2, 1, 7, 9, 8, 5, 3, 0]);
}

#[test]
fn rejection_boundaries_and_negative_bounds_are_pinned() {
    assert_eq!(JavaRng::new(64442880806084).next_int_bounded(3), 2);
    let mut rejected = JavaRng::new(266262712077508);
    assert_eq!(rejected.next_int_bounded(3), 1);
    assert_eq!(rejected.next_int_bounded(3), 0);
    let mut maximum = JavaRng::new(142379987759401);
    assert_eq!(maximum.next(31), 2147483647);
    assert_eq!(maximum.next_int_bounded(i32::MAX), 2147291273);
    assert_eq!(maximum.next_int_bounded(i32::MAX), 579858406);
    assert_eq!(JavaRng::new(142379987759401).next_float().to_bits(), 0x3f7fffff);
    for bound in [-1, i32::MIN] {
        let result = std::panic::catch_unwind(|| JavaRng::new(0).next_int_bounded(bound));
        assert!(result.is_err(), "bound {bound} was accepted");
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
