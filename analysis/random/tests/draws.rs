//! The generator against what a JDK draws.
//!
//! `tests/fixtures/draws.txt` is the output of `tests/jdk/Draws.java`: for
//! each seed and each method, the first draws of a `java.util.Random` made
//! new from that seed. Every line is drawn again here and compared, a
//! float and a double by their bits. A Gaussian is held to one unit in
//! the last place: it takes a logarithm, the JDK's is fdlibm's and this
//! one is the platform's, and the two round some arguments differently.

use turbo_random::JavaRng;

const DRAWS: &str = include_str!("fixtures/draws.txt");

/// The Gaussians of one fixture line, as bits: `count` in a row, or one,
/// the seed set again, then two more.
fn gaussians(seed: i64, reseed: bool, count: usize) -> Vec<u64> {
    let mut r = JavaRng::new(seed);
    if reseed {
        let first = r.next_gaussian();
        r.set_seed(seed);
        return [first, r.next_gaussian(), r.next_gaussian()].map(f64::to_bits).to_vec();
    }
    (0..count).map(|_| r.next_gaussian().to_bits()).collect()
}

/// The draws of one fixture line, as the fixture prints them.
fn draw(seed: i64, method: &str, rest: &[&str]) -> Vec<String> {
    let mut r = JavaRng::new(seed);
    let each = |r: &mut JavaRng, one: &dyn Fn(&mut JavaRng) -> String| (0..rest.len()).map(|_| one(r)).collect();
    match method {
        "next_int" => each(&mut r, &|r| r.next_int().to_string()),
        "next_long" => each(&mut r, &|r| r.next_long().to_string()),
        "next_boolean" => each(&mut r, &|r| u8::from(r.next_boolean()).to_string()),
        "next_float" => each(&mut r, &|r| format!("{:x}", r.next_float().to_bits())),
        "next_double" => each(&mut r, &|r| format!("{:x}", r.next_double().to_bits())),
        other => panic!("no such method in the fixture: {other}"),
    }
}

#[test]
fn every_method_draws_what_the_jdk_draws() {
    let (mut lines, mut gaussian_lines) = (0, 0);
    for line in DRAWS.lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        let seed: i64 = fields[0].parse().unwrap();
        let (drawn, expected) = match fields[1] {
            "next_int_bounded" => {
                let bound: i32 = fields[2].parse().unwrap();
                let mut r = JavaRng::new(seed);
                let drawn = (3..fields.len()).map(|_| r.next_int_bounded(bound).to_string()).collect();
                (drawn, &fields[3..])
            }
            "shuffle" => {
                let size: i32 = fields[2].parse().unwrap();
                let mut items: Vec<i32> = (0..size).collect();
                JavaRng::new(seed).shuffle(&mut items);
                (items.iter().map(i32::to_string).collect(), &fields[3..])
            }
            "next_gaussian" | "reseed" => {
                let drawn = gaussians(seed, fields[1] == "reseed", fields.len() - 2);
                let expected: Vec<u64> = fields[2..].iter().map(|f| u64::from_str_radix(f, 16).unwrap()).collect();
                assert_eq!(drawn.len(), expected.len(), "{line}");
                for (d, e) in drawn.iter().zip(&expected) {
                    assert!(d.abs_diff(*e) <= 1, "{} {}: {d:x} against {e:x}", fields[0], fields[1]);
                }
                gaussian_lines += 1;
                continue;
            }
            method => (draw(seed, method, &fields[2..]), &fields[2..]),
        };
        assert_eq!(drawn, expected, "{} {}", fields[0], fields[1]);
        lines += 1;
    }
    // Ten seeds, each with five exact methods, ten bounds, six sizes and
    // two lines of Gaussians.
    assert_eq!((lines, gaussian_lines), (10 * (5 + 10 + 6), 10 * 2));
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
