//! Release timing of the noise scorer: milliseconds for 100 passes and
//! MiB/s, on English prose with some noise and on prose in Russian, Greek,
//! Polish and Japanese with some noise.
use std::{hint::black_box, time::Instant};
use turbo_normalize::NoiseScorer;

fn time(name: &str, text: &str) {
    let scorer = NoiseScorer::new();
    let start = Instant::now();
    for _ in 0..100 {
        black_box(scorer.score(black_box(text), &[]).unwrap());
    }
    let seconds = start.elapsed().as_secs_f64();
    let mib = text.len() as f64 * 100.0 / (1024.0 * 1024.0);
    println!("{name} {:.3} ms {:.1} MiB/s", seconds * 1e3, mib / seconds);
}

fn main() {
    let english = [
        "The quick brown fox jumps over the lazy dog (twelfth night) in",
        "AbstractSingletonProxyFactoryBean, c0mput3r and zxkcvbnmsdfg.\n",
    ];
    // Moscow and Kyiv, Greek texts, happiness, Tokyo in 2023, Cyrillic
    // consonants, and Moscow with a Latin o and a.
    let other = [
        "\u{41C}\u{43E}\u{441}\u{43A}\u{432}\u{430} \u{438} \u{41A}\u{438}\u{457}\u{432},",
        "\u{395}\u{3BB}\u{3BB}\u{3B7}\u{3BD}\u{3B9}\u{3BA}\u{3AC} \u{3BA}\u{3B5}\u{3AF}\u{3BC}\u{3B5}\u{3BD}\u{3B1},",
        "szcz\u{119}\u{15B}cie, \u{6771}\u{4EAC}\u{90FD}\u{3067}2023\u{5E74},",
        "\u{436}\u{445}\u{43A}\u{432}\u{431}\u{43D}\u{43C}\u{441}\u{434}\u{444}\u{433}",
        "\u{41C}o\u{441}\u{43A}\u{432}a.\n",
    ];
    time("english", &english.join(" ").repeat(2048));
    time("other-scripts", &other.join(" ").repeat(2048));
}
