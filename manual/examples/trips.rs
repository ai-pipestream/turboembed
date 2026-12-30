//! The run block `trips` as a program: one sentence through
//! `ModelInfer` on several served names, a number of rounds in which
//! every name has its turn. It prints the median, the shortest and the
//! longest round trip of each, how often it was back before the first
//! one, and whether a tossed coin could have done the same. These are
//! round trips, from this program to the server and back. How fast the
//! model itself is, `turbo-bench` measures.

use turbo_client::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_manual_examples::book::{one_line, table};
use turbo_manual_examples::copies::{Served, copies, described, texts_request, timed, trip_of};
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 4] = ["device", "models", "rounds", "text"];

/// How many rounds there are when the block does not say, and at most.
pub const ROUNDS: u32 = 20;
pub const MOST_ROUNDS: u32 = 40;

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    // A setting the block does not have is a slip of the hand, not a
    // run without it.
    settings.only(&SETTINGS)?;
    let text = one_line(settings.one("text").ok_or("there is no sentence: give --text 'sentence'")?);
    let rounds = settings.whole("rounds", "how often each copy is called")?.unwrap_or(ROUNDS);
    if rounds > MOST_ROUNDS {
        return Err(format!("--rounds is {rounds}, and a run has at most {MOST_ROUNDS}").into());
    }
    let copies = copies(settings).await?;

    let mut client = GrpcInferenceServiceClient::connect(settings.server()).await?;
    let mut ms = vec![Vec::new(); copies.len()];
    // Round 0 isn't counted: a first call may have to wake a device up.
    for round in 0..=rounds as usize {
        for copy in turns(round, copies.len()) {
            let request = texts_request(&copies[copy].name, &[&text]);
            let send = async || client.model_infer(request.clone()).await.map(|answer| answer.into_inner());
            let (_, took) = timed(send).await?;
            if round > 0 {
                ms[copy].push(took);
            }
        }
    }
    Ok(format!("{}\n{}", described(&copies), report(&copies, &ms)))
}

/// The copies in the order in which a round calls them. Every round
/// starts with the next one, so that none is always first.
pub fn turns(round: usize, copies: usize) -> impl Iterator<Item = usize> {
    (0..copies).map(move |turn| (round + turn) % copies)
}

/// A row for each copy, and a line for each copy after the first that
/// says whether its round trips tell it apart from that one.
pub fn report(copies: &[Served], ms: &[Vec<f64>]) -> String {
    let rounds = ms[0].len();
    let before = format!("back before {}", copies[0].name);
    let row = |(i, copy): (usize, &Served)| {
        let shortest = ms[i].iter().copied().fold(f64::INFINITY, f64::min);
        let longest = ms[i].iter().copied().fold(0.0, f64::max);
        let often = if i == 0 { String::new() } else { format!("{} of {rounds}", won(&ms[0], &ms[i]).0) };
        vec![copy.name.clone(), trip_of(median(&ms[i])), trip_of(shortest), trip_of(longest), often]
    };
    let rows: Vec<Vec<String>> = copies.iter().enumerate().map(row).collect();
    let mut out = format!("{rounds} rounds, one call to each copy in a round\n");
    out.push_str(&table(&["copy", "median", "shortest", "longest", &before], &rows, 0));
    for i in 1..copies.len() {
        out.push_str(&format!("\n{}\n", verdict(&copies[0].name, &copies[i].name, &ms[0], &ms[i])));
    }
    out
}

/// The middle of `ms`: half of them are below it and half above.
pub fn median(ms: &[f64]) -> f64 {
    let mut sorted = ms.to_vec();
    sorted.sort_by(f64::total_cmp);
    let half = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) { f64::midpoint(sorted[half - 1], sorted[half]) } else { sorted[half] }
}

/// In how many rounds the copy was back before the first one, and in how many after it.
pub fn won(first: &[f64], copy: &[f64]) -> (usize, usize) {
    let rounds = || first.iter().zip(copy);
    (rounds().filter(|(a, b)| b < a).count(), rounds().filter(|(a, b)| b > a).count())
}

/// How likely a coin tossed `n` times is as one-sided as `k` heads, or
/// more so, on either side. Statistics calls it the sign test.
pub fn chance(n: usize, k: usize) -> f64 {
    let (mut ways, mut sum) = (1.0, 0.0);
    for i in 0..=k.min(n - k) {
        sum += ways;
        ways = ways * (n - i) as f64 / (i + 1) as f64;
    }
    (2.0 * sum / 2f64.powi(n as i32)).min(1.0)
}

/// Whether the round trips tell a copy apart from the first one.
pub fn verdict(first: &str, copy: &str, first_ms: &[f64], ms: &[f64]) -> String {
    let (before, after) = won(first_ms, ms);
    let rounds = ms.len();
    let same = rounds - before - after;
    if same == rounds {
        return format!(
            "{copy} and {first} took the same time in all {rounds} rounds, as far as this program's clock can tell. No round had a winner."
        );
    }
    // One try of twenty is the usual bar.
    let sure = chance(before + after, before) <= 0.05;
    let (often, side) = if sure && after > before { (after, "after") } else { (before, "before") };
    let of = if often == rounds { format!("all {rounds} rounds") } else { format!("{often} of {rounds} rounds") };
    let ties = if same > 0 {
        let decisive = before + after;
        let unit = if decisive == 1 { "round" } else { "rounds" };
        format!(", and in {same} they took the same time. The sign test counts {decisive} {unit}")
    } else {
        String::new()
    };
    let coin = if sure {
        "A tossed coin hardly ever does that."
    } else {
        "A tossed coin can do that too, so these round trips don't tell the two copies apart."
    };
    format!("{copy} was back {side} {first} in {of}{ties}. {coin}")
}
