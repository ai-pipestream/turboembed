//! Where the time of a call goes on a device, and how much memory the
//! process takes.
//!
//! usage: device_timing <bundle> <device> <max_seq> <rounds>
//!
//! <device> is cpu, a backend name or a device index; <max_seq> 0 takes the
//! bundle's. For one sentence, eight in one call and a long document it
//! prints a call's wall time and the CPU time all threads of the process
//! spend in it. That CPU time is the host's work: the tokenizer, the table
//! lookups, the runtime, the classifier. With a device, the rest of the wall
//! time is the wait for it. The resident memory comes last. The CPU time and
//! the memory are Linux's, from /proc.

use std::error::Error;
use std::path::Path;
use std::time::Instant;

use turbo_analysis::Annotator;
use turbo_analysis_embed::{Device, EncoderOptions};
use turbo_namefind_dl::{NameFinderDl, NameFinderDlOptions};

const USAGE: &str = "usage: device_timing <bundle> <device> <max_seq> <rounds>";

const SENTENCE: &str =
    "Angela Merkel met Emmanuel Macron and Kristalina Georgieva in Paris to discuss the European Union budget.";

/// The CPU time of the process so far in ms, from the user and system time
/// of /proc/self/stat, which count hundredths of a second.
fn cpu_ms() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let mut fields = stat.rsplit_once(')')?.1.split_whitespace().skip(11).map(|f| f.parse::<f64>().ok());
    Some((fields.next()?? + fields.next()??) * 10.0)
}

/// The most memory the process has had resident, and what is resident now
/// of its own and of files, the bundle's among them.
fn memory() -> Option<String> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = |key: &str| status.lines().find_map(|l| l.strip_prefix(key)).map(str::trim);
    Some(format!("peak {}, now {} its own and {} of files", line("VmHWM:")?, line("RssAnon:")?, line("RssFile:")?))
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [bundle, device, max_seq, rounds] = args.as_slice() else { return Err(USAGE.into()) };
    let device = match (device.as_str(), device.parse()) {
        ("cpu", _) => Device::Cpu,
        (_, Ok(index)) => Device::Index(index),
        (backend, _) => Device::Backend(backend.into()),
    };
    let rounds: usize = rounds.parse()?;
    if rounds == 0 {
        return Err(USAGE.into());
    }
    let encoder = EncoderOptions { device, max_seq: max_seq.parse()?, ..Default::default() };
    let options = NameFinderDlOptions { encoder, ..Default::default() };
    let finder = NameFinderDl::open(Path::new(bundle), &options).map_err(|e| e.to_string())?;
    println!("{:?}, {rounds} rounds", finder.execution());
    let document = [SENTENCE; 40].join(" ");
    let calls =
        [("one sentence", vec![SENTENCE]), ("8 sentences", vec![SENTENCE; 8]), ("40 as one text", vec![&document])];
    for (name, texts) in calls {
        let inputs: Vec<_> = texts.iter().map(|t| (*t, vec![(0, t.len())])).collect();
        finder.find(&inputs)?;
        let before = cpu_ms();
        let mut wall = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let start = Instant::now();
            finder.find(&inputs)?;
            wall.push(start.elapsed().as_secs_f64() * 1e3);
        }
        let host = cpu_ms().zip(before).map_or(f64::NAN, |(now, before)| (now - before) / rounds as f64);
        wall.sort_by(f64::total_cmp);
        let (p50, p95) = (wall[rounds / 2], wall[(rounds * 95 / 100).min(rounds - 1)]);
        println!("{name}: wall p50 {p50:.2} ms, p95 {p95:.2} ms; CPU time {host:.2} ms");
    }
    println!("resident memory: {}", memory().unwrap_or_else(|| "not read".into()));
    Ok(())
}
