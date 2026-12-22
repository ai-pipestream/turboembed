//! GIS and QN training against pinned results.
//!
//! The files under `analysis/goldens/data/train/` hold events and the
//! training parameters of a run. This test indexes each file's events as
//! its parameters say, trains, and compares what training produced with
//! the line pinned for it in `tests/goldens/training.tsv`: whether the
//! run trains at all, how many iterations it runs, the sum of the
//! parameters after the first iteration, and a digest of every parameter
//! after every iteration.
//!
//! The pins are this crate's own results. The iteration layers the files
//! also hold are not read.
//!
//! The digest is compared where the pins were made, on x86-64 Linux with
//! glibc, whose `exp` and `ln` they depend on. Elsewhere the first
//! iteration's sum is compared to nine digits.
//!
//! After a change that is meant to change the results,
//! `cargo test -p turbo-train --test goldens -- --ignored` writes the
//! file again.

use std::path::{Path, PathBuf};

use turbo_goldens::escape::unescape;
use turbo_train::gis::{self, GisParams};
use turbo_train::monitor::{LogLikelihoodThresholdBreached, TrainingConfiguration};
use turbo_train::qn::{self, QnParams};
use turbo_train::{DataIndex, Event, IndexParams, JavaString, TrainingParameters};

/// What a run produced, as its line of the pins holds it.
#[derive(Debug, PartialEq)]
enum Outcome {
    /// The indexer or the trainer refused the events.
    Refused,
    Trained {
        iterations: usize,
        first_sum: f64,
        digest: u64,
    },
}

fn pins_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/goldens/training.tsv")
}

/// Every GIS and QN run, as `<run>/<set>/<name>` and its file, sorted.
fn runs() -> Vec<(String, PathBuf)> {
    let root = turbo_goldens::data_dir().join("train");
    let mut found = Vec::new();
    let sorted = |dir: &Path| {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
        entries.sort();
        entries
    };
    for run in sorted(&root) {
        for set in sorted(&run) {
            for file in sorted(&set) {
                let name = |p: &Path| p.file_name().unwrap().to_str().unwrap().to_owned();
                let stem = file.file_stem().unwrap().to_str().unwrap();
                found.push((format!("{}/{}/{stem}", name(&run), name(&set)), file.clone()));
            }
        }
    }
    found
}

/// A string of the events layer. A context can hold half of a surrogate
/// pair, which the file cannot, so the layer writes a backslash twice and
/// a lone surrogate as `\uXXXX`.
fn java_string(field: &str) -> JavaString {
    let mut units = Vec::with_capacity(field.len());
    let mut chars = field.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            units.extend_from_slice(c.encode_utf16(&mut [0; 2]));
            continue;
        }
        match chars.next() {
            Some('\\') => units.push(u16::from(b'\\')),
            Some('u') => {
                let hex: String = chars.by_ref().take(4).collect();
                units.push(u16::from_str_radix(&hex, 16).unwrap());
            }
            other => panic!("a backslash before {other:?} in {field:?}"),
        }
    }
    JavaString::from_utf16(&units)
}

/// The first eight bytes of the SHA-256 of the values, each as the eight
/// bytes of its bits, big endian.
fn digest(steps: &[Vec<f64>]) -> u64 {
    let bytes: Vec<u8> = steps.iter().flatten().flat_map(|v| v.to_bits().to_be_bytes()).collect();
    let hash = turbo_goldens::sha256(&bytes);
    u64::from_be_bytes(hash.0[..8].try_into().unwrap())
}

/// Trains the run of `path`; `None` when it is not a GIS or QN run. Of
/// the file it reads the `config` records and the rows of the
/// `turbo:events` layer.
fn train(path: &Path) -> Option<Outcome> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut params = TrainingParameters::new();
    let mut algorithm = None;
    let mut events = Vec::new();
    let mut in_events = false;
    let mut has_events = false;
    for line in text.lines() {
        let fields: Vec<String> = line.split('\t').map(|f| unescape(f).unwrap()).collect();
        match fields[0].as_str() {
            // `source` names the event stream the generator used.
            "config" if fields[1] == "Algorithm" => algorithm = Some(fields[2].clone()),
            "config" if fields[1] != "source" => params.put_str(&fields[1], &fields[2]),
            "layer" => {
                (in_events, has_events) = (fields[1] == "turbo:events", has_events || fields[1] == "turbo:events")
            }
            "end" => in_events = false,
            // A row of the events layer: outcome, context, values.
            _ if in_events => {
                let context = fields[1].split(' ').map(java_string).collect();
                let values = match fields[2].as_str() {
                    "" => None,
                    v => Some(v.split(' ').map(|x| x.parse().unwrap()).collect()),
                };
                events.push(Event::with_values(java_string(&fields[0]), context, values).unwrap());
            }
            _ => {}
        }
    }
    if let Some(algorithm) = &algorithm {
        params.put_str("Algorithm", algorithm);
    }
    let algorithm = algorithm.as_deref();
    if !has_events || !matches!(algorithm, None | Some("MAXENT") | Some("MAXENT_QN")) {
        return None;
    }
    let Ok(index) = DataIndex::index(&events, &IndexParams::from_training_parameters(&params).unwrap()) else {
        return Some(Outcome::Refused);
    };
    // One outcome: `AbstractEventTrainer.train` refuses the index.
    if index.outcome_labels().len() <= 1 {
        return Some(Outcome::Refused);
    }
    // Per iteration: the parameters, and for QN the objective's value too.
    let mut steps: Vec<Vec<f64>> = Vec::new();
    let trained = if algorithm == Some("MAXENT_QN") {
        let qn = QnParams::from_training_parameters(&params).unwrap();
        qn::train_model(&index, &qn, &mut |iteration, point| {
            let mut step = point.to_vec();
            step.push(iteration.value);
            steps.push(step);
        })
        .is_ok()
    } else {
        let gis = GisParams::from_training_parameters(&params).unwrap();
        let stop = LogLikelihoodThresholdBreached::from_parameters(&params).unwrap();
        let mut config = TrainingConfiguration::default();
        gis::train_model(&index, &gis, &mut config, &stop, &mut |_, p| steps.push(p.to_vec())).is_ok()
    };
    if !trained {
        return Some(Outcome::Refused);
    }
    let first_sum = steps.first().map_or(0.0, |step| step.iter().sum());
    Some(Outcome::Trained { iterations: steps.len(), first_sum, digest: digest(&steps) })
}

fn line(run: &str, outcome: &Outcome) -> String {
    match outcome {
        Outcome::Refused => format!("{run}\trefused"),
        Outcome::Trained { iterations, first_sum, digest } => {
            format!("{run}\t{iterations}\t{:016x}\t{digest:016x}", first_sum.to_bits())
        }
    }
}

fn parse(fields: &[&str]) -> Outcome {
    match fields {
        ["refused"] => Outcome::Refused,
        [iterations, first_sum, digest] => Outcome::Trained {
            iterations: iterations.parse().unwrap(),
            first_sum: f64::from_bits(u64::from_str_radix(first_sum, 16).unwrap()),
            digest: u64::from_str_radix(digest, 16).unwrap(),
        },
        other => panic!("a pin of {} fields", other.len()),
    }
}

#[test]
fn training_produces_the_pinned_results() {
    let pins = std::fs::read_to_string(pins_path()).unwrap();
    let mut pins = pins.lines();
    let exact = cfg!(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"));
    let mut trained = 0;
    for (run, path) in runs() {
        let Some(outcome) = train(&path) else { continue };
        let pin = pins.next().unwrap_or_else(|| panic!("no pin for {run}"));
        let fields: Vec<&str> = pin.split('\t').collect();
        assert_eq!(fields[0], run, "the pins are in the order of the runs");
        let pinned = parse(&fields[1..]);
        if exact {
            assert_eq!(outcome, pinned, "{run}: now {}", line(&run, &outcome));
        } else {
            match (&outcome, &pinned) {
                (Outcome::Trained { first_sum, .. }, Outcome::Trained { first_sum: pinned, .. }) => {
                    assert!((first_sum - pinned).abs() <= 1e-9 * pinned.abs().max(1.0), "{run}: {first_sum} {pinned}");
                }
                _ => assert_eq!(outcome, pinned, "{run}"),
            }
        }
        trained += usize::from(matches!(outcome, Outcome::Trained { .. }));
    }
    assert_eq!(pins.next(), None, "a pin without a run");
    assert!(trained > 300, "{trained}");
}

/// Writes the pins from what training produces now.
#[test]
#[ignore = "writes tests/goldens/training.tsv"]
fn write_the_pins() {
    let mut text = String::new();
    for (run, path) in runs() {
        if let Some(outcome) = train(&path) {
            text.push_str(&line(&run, &outcome));
            text.push('\n');
        }
    }
    std::fs::write(pins_path(), text).unwrap();
}
