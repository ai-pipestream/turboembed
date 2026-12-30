//! Actual CLI refusals and records across Cargo profile configurations.
mod common;

use std::process::Command;

#[test]
fn cargo_build_settings_are_embedded_separately_from_assertions() {
    let profile = env!("TURBO_BENCH_CARGO_PROFILE");
    let level = env!("TURBO_BENCH_CARGO_OPT_LEVEL");
    assert!(matches!(profile, "debug" | "release"), "{profile}");
    assert!(matches!(level, "0" | "1" | "2" | "3" | "s" | "z"), "{level}");
}

#[test]
fn an_opt_level_zero_cli_refuses_before_any_measurement_or_output() {
    // This test is also run with assertions disabled and with a release
    // profile overridden to opt-level 0. The assertion cfg is irrelevant.
    if env!("TURBO_BENCH_CARGO_OPT_LEVEL") != "0" {
        return;
    }
    let root = common::scratch("throughput-opt-zero");
    for (mode, enabled) in [
        ("grammar", cfg!(feature = "grammar")),
        ("lattice", cfg!(feature = "lattice")),
        ("serving", cfg!(feature = "serving")),
    ] {
        let out = root.join(mode);
        let result = Command::new(env!("CARGO_BIN_EXE_turbo-bench"))
            .args([mode, "--rounds", "1", "--out"])
            .arg(&out)
            .output()
            .unwrap();
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success(), "{mode}: unexpectedly succeeded");
        if enabled {
            assert!(error.contains("opt-level=0"), "{mode}: {error}");
        } else {
            assert!(error.contains(&format!("without the {mode} feature")), "{error}");
        }
        assert!(!out.exists(), "{mode}: created output before refusal");
    }
}

#[test]
fn optimized_modes_reach_argument_validation_even_with_assertions_enabled() {
    if env!("TURBO_BENCH_CARGO_OPT_LEVEL") == "0" {
        return;
    }
    for (mode, enabled) in [("grammar", cfg!(feature = "grammar")), ("lattice", cfg!(feature = "lattice"))] {
        if !enabled {
            continue;
        }
        let result = Command::new(env!("CARGO_BIN_EXE_turbo-bench")).args([mode, "--rounds", "0"]).output().unwrap();
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success());
        assert!(error.contains("--rounds 0: nothing would be timed"), "{mode}: {error}");
    }
}

#[cfg(feature = "grammar")]
#[test]
fn an_optimized_clean_pushed_cli_records_real_settings_and_grammar_counts() {
    use turbo_bench::throughput::{CargoBuild, ThroughputRecord, check};

    if CargoBuild::current().opt_level == "0" {
        return;
    }
    let repo = common::workspace().canonicalize().unwrap();
    let ready = turbo_bench::git::provenance(&repo)
        .and_then(|p| turbo_bench::check_build(&p.commit, turbo_bench::BUILD_COMMIT, turbo_bench::BUILD_CHANGES));
    if let Err(why) = ready {
        assert_ne!(std::env::var("TURBO_BENCH_REQUIRE_THROUGHPUT").as_deref(), Ok("1"), "{why}");
        eprintln!("cannot record from this tree: {why}");
        return;
    }
    let root = common::scratch("throughput-optimized-grammar");
    let out = root.join("records");
    let result = Command::new(env!("CARGO_BIN_EXE_turbo-bench"))
        .args(["grammar", "--rounds", "1", "--repo"])
        .arg(&repo)
        .arg("--out")
        .arg(&out)
        .output()
        .unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let paths = std::fs::read_dir(&out).unwrap().map(|p| p.unwrap().path()).collect::<Vec<_>>();
    assert_eq!(paths.len(), 1);
    let r: ThroughputRecord = serde_json::from_slice(&std::fs::read(&paths[0]).unwrap()).unwrap();
    check(&r).unwrap();
    assert_eq!(r.library.commit, turbo_bench::BUILD_COMMIT);
    assert_eq!(r.cargo_build, Some(CargoBuild::current()));
    assert_eq!(r.command, "turbo-bench grammar --rounds 1 --repo <repo> --out <dir>");
    assert_eq!((r.text.bytes, r.text.chars), GRAMMAR_TEXT);
    assert_eq!(r.runs.iter().map(|r| r.units).collect::<Vec<_>>(), GRAMMAR_UNITS);
    assert!(r.runs.iter().all(|r| r.seconds > 0.0 && r.seconds.is_finite()));
}

/// Find, lex, parse, parse-units and time mentions over seven repeats
/// of the number, quantity, money and temporal inputs. Each repeat
/// includes two reference-date mentions in `relative-count-zero.txt`:
/// `0 days ago` and `in 0 years`. Find and parse-units went from 11137
/// and 46382 when the English unit grammar learned the default unit
/// set's time, frequency, power and energy symbols and `mi` (#4119):
/// each repeat reads 16 more quantities, such as `3 GHz`, `5 kW`,
/// `500 ms` and `26.2 mi`. Parse-units went from 46718 to 46858 when a
/// dash glued to an amount became its sign (#4308): each repeat holds 20
/// more nodes for the amounts in a unit or currency right after one, such
/// as `-$5`, `-3 million euros` and `-5 kg`. Find-times went from 1365 to 1372
/// when a timestamp took a lowercase `t` (#3985): each repeat reads the two
/// timestamps of `iso-timestamp-lowercase.txt` where it read one clock range.
/// Parsing now builds 36 fewer exponent sign nodes per repeat in both
/// grammars (#5122). A sign run only needs the suffixes glued to a numeral.
/// That change did not affect other nodes or the selected mentions.
/// The four A$ prices per repeat add 17 en-units nodes for regional
/// signs, currencies, amounts and multipliers (#5125). The range
/// guard removes two false hundredths nodes per repeat. In
/// `$10 10-20` and `$60 and 10-20 dollars` the selected prices now
/// end at $10 and $60. The 10 that opens each range is no longer
/// counted as cents. The percent guard removes one more per repeat:
/// the $50 at the end of near-multi-character-symbols.txt took
/// the 5 from near-percent.txt as cents (46725 - 3 * 7 = 46704).
/// Keeping money in its paragraph adds one mention per repeat.
/// The end of notation-eu-decimal-comma.txt and the start of
/// notation-eu.txt yield `1.250,5 CHF` and `1.234,56 EUR` separately
/// where `CHF` used to take the next paragraph's number (11249 + 7).
/// The chart still contains the same nodes.
#[cfg(feature = "grammar")]
const GRAMMAR_UNITS: [u64; 5] = [11256, 31283, 32459, 46704, 1372];

/// The bytes and chars of that text.
#[cfg(feature = "grammar")]
const GRAMMAR_TEXT: (u64, u64) = (106722, 100590);

/// The same counts from the grammar itself, on any tree, so a grammar
/// change that moves them fails in its own pull request. The CLI test
/// above only runs on a clean pushed tree.
#[cfg(feature = "grammar")]
#[test]
fn the_grammar_counts_hold_on_any_tree() {
    use turbo_analysis::{Layer, ViewId};
    use turbo_analysis_layers::DateTime;
    use turbo_grammar::engine::Lexed;
    use turbo_grammar::{ENGLISH, ENGLISH_UNITS, Grammar, GrammarAnnotator, Parser, TimeAnnotator};

    let mut one = String::new();
    for set in ["num", "quantity", "money", "temporal"] {
        let dir = common::workspace().join("analysis/goldens/data/inputs").join(set);
        let mut names = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect::<Vec<_>>();
        names.retain(|p| p.extension().is_some_and(|x| x == "txt"));
        names.sort();
        for p in &names {
            one.push_str(&std::fs::read_to_string(p).unwrap());
            one.push('\n');
        }
    }
    let mut text = String::new();
    while text.len() < 100 * 1024 {
        text.push_str(&one);
    }
    assert_eq!((text.len() as u64, text.chars().count() as u64), GRAMMAR_TEXT);

    let found = GrammarAnnotator::english().find(&text, ViewId::SOURCE);
    let find =
        found.numbers.len() + found.percents.len() + found.ordinals.len() + found.quantities.len() + found.money.len();
    let mut lexed = Lexed::default();
    lexed.lex(&text, &ENGLISH.style());
    let mut parser = Parser::new(&ENGLISH);
    parser.parse(&text);
    let mut units = Parser::new(&ENGLISH_UNITS);
    units.parse(&text);
    let times = TimeAnnotator::english().find(&text, ViewId::SOURCE, DateTime::parse("2016-11-07T00:00:00"));
    let counts = [find, lexed.len(), parser.chart().nodes.len(), units.chart().nodes.len(), times.len()];
    assert_eq!(counts.map(|n| n as u64), GRAMMAR_UNITS);
}
