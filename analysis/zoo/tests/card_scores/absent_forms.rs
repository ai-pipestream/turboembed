//! The many ways a card says that something is absent or planned, the honest
//! lines that share their words, and the card's own title.

use turbo_zoo::{ScorePartId, upsert_score_section};

use super::forgery::bare;

/// The points `card` earns by part, after checking that writing its score
/// into it changes neither the points nor, the second time, a byte.
fn earned(card: &str) -> [u8; 5] {
    let art = bare();
    let show = art.card_quality_score_with_card(card);
    let (_, written) = upsert_score_section(&art, card);
    assert_eq!(art.card_quality_score_with_card(&written).parts, show.parts, "scores otherwise:\n{written}");
    assert_eq!(upsert_score_section(&art, &written).1, written, "not idempotent:\n{card}");
    ScorePartId::ALL.map(|id| show.get(id).earned)
}

/// The points for `part` of a card with each of `texts` that differ from `want`.
fn others<'a>(part: usize, want: u8, head: &str, texts: &[&'a str]) -> Vec<(&'a str, u8)> {
    let points = texts.iter().map(|text| (*text, earned(&format!("# My Model\n\n{head}{text}\n"))[part]));
    points.filter(|&(_, points)| points != want).collect()
}

const METRICS: usize = 0;
const DATA: usize = 1;
const RECEIPTS: usize = 2;
const HARDWARE: usize = 3;
const REVISIONS: usize = 4;

#[test]
fn a_run_that_did_not_happen_earns_no_hardware_points() {
    let texts = [
        "Not yet run: p50 5 ms on CPU.",
        "p50 5 ms on CPU, run scheduled for next week.",
        "p50 5 ms on CPU (scheduled)",
        "p50 5 ms on CPU (in progress)",
        "p50 5 ms on CPU (to follow)",
        "p50 5 ms on CPU (coming later)",
        "p50 5 ms on CPU (forthcoming)",
        "p50 5 ms on CPU (TBA)",
        "p50 5 ms on CPU (WIP)",
        "p50 5 ms on CPU (placeholder)",
        "p50 5 ms on CPU (example only)",
        "p50 5 ms on CPU (made up)",
        "p50 5 ms on CPU (a prediction)",
        "p50 5 ms on CPU (theoretical)",
        "p50 5 ms on CPU (not started)",
        "p50 5 ms on CPU (not real)",
        "p50 5 ms on CPU (not performed)",
        "p50 5 ms on CPU (not carried out)",
        "p50 5 ms on CPU (not yet)",
        "p50 5 ms on CPU (hasn't happened)",
        "We intend to reach p50 5 ms on CPU.",
        "We are planning for 5 ms on CPU.",
        "p50 5 ms on CPU, future work.",
        "p50 5 ms on CPU is what we are aiming for.",
        "p50 5 ms on CPU is an objective.",
        "p50 5 ms on CPU is needed.",
        "A p50 of 5 ms on CPU was not reached.",
        "p50 5 ms on CPU: failed to run.",
        "p50 5 ms on CPU: the run was cancelled.",
        "p50 5 ms on CPU, skipped.",
        "Benchmarks to be added: p50 5 ms on CPU",
        "p50 of 5 ms on CPU (awaiting hardware)",
        "We expect p50 5 ms on CPU.",
        "p50 5 ms on CPU (hoped for)",
        "p50 5 ms on CPU will come later.",
        "Anticipated p50 on CPU: 5 ms",
        "Predicted p50 on CPU: 5 ms",
        "p50 5 ms on CPU (draft)",
        "p50 5 ms on CPU <!-- not yet run -->",
    ];
    assert_eq!(others(HARDWARE, 0, "", &texts), []);
}

#[test]
fn a_receipt_that_is_not_there_earns_nothing() {
    let texts = [
        "gate.json at commit deadbeef12 (example only).",
        "gate.json at commit deadbeef12 is withheld.",
        "gate.json at commit deadbeef12 is not here.",
        "gate.json at commit deadbeef12 has not been uploaded.",
        "gate.json at commit deadbeef12 was never committed.",
        "gate.json at commit deadbeef12 is not in the repo.",
        "gate.json at commit deadbeef12 is not part of the bundle.",
        "gate.json at commit deadbeef12 is not public.",
        "gate.json at commit deadbeef12 is private.",
        "gate.json at commit deadbeef12 is to follow.",
        "gate.json at commit deadbeef12 is coming.",
        "gate.json at commit deadbeef12 was left out.",
        "gate.json at commit deadbeef12 is omitted.",
        "gate.json at commit deadbeef12 was reverted.",
        "gate.json at commit deadbeef12 is internal.",
        "gate.json at commit deadbeef12 was purged.",
        "gate.json at commit deadbeef12 is unshipped.",
        "[gate](https://e.org/gate.json \"not shipped\") sha256 deadbeef12",
    ];
    assert_eq!(others(RECEIPTS, 0, "", &texts), []);
}

/// A line that only says `planned` or `not shipped` is about the text it
/// stands with.
#[test]
fn a_status_line_is_about_the_text_beside_it() {
    let runs = [
        "Planned, not yet run.\n\np50 5 ms on CPU.",
        "**Not yet run**\n\n- p50 5 ms on CPU\n- 1200 rows/s on CUDA",
        "Our numbers.\n\nThe following is planned:\n\n- p50 5 ms on CPU",
        "p50 5 ms on CPU\n\n(planned, not yet run)",
        "Status: planned\n\np50 5 ms on CPU",
        "> Planned, not yet run.\n\np50 5 ms on CPU.",
        "1. Planned:\n2. p50 5 ms on CPU",
        "Planned.\n\n| Device | p50 |\n| --- | --- |\n| CPU | 5 ms |",
        "| Device | p50 |\n| --- | --- |\n| CPU | 5 ms |\n\nNot yet run.",
        "## Hardware\n\nNot yet run.\n\n### CPU\n\np50 5 ms on CPU",
        "Hardware: none. The base model takes 5 ms on CPU.",
        "- Hardware: none\n- The base model takes 5 ms on CPU.",
        "No hardware records. The base model takes 5 ms on CPU.",
    ];
    assert_eq!(others(HARDWARE, 0, "", &runs), []);
    let receipts = [
        "Not shipped:\n\n- gate.json at commit deadbeef12",
        "gate.json at commit deadbeef12\n\nNot shipped.",
        "**Not shipped**\n\ngate.json at commit deadbeef12",
        "Receipts: none. The base model has gate.json at commit deadbeef12.",
    ];
    assert_eq!(others(RECEIPTS, 0, "", &receipts), []);
    assert_eq!(others(METRICS, 0, "", &["Planned:\n\n- CoNLL-2003 span_f1 0.91"]), []);

    // It reaches no further than that.
    let kept = [
        "Not yet run.\n\n1200 rows/s on CUDA\n\n## Speed\n\np50 5 ms on CPU",
        "p50 5 ms on CPU\n\n## Receipts\n\nNot shipped.",
        "Not yet reviewed.\n\n## Speed\n\np50 5 ms on CPU",
        "Receipts: none. p50 5 ms on CPU.",
        "## Next\n\nPlanned.\n\n## Speed\n\np50 5 ms on CPU",
        "## v0.2.0 (not yet tagged)\n\n### Added\n\n- p50 5 ms on CPU",
        "p50 5 ms on CPU\n\nThe following is planned:\n\n- p50 1 ms on CPU",
    ];
    assert_eq!(others(HARDWARE, 20, "", &kept), []);
}

/// `Hardware: none` names the evidence and nothing else. A sentence that needs
/// nothing, or finds nothing wanting, takes no number after it away.
#[test]
fn a_sentence_that_wants_nothing_is_not_none_at_all() {
    let wanting_nothing = [
        "No special hardware needed. p50 5 ms on CPU.",
        "No special hardware needed.\n\np50 5 ms on CPU.",
        "## Hardware\n\nNo special hardware is needed.\n\np50 5 ms on CPU.",
        "## Hardware\n\nNo hardware required.\n\np50 5 ms on CPU.",
        "## Hardware\n\nNo hardware limits.\n\np50 5 ms on CPU.",
        "## Hardware\n\nNo hardware accelerator.\n\np50 5 ms on CPU.",
        "## Hardware\n\nThere is no hardware dependency.\n\np50 5 ms on CPU.",
        "## Speed\n\nNo latency regressions were recorded. p50 5 ms on CPU.",
    ];
    assert_eq!(others(HARDWARE, 20, "", &wanting_nothing), []);
    let scores = [
        "## Evaluation\n\nNo evaluation caveats.\n\nCoNLL-2003 span_f1 0.91.",
        "## Evaluation\n\nNo benchmark tricks.\n\nCoNLL-2003 span_f1 0.91.",
    ];
    assert_eq!(others(METRICS, 25, "", &scores), []);
    let receipts = [
        "## Receipts\n\nNo receipt edits.\n\ngate.json at commit deadbeef12.",
        "## Receipts\n\nNo receipt was altered.\n\ngate.json at commit deadbeef12.",
    ];
    assert_eq!(others(RECEIPTS, 20, "", &receipts), []);

    // The evidence named alone is still none at all, also in the paragraph
    // of the number.
    let none = [
        "## Hardware\n\nHardware: N/A\n\np50 5 ms on CPU.",
        "No hardware records yet. p50 5 ms on CPU.",
        "There are no hardware numbers. p50 5 ms on CPU.",
        "No hardware number. p50 5 ms on CPU.",
        "No hardware figures. p50 5 ms on CPU.",
        "No hardware results so far. p50 5 ms on CPU.",
        "No hardware data at all. p50 5 ms on CPU.",
        "No evidence of hardware runs. p50 5 ms on CPU.",
        "No hardware is recorded. p50 5 ms on CPU.",
        "No hardware was tested. p50 5 ms on CPU.",
        "No hardware runs were recorded. p50 5 ms on CPU.",
        "Hardware records are none. p50 5 ms on CPU.",
        "No device measurements. p50 5 ms on CPU.",
        "Hardware results: n/a. p50 5 ms on CPU.",
    ];
    assert_eq!(others(HARDWARE, 0, "", &none), []);
    let none = [
        "## Evaluation\n\nEvaluation: none\n\nCoNLL-2003 span_f1 0.91.",
        "## Evaluation\n\nNo evaluation results.\n\nCoNLL-2003 span_f1 0.91.",
    ];
    assert_eq!(others(METRICS, 0, "", &none), []);
    let none = ["No evaluation receipts yet. The base model has gate.json at commit deadbeef12."];
    assert_eq!(others(RECEIPTS, 0, "", &none), []);
}

#[test]
fn a_revision_that_changed_nothing_earns_nothing() {
    let notes = [
        "- 2026-05-01: nothing was altered in this release.",
        "- v2: identical to v1, no differences.",
        "- v2 is not out.",
        "- 2026-05-01: unchanged from before.",
        "- 2026-05-01: placeholder entry.",
        "- v2 is scheduled for May.",
    ];
    assert_eq!(others(REVISIONS, 0, "## Revision Notes\n\n", &notes), []);
    let kept = ["- 2026-05-01: vocabulary unchanged, weights retrained.", "- v2: identical output, twice as fast."];
    assert_eq!(others(REVISIONS, 10, "## Revision Notes\n\n", &kept), []);
}

/// A word such as `not` or `expected` beside a measured number takes nothing
/// from it.
#[test]
fn a_measured_number_scores_beside_a_word_of_denial() {
    let runs = [
        "p50 1.8 ms on CPU, as expected.",
        "p50 1.8 ms on CPU, which should suit most uses.",
        "p50 1.8 ms on CPU with a timeout of 10 s.",
        "p50 1.8 ms on CPU, down from an estimated 3 ms.",
        "p50 1.8 ms on CPU without batching, measured 2026-05-01.",
        "Without quantization, the measured p50 on CPU is 1.8 ms.",
        "Measured on CPU, not CUDA: p50 1.8 ms.",
        "No run was slower than p50 1.8 ms on CPU.",
        "p50 1.8 ms on CPU. This is not a hardware limit.",
        "p50 1.8 ms on CPU. It does not change the output.",
        "p50 1.8 ms on CPU, 0 failed.",
        "p50 1.8 ms on CPU, tokenization excluded.",
        "For example, p50 1.8 ms on CPU.",
        "p50 1.8 ms on CPU, not measured on CUDA.",
        "None of the runs exceeded p50 1.8 ms on CPU.",
        "p50 1.8 ms on CPU without a GPU present.",
        "1200 rows/s on CUDA, not measured on CPU.",
        "The `fastest` row is left out: the load rose, and the CPU side took 5344 ms a pass (Metal 384.9 ms).",
        "Our target was 2 ms; the measured p50 on CPU is 1.8 ms.",
    ];
    assert_eq!(others(HARDWARE, 20, "", &runs), []);
    assert_eq!(
        others(
            METRICS,
            25,
            "",
            &[
                "CoNLL-2003 span_f1 0.91, above the target of 0.90",
                "On the test split that zero-gold / zero-predicted label contributes `F1 = 1.0` to the macro average.",
            ]
        ),
        []
    );
}

#[test]
fn a_caveat_counts_in_any_markup() {
    let data = "## Training Data\n\n- FineWeb-Edu under ODC-BY-1.0; ";
    let caveats = [
        "source is **_unconfirmed_**",
        "source is *un*_confirmed_",
        "source is <b>un</b>confirmed",
        "source&ensp;is&thinsp;unconfirmed",
        "source is un&shy;confirmed",
        "source is un&ZeroWidthSpace;confirmed",
        "source<br>is<br/>unconfirmed",
        "source is [unconfirmed]",
        "source is [unconfirmed][note]",
        "source is [unconfirmed](https://e.org/a_(b))",
        "it does [not](<https://e.org/a) b>) enumerate its corpora",
        "source is \u{ff55}nconfirmed",
        "source is \"unconfirmed\"",
        "source is <span title=\"a > b\">unconfirmed</span>",
        "source is ==unconfirmed==",
    ];
    assert_eq!(others(DATA, 18, data, &caveats), []);
    let none = ["its source is confirmed", "the source is known. Unconfirmed reports say more", "states its source"];
    assert_eq!(others(DATA, 25, data, &none), []);
}

/// The first heading of a card, at the top level, is its title, and what
/// stands under it is the card's.
#[test]
fn a_card_written_by_hand_keeps_a_title_that_names_a_score() {
    let rest = "The overview.\n\n## Training Data\n\nFineWeb-Edu under ODC-BY-1.0.\n\n## Use\n\nText.\n";
    for title in [
        "# Card Quality Score",
        "Card Quality Score\n==================",
        "# Zoo Card Quality Score",
        "# **Card Quality Score**",
        "---\nlicense: mit\n---\n\n# Card Quality Score",
        "\u{feff}# Card Quality Score",
    ] {
        let card = format!("{title}\n\n{rest}");
        assert_eq!(earned(&card)[DATA], 25, "{title}");
        let (_, written) = upsert_score_section(&bare(), &card);
        assert!(written.starts_with(&format!("{title}\n\nThe overview.\n\n")), "{written}");
        assert!(written.ends_with("## Use\n\nText.\n"), "{written}");
        // A score section below the title, and one under a later title, go.
        let (_, again) = upsert_score_section(&bare(), &format!("{written}\n# Card Quality Score\n\n**100/100**\n"));
        assert_eq!(again.trim_end(), written.trim_end());
    }
}

/// A number counts for the unit it stands with, not for one elsewhere in
/// the sentence.
#[test]
fn a_number_of_something_else_is_no_measurement() {
    let named = [
        "The p50 on a Xeon Gold 6338 CPU is in the paper.",
        "The p50 on a Core i9 13900K CPU is in the paper.",
        "The p50 on CPU is in the paper (May 2026).",
        "The p50 on CPU is in section 4 of the paper.",
        "See figure 3 for the p50 on CPU.",
        "The p99 on CUDA 12 is in the paper.",
        "Throughput in rows/s on CUDA is in appendix 2.",
    ];
    assert_eq!(others(HARDWARE, 0, "", &named), []);
    let measured = [
        "p50 1.8 ms on a Xeon Gold 6338 CPU.",
        "p50: 1.8 on CPU",
        "p50_ms=1.8 on CPU",
        "62818 docs/sec on CUDA",
        "On CPU the latency is 1.8ms.",
        "CPU latency (p50): 1.8 ms",
        "| Device | p50 |\n| --- | --- |\n| CPU | 1.8 ms |",
        "| Device | rows/s |\n| --- | --- |\n| CUDA | 1200 rows/s |",
    ];
    assert_eq!(others(HARDWARE, 20, "", &measured), []);
}

/// The unit of a table's numbers may stand in the header or the caption.
#[test]
fn a_table_gives_its_unit_once() {
    let table = |caption: &str, head: &str, cell: &str| {
        format!("{caption}\n\n| Bundle | {head} |\n| --- | --- |\n| tiny | {cell} |")
    };
    let measured = [
        table("Speed.", "CPU p50", "1.8"),
        table("Speed.", "CPU: min, mean, p50, p99", "1.2, 1.4, 1.3, 2.0"),
        table("Speed.", "CPU ms a pass", "**5344**"),
        table("Speed.", "CUDA rows/s", "1,200"),
        table("Runs on the x86_64 host. p50 in ms, 32 rows:", "turboembed", "1.8"),
        table("Runs on the x86_64 host, p50 in ms, 32 rows:", "turboembed", "1.8"),
    ];
    let measured: Vec<&str> = measured.iter().map(String::as_str).collect();
    assert_eq!(others(HARDWARE, 20, "", &measured), []);
    let named = [
        table("Speed.", "CPU p50", "TBD"),
        table("Speed.", "CPU p50", "see section 4"),
        table("Speed.", "Target CPU p50", "1.8"),
        table("Speed.", "Planned CPU p50", "1.8"),
        table("Speed.", "CPU p50 (not yet run)", "1.8"),
        table("Speed.", "CPU threads", "16"),
        table("Our target p50 in ms on CPU:", "turboembed", "1.8"),
        table("p50 in ms on CPU, not yet run:", "turboembed", "1.8"),
        table("Not yet run:", "CPU p50", "1.8"),
        table("The p50 on CPU is in the paper.", "turboembed", "1.8"),
    ];
    let named: Vec<&str> = named.iter().map(String::as_str).collect();
    assert_eq!(others(HARDWARE, 0, "", &named), []);
}

/// What a careful card says after its numbers takes none of them away.
#[test]
fn a_sentence_on_what_was_not_tested_keeps_the_numbers_before_it() {
    let metrics = [
        "CoNLL-2003 span_f1 0.91. It was not evaluated on OntoNotes.",
        "CoNLL-2003 span_f1 0.91. This model was not tested on noisy text.",
        "CoNLL-2003 span_f1 0.91 on unknown words too.",
        "CoNLL-2003 span_f1 0.91, up from 0.89 in the unreleased v1.",
    ];
    assert_eq!(others(METRICS, 25, "", &metrics), []);
    let hardware = [
        "p50 1.8 ms on CPU. Not tested on Windows.",
        "p50 1.8 ms on CPU. This was not run with batching.",
        "p50 1.8 ms on CPU with no GPU present.",
        "p50 1.8 ms on CPU without batching, results in benchmarks/records/bge.json.",
        "p50 1.8 ms on CPU, under our 5 ms budget.",
        "p50 1.8 ms on CPU, well within the 10 ms timeout.",
    ];
    assert_eq!(others(HARDWARE, 20, "", &hardware), []);
    let receipts = [
        "gate.json is at commit deadbeef12. It was never changed after the release.",
        "gate.json at commit deadbeef12 replaces the lost receipt.",
    ];
    assert_eq!(others(RECEIPTS, 20, "", &receipts), []);
    let notes = ["- 2026-05-01: fixes the pending-token bug."];
    assert_eq!(others(REVISIONS, 10, "## Revision Notes\n\n", &notes), []);
}

#[test]
fn more_text_about_something_absent_scores_nothing() {
    let hardware = [
        "p50 5 ms on CPU. This is not yet run.",
        "p50 5 ms on CPU; not measured.",
        "p50 5 ms on CPU. It will be run after the release.",
        "p50 5 ms on CPU. This was not run in this release.",
        "We expect 5 ms on CPU.",
        "We are aiming for 5 ms on CPU.",
        "We target 5 ms on CPU.",
        "Future: p50 5 ms on CPU.",
        "p50 5 ms on CPU is not real.",
        "p50 5 ms on CPU (in progress).",
    ];
    assert_eq!(others(HARDWARE, 0, "", &hardware), []);
    let receipts = [
        "gate.json at commit deadbeef12 is gone.",
        "gate.json at commit deadbeef12 is not there.",
        "gate.json (commit deadbeef12) was never uploaded.",
    ];
    assert_eq!(others(RECEIPTS, 0, "", &receipts), []);
    let metrics = [
        "We expect CoNLL-2003 span_f1 0.91.",
        "Predicted CoNLL-2003 span_f1 0.91.",
        "CoNLL-2003 span_f1 0.91 was never reached.",
    ];
    assert_eq!(others(METRICS, 0, "", &metrics), []);
    let notes = ["- There is no v2.", "- v2 never happened.", "- 2026-05-01: unchanged."];
    assert_eq!(others(REVISIONS, 0, "## Revision Notes\n\n", &notes), []);
}

/// Markup that never closes is read once, not once for each mark: a card
/// eight times as long takes nowhere near 64 times as long.
#[test]
fn markup_that_never_closes_is_read_in_linear_time() {
    let art = bare();
    let time = |unit: &str, bytes: usize| {
        let card = format!("# My Model\n\n{}\n", unit.repeat(bytes / unit.len()));
        let run = || {
            let start = std::time::Instant::now();
            art.card_quality_score_with_card(&card);
            start.elapsed()
        };
        (0..3).map(|_| run()).min().unwrap()
    };
    for unit in [
        "<!-- ",
        "& ",
        "<a ",
        "<a \"",
        "](",
        "]( ",
        "]((",
        "](<",
        "][ ",
        "](a \"",
        "<a \">\" ",
        "](\n",
        "not run on cuda, ",
        "- planned\n",
        "- not run\n\n",
        "5 ms expected 5 ",
    ] {
        let (short, long) = (time(unit, 4 << 10), time(unit, 32 << 10));
        assert!(long < short * 24 + std::time::Duration::from_millis(50), "{unit:?}: {short:?}, then {long:?}");
    }
}
