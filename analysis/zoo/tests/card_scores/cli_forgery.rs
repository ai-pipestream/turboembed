//! The forged markers of the third adversarial review, through
//! `turbo-zoo show --card` and `turbo-zoo card --card`.

use std::fs;

use turbo_zoo::{Index, SCORE_MARKER_END};

use super::cli::{text, zoo};
use super::forgery::{CAVEAT, INDEX_END, INDEX_START, YAML_LIKE, bare, caveat_head};
use super::scratch;

/// Each card with the artifact it is shown for and the score it must get.
fn cases() -> Vec<(&'static str, String, u8)> {
    let data = "## Training Data\n\n- Web text under CC-BY-4.0\n";
    vec![
        ("caveat-head", format!("{data}{CAVEAT}"), 18),
        ("caveat-head", format!("{data}{INDEX_START}\n{CAVEAT}{INDEX_END}\n"), 18),
        ("caveat-head", format!("{data}{INDEX_START}\n{CAVEAT}"), 18),
        ("bare-model", format!("{data}{INDEX_START}\n{CAVEAT}{INDEX_END}\n"), 18),
        (
            "bare-model",
            "## Training Data\n\n| Dataset | Licence | Disclosure |\n|---|---|---|\n| Web text | CC-BY-4.0 | Upstream card \
             does not enumerate pretraining corpora; source is unconfirmed |\n"
                .into(),
            18,
        ),
        ("bare-model", format!("{SCORE_MARKER_END}{YAML_LIKE}"), 10),
        ("bare-model", format!("{SCORE_MARKER_END}\n{YAML_LIKE}"), 10),
        ("caveat-head", format!("{data}{SCORE_MARKER_END}```\n{CAVEAT}"), 18),
        ("bare-model", format!("{SCORE_MARKER_END}{data}"), 10),
    ]
}

#[test]
fn cli_forged_markers_raise_neither_show_nor_card() {
    let home = scratch("cli-forgery");
    let index = home.join("forgery-zoo.json");
    fs::write(&index, Index::to_canonical_json(&[caveat_head(), bare()])).unwrap();
    let index = index.to_str().unwrap();
    for (n, (id, card, want)) in cases().into_iter().enumerate() {
        let path = home.join(format!("forged-{n}.md"));
        fs::write(&path, &card).unwrap();
        let path = path.to_str().unwrap();

        let shown = text(&zoo(&home, &["--index", index, "show", id, "--card", path]).stdout);
        assert!(shown.contains(&format!("quality score: {want}/100 (source: index+card)\n")), "{card}\n{shown}");
        let written = text(&zoo(&home, &["--index", index, "card", id, "--card", path]).stdout);
        assert!(written.contains(&format!("**{want}/100**")), "{card}\n{written}");

        fs::write(path, &written).unwrap();
        let again = text(&zoo(&home, &["--index", index, "card", id, "--card", path]).stdout);
        assert_eq!(again, written, "card --card is not idempotent for:\n{card}");
        let shown_again = text(&zoo(&home, &["--index", index, "show", id, "--card", path]).stdout);
        assert!(shown_again.contains(&format!("quality score: {want}/100 (source: index+card)\n")), "{written}");
    }
}
