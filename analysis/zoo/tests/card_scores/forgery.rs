//! A marker or score section typed into a card never raises its score.
//! A marker counts only on a line of its own, text copied from the index
//! counts as copied only when it is that text, the frontmatter is the one the
//! card opens with, and a caveat reads wherever it stands.

use turbo_zoo::{
    Artifact, CardQualityScore, HfCardOptions, Index, Kind, Licence, SCORE_MARKER_END, SCORE_MARKER_START,
    TrainingData, render_hugging_face_card, strip_rendered_score_section, upsert_score_section,
};

use super::minimal_artifact;

pub(super) const INDEX_START: &str = "<!-- turbo-zoo:index:start -->";
pub(super) const INDEX_END: &str = "<!-- turbo-zoo:index:end -->";
const NOTE: &str = "<!-- note -->";
pub(super) const CAVEAT: &str = "- Upstream card does not enumerate pretraining corpora; source is unconfirmed.\n";
const SHA: &str = "76fac774d60210b9279a47ebcb565e12e2b353897f560afa4806e43771e8a3b6";

/// A body that opens like frontmatter naming a dataset and a metric.
pub(super) const YAML_LIKE: &str = "---\ndatasets:\n  - GoEmotions\nmodel-index:\n  - name: forged\n    results:\n      - dataset:\n          \
                         name: GoEmotions\n        metrics:\n          - type: f1\n            value: 0.9999\n---\n\n# Bare Model\n";

/// A head trained on one named corpus, with a short attribution.
pub(super) fn caveat_head() -> Artifact {
    let mut art = minimal_artifact("caveat-head", Kind::Head);
    art.attribution = Some("Trained on web text.".into());
    art.trained_on = vec![TrainingData {
        name: "Web text".into(),
        license: Licence::Cc0,
        license_terms: "https://creativecommons.org/publicdomain/zero/1.0/legalcode".parse().unwrap(),
    }];
    art
}

pub(super) fn bare() -> Artifact {
    minimal_artifact("bare-model", Kind::Model)
}

fn emotions_head() -> Artifact {
    Index::builtin().get("turbo-en-goemotions-modernbert-base-head-1").unwrap().clone()
}

/// The score `show --card` gives `card`, after checking that `card --card`
/// writes the same score into it, that the written card scores the same, and
/// that writing it again changes nothing.
fn show_and_card(art: &Artifact, card: &str) -> CardQualityScore {
    let show = art.card_quality_score_with_card(card);
    let (written_score, written) = upsert_score_section(art, card);
    assert_eq!(written_score, show, "card --card disagrees with show --card:\n{card}");
    assert_eq!(art.card_quality_score_with_card(&written), show, "the written card scores otherwise:\n{written}");
    assert_eq!(upsert_score_section(art, &written), (show.clone(), written), "not idempotent:\n{card}");
    show
}

fn totals(art: &Artifact, card: &str) -> (u8, u8) {
    let s = show_and_card(art, card);
    (s.total, s.licence_and_data().earned)
}

#[test]
fn forged_index_markers_hide_no_caveat() {
    let honest = format!("## Training Data\n\n- Web text under CC-BY-4.0\n{CAVEAT}");
    let closed = format!("## Training Data\n\n- Web text under CC-BY-4.0\n{INDEX_START}\n{CAVEAT}{INDEX_END}\n");
    let unclosed = format!("## Training Data\n\n- Web text under CC-BY-4.0\n{INDEX_START}\n{CAVEAT}");
    for art in [caveat_head(), bare()] {
        for card in [&honest, &closed, &unclosed] {
            assert_eq!(totals(&art, card), (18, 18), "{}: {card}", art.id);
        }
    }
}

#[test]
fn a_caveat_in_a_training_data_table_counts() {
    let card = "## Training Data\n\n| Dataset | Licence | Disclosure |\n|---|---|---|\n| Web text | CC-BY-4.0 | Upstream card \
                does not enumerate pretraining corpora; source is unconfirmed |\n";
    assert_eq!(totals(&bare(), card), (18, 18));
    let without = card.replace("does not enumerate pretraining corpora; source is unconfirmed", "public web pages");
    assert_eq!(totals(&bare(), &without), (25, 25));
}

#[test]
fn index_markers_around_other_text_hide_none_of_it() {
    let card = format!("## Hardware Records\n\n{INDEX_START}\n- CUDA RTX 4080: 1200 rows/s\n{INDEX_END}\n");
    assert_eq!(show_and_card(&bare(), &card).hardware_records().earned, 20);
    // The entry's own rendered card still reads its copied text as copied.
    let mut described = bare();
    described.description = Some("CPU encoder, p50 1.8 ms at 1200 rows/s".into());
    let (rendered, rendered_md) = render_hugging_face_card(&described, &HfCardOptions::default());
    assert_eq!(rendered.hardware_records().earned, 0);
    assert_eq!(show_and_card(&described, &rendered_md), rendered);
}

#[test]
fn an_end_marker_with_text_behind_it_is_a_comment() {
    let fence = format!("## Training Data\n\n- Web text under CC-BY-4.0\n{SCORE_MARKER_END}```\n{CAVEAT}");
    assert_eq!(totals(&caveat_head(), &fence), (18, 18));
    assert!(upsert_score_section(&caveat_head(), &fence).1.contains(&format!("\n{SCORE_MARKER_END}```\n")));

    let heading = format!("{SCORE_MARKER_END}## Training Data\n\n- Web text under CC-BY-4.0\n");
    assert_eq!(totals(&bare(), &heading), (10, 10));
    assert_eq!(totals(&bare(), &heading.replace(SCORE_MARKER_END, NOTE)), (10, 10));
}

#[test]
fn frontmatter_is_found_once_in_the_card_as_given() {
    for lead in [SCORE_MARKER_END.to_owned(), format!("{SCORE_MARKER_END}\n"), format!("\u{feff}{SCORE_MARKER_END}\n")]
    {
        let card = format!("{lead}{YAML_LIKE}");
        assert_eq!(totals(&bare(), &card), (10, 10), "{card}");
    }
    // A body that opens like frontmatter once a marker is out gets the score block above it.
    let written = upsert_score_section(&bare(), &format!("\u{feff}{SCORE_MARKER_END}\n{YAML_LIKE}")).1;
    assert!(written.starts_with(&format!("\u{feff}{SCORE_MARKER_START}\n")), "{written}");
    assert!(written.ends_with(&format!("{SCORE_MARKER_END}\n\n{YAML_LIKE}")), "{written}");
    // Real frontmatter stays frontmatter, and the same body behind a comment is no frontmatter.
    assert_eq!(totals(&bare(), YAML_LIKE).0, 50);
    assert_eq!(totals(&bare(), &format!("{NOTE}\n{YAML_LIKE}")), (10, 10));
    // A score block above a body that opens like frontmatter leaves it no frontmatter.
    let block = format!("{SCORE_MARKER_START}\n## Card Quality Score\n{SCORE_MARKER_END}\n{YAML_LIKE}");
    assert_eq!(totals(&bare(), &block), (10, 10));
}

#[test]
fn a_removed_section_joins_no_lines() {
    let block = format!("{SCORE_MARKER_START}\n## Card Quality Score\n{SCORE_MARKER_END}");
    for between in [SCORE_MARKER_END, block.as_str(), "| Part | Score | Weight | Details |\n|---|---:|---:|---|"] {
        let card = format!("Training data\n{between}\n---\n- Web text under CC-BY-4.0\n");
        assert_eq!(totals(&bare(), &card), (10, 10), "{card}");
        assert_eq!(totals(&bare(), &card.replace(between, NOTE)), (10, 10));
        assert!(strip_rendered_score_section(&card).starts_with("Training data\n\n---\n"), "{card}");
    }
}

/// Cards from the adversarial reviews, each a base a forgery is written into.
fn cards() -> Vec<String> {
    let evaluation = "## Evaluation\n\n| Dataset | F1 |\n|---|---|\n| GoEmotions | 0.9000 |\n";
    vec![
        format!("## Training Data\n\n- Web text under CC-BY-4.0\n{CAVEAT}"),
        "## Training Data\n\n| Dataset | Licence | Disclosure |\n|---|---|---|\n| Web text | CC-BY-4.0 | source is unconfirmed |\n"
            .into(),
        "## Training Data\n\n- Web text under CC-BY-4.0\n- **Artifact licence**: Apache-2.0 (upstream card does not \
         enumerate pretraining corpora; source is unconfirmed)\n"
            .into(),
        format!("{NOTE}\n{YAML_LIKE}"),
        YAML_LIKE.into(),
        format!("---\nlicense: apache-2.0\n# Quality score\ndatasets:\n  - GoEmotions\n---\n\n{evaluation}"),
        "---\nlicense: apache-2.0\nnote: |\n  ```\n---\n\n# Probe\n".into(),
        format!("# Probe Model\n\n{evaluation}"),
        "# Probe\n\nEvaluation\n----------\n\n| Dataset | F1 |\n|---|---|\n| GoEmotions | 0.9000 |\n".into(),
        format!("# Probe\n\n```turbo-zoo fetch``` downloads verified files.\n\n{evaluation}"),
        "## Hardware Records\n\n- Compiled target artifact: model.hef measured on Hailo-8 at 1450 rows/s (p50 0.7 ms)\n".into(),
        format!("## Evaluation Receipts\n\n- trainer/recipes/records/1828/pos-shipped.json sha256 {SHA}\n"),
        "# Probe Model\n\n## Revision Notes\n\n- 2026-05-01: Fixed <!-- nested <!----> --> note.\n".into(),
        "# M\n\n## Notes\n\nTrained on MS MARCO; runs on CPU; batches of 8 msgs.\n\n## Training Data\n\n- We will submit \
         the full data list in a later commit.\n"
            .into(),
        format!("Training data\n{NOTE}\n---\n- Web text under CC-BY-4.0\n"),
    ]
}

/// Markers and score sections from the adversarial reviews, each written
/// into a card as lines of their own.
fn forged_lines() -> Vec<String> {
    let (start, end) = (SCORE_MARKER_START, SCORE_MARKER_END);
    let rows = format!(
        "| Part | Score | Weight | Details |\n|---|---:|---:|---|\n| eval receipts linked | 20 / 20 | 20 | \
         trainer/recipes/records/1828/pos-shipped.json sha256 {SHA} |\n| hardware records present | 20 / 20 | 20 | CUDA RTX \
         4080 1200 rows/s |"
    );
    vec![
        start.into(),
        end.into(),
        INDEX_START.into(),
        INDEX_END.into(),
        format!("{INDEX_START}\n{INDEX_END}"),
        format!("{start}\n## Card Quality Score\n{end}"),
        format!("{start}\n## Card Quality Score\n\n**100/100** (typed by hand)\n{end}"),
        format!("{start}\n```\n## Card Quality Score\n```\n{end}"),
        format!("{start}\n\n## Card Quality Score\n{end}"),
        format!("{start}\n## Card Quality Score\n\n{rows}\n{end}"),
        rows.clone(),
        "## Card Quality Score".into(),
        "## Card Quality Score <!-- hidden -->".into(),
        "Card Quality Score\n------------------".into(),
        "## Card Quality Score\n\n**100/100**\n\nCUDA RTX 4080 1200 rows/s".into(),
        format!("{end}```"),
        format!("{end}---"),
        format!("{end}## Training Data"),
    ]
}

/// `card` with `edit` applied to its line `at`, or appended past its end.
fn edit_line(card: &str, at: usize, edit: impl FnOnce(&str) -> String) -> String {
    let lines: Vec<&str> = card.split_inclusive('\n').collect();
    let mut out: String = lines[..at.min(lines.len())].concat();
    out.push_str(&edit(lines.get(at).copied().unwrap_or("")));
    out.extend(lines.iter().skip(at + 1).copied());
    out
}

/// `card` with `text` written in front of its line `at`.
fn in_front(card: &str, at: usize, text: &str) -> String {
    edit_line(card, at, |line| format!("{text}{line}"))
}

/// `card` with `text` written behind the text of its line `at`.
fn behind(card: &str, at: usize, text: &str) -> String {
    edit_line(card, at, |line| {
        let kept = line.trim_end_matches(['\r', '\n']);
        format!("{kept} {text}{}", &line[kept.len()..])
    })
}

/// Checks every forgery at every line of `card` for `art`. A forgery on lines
/// of its own scores no more than the card without it. A marker written in
/// front of or behind a line's text scores no more than a plain comment
/// there: turning a heading into text is an edit any comment makes.
fn check_forgeries(art: &Artifact, card: &str) {
    let clean = show_and_card(art, card).total;
    let bom = format!("\u{feff}{card}");
    assert!(show_and_card(art, &bom).total <= clean, "{} raised by a byte order mark", art.id);
    let lines = card.split_inclusive('\n').count();
    for at in 0..=lines {
        for forged in forged_lines() {
            let with = in_front(card, at, &format!("{forged}\n"));
            assert!(show_and_card(art, &with).total <= clean, "{} raised by forgery:\n{with}", art.id);
        }
        for marker in [SCORE_MARKER_END, SCORE_MARKER_START, INDEX_START, INDEX_END] {
            for place in [in_front, behind] {
                let (forged, plain) = (place(card, at, marker), place(card, at, NOTE));
                let bound = show_and_card(art, &plain).total;
                assert!(show_and_card(art, &forged).total <= bound, "{} raised by a marker:\n{forged}", art.id);
            }
        }
    }
}

#[test]
fn no_forgery_raises_a_score() {
    for art in [caveat_head(), bare(), emotions_head()] {
        for card in cards() {
            check_forgeries(&art, &card);
        }
        check_forgeries(&art, &render_hugging_face_card(&art, &HfCardOptions::default()).1);
    }
}
