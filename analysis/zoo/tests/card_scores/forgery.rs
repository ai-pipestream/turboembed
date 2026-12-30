//! A marker or score section typed into a card never raises its score.
//! A marker counts only on a line of its own and ends no section, text
//! copied from the index counts as copied only when it is that text, the
//! frontmatter is the one the card opens with, and a caveat reads wherever it
//! stands in the card's own text. A score section is none of that text.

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
/// Rows typed under a score heading, which no score table has.
const TYPED: &str = "| Metric | Score | Evidence |\n|---|---:|---|\n| F1 | 0.9900 | GoEmotions |\n| Hardware | 20 / 20 | CUDA RTX \
                     4080 1200 rows/s |\n";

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
/// writes the same score into it, that the written card scores the same, that
/// writing it again changes nothing, and that the card scores the same
/// without its score sections: nothing in one is ever read.
fn show_and_card(art: &Artifact, card: &str) -> CardQualityScore {
    let show = art.card_quality_score_with_card(card);
    let (written_score, written) = upsert_score_section(art, card);
    assert_eq!(written_score, show, "card --card disagrees with show --card:\n{card}");
    assert_eq!(art.card_quality_score_with_card(&written), show, "the written card scores otherwise:\n{written}");
    assert_eq!(upsert_score_section(art, &written), (show.clone(), written), "not idempotent:\n{card}");
    let stripped = strip_rendered_score_section(card);
    assert_eq!(art.card_quality_score_with_card(&stripped), show, "a score section was read:\n{card}");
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

/// A caveat goes when its text goes: the score block a card was given
/// before, which said that one was counted, keeps none alive.
#[test]
fn a_caveat_goes_when_its_text_goes() {
    let line = "- Upstream card does not enumerate pretraining corpora.\n";
    let body = format!("# Model\n\n## Training Data\n\n- Web text under CC-BY-4.0\n{line}");
    let frontmatter = "---\nlicense: mit\nnote: the upstream card states no source\n---\n\n";
    for art in [caveat_head(), bare()] {
        assert_eq!(totals(&art, &body), (18, 18));
        let written = upsert_score_section(&art, &body).1;
        assert!(written.contains("; data disclosure noted as incomplete |"), "{written}");
        let fixed = written.replace(line, "");
        assert_ne!(fixed, written);
        assert_eq!(totals(&art, &fixed), (25, 25), "{}: {fixed}", art.id);
        assert!(!upsert_score_section(&art, &fixed).1.contains("incomplete"));
        // Frontmatter stays in a written card too, so its caveat is read there each time.
        let with_front = format!("{frontmatter}{}", body.replace(line, ""));
        assert_eq!(totals(&art, &with_front), (18, 18));
        let written = upsert_score_section(&art, &with_front).1;
        assert_eq!(totals(&art, &written.replace("note: the upstream card states no source\n", "")), (25, 25));
    }
}

/// A detail quotes the card, caveat and all. The block that quoted one is
/// not read again once the card's own text notes none.
#[test]
fn a_detail_that_quotes_a_caveat_keeps_none_alive() {
    let note = "- 2026-05-01: the upstream card states no source; source is unconfirmed\n";
    let card = format!("# Model\n\n## Training Data\n\n- Web text under CC-BY-4.0\n\n## Revision Notes\n\n{note}");
    let score = show_and_card(&bare(), &card);
    assert_eq!((score.licence_and_data().earned, score.revision_notes().earned), (18, 10));
    let written = upsert_score_section(&bare(), &card).1;
    assert!(written.contains("states no source; source is unconfirmed |"), "{written}");
    let fixed = written.replace(note, "- 2026-05-01: v2 names every training corpus.\n");
    assert_ne!(fixed, written);
    assert_eq!(totals(&bare(), &fixed), (35, 25), "{fixed}");
}

/// A score section is the score's own, typed or rendered: a caveat in one is
/// no text of the card, and goes with the section when the card is written.
#[test]
fn a_score_section_holds_no_caveat() {
    let data = "## Training Data\n\n- Web text under CC-BY-4.0\n\n";
    let block = format!("{SCORE_MARKER_START}\n## Card Quality Score\n\n{CAVEAT}{SCORE_MARKER_END}\n\n{CAVEAT}");
    for section in [format!("## Card Quality Score\n\n{CAVEAT}"), block] {
        let card = format!("{data}{section}");
        for art in [caveat_head(), bare()] {
            assert_eq!(totals(&art, &card), (25, 25), "{}: {card}", art.id);
            let written = upsert_score_section(&art, &card).1;
            assert!(!written.contains("does not enumerate") && !written.contains("incomplete"), "{written}");
            // In a section of its own behind the score it is the card's again.
            assert_eq!(totals(&art, &format!("{card}\n## Notes\n\n{CAVEAT}")), (18, 18));
        }
    }
}

/// A caveat wrapped across lines reads as its paragraph does, in a list
/// item, a quote and the frontmatter alike.
#[test]
fn a_caveat_wrapped_across_lines_counts() {
    let data = "# My Model\n\n## Training Data\n\n- FineWeb-Edu under ODC-BY-1.0";
    for caveat in [
        "; upstream card does not\n  enumerate pretraining corpora and source\n  is unconfirmed.\n",
        "\n\n> The upstream card states\n> no source for its crawl.\n",
        "\n\nThe upstream card does\tnot\r\nenumerate its corpora.\n",
    ] {
        assert_eq!(totals(&bare(), &format!("{data}{caveat}")), (18, 18), "{caveat}");
    }
    let folded = "---\nlicense: mit\nnote: >\n  the upstream card states no\n  source for its crawl\n---\n\n";
    assert_eq!(totals(&bare(), &format!("{folded}{data}\n")), (18, 18));
    // Words that only stand near each other note nothing.
    for plain in ["; the card does not.\n\nEnumerate the files with `ls`.\n", "\n- no source is\n  left unconfirmed\n"]
    {
        assert_eq!(totals(&bare(), &format!("{data}{plain}")), (25, 25), "{plain}");
    }
}

/// A frontmatter scalar counts as YAML reads it, which is how a score quotes
/// it: the escaped blank in `"source\ is unconfirmed"` is a blank.
#[test]
fn a_frontmatter_scalar_notes_a_caveat_as_yaml_reads_it() {
    let index = |name: &str| {
        format!(
            "---\ndatasets:\n  - FineWeb\nmodel-index:\n  - name: probe\n    results:\n      - dataset:\n          \
             name: {name}\n        metrics:\n          - type: f1\n            value: 0.9000\n---\n\n# Probe\n"
        )
    };
    let escaped = index(r#""FineWeb (source\ is unconfirmed)""#);
    assert_eq!(totals(&bare(), &escaped), (43, 18));
    assert!(upsert_score_section(&bare(), &escaped).1.contains("FineWeb (source is unconfirmed)"));
    assert_eq!(totals(&bare(), &index("'FineWeb (states  no source)'")), (43, 18));
    assert_eq!(totals(&bare(), &index(r#""FineWeb (source\ is confirmed)""#)), (50, 25));
    for datasets in [
        r#"datasets: [FineWeb, "Web (does\ not enumerate)"]"#,
        "datasets:\n  - FineWeb\n  - \"Web: source\\ is unconfirmed\"",
        "datasets: [FineWeb]\ntags:\n  - \"crawl: states\\ no source\"",
    ] {
        assert_eq!(totals(&bare(), &format!("---\n{datasets}\n---\n\n# Probe\n")), (18, 18), "{datasets}");
    }
    assert_eq!(totals(&bare(), "---\ndatasets: [FineWeb, \"Web (does\\ not list)\"]\n---\n\n# Probe\n"), (25, 25));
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
    // A body that opens like frontmatter once a marker is out keeps a blank line in front, so it stays a body,
    // and the score block goes where it goes in any card: its heading takes no line of that body with it.
    let given = format!("\u{feff}{SCORE_MARKER_END}\n{YAML_LIKE}");
    let written = upsert_score_section(&bare(), &given).1;
    assert!(written.starts_with(&format!("\u{feff}\n{YAML_LIKE}\n{SCORE_MARKER_START}\n")), "{written}");
    assert!(written.ends_with(&format!("{SCORE_MARKER_END}\n")), "{written}");
    assert_eq!(strip_rendered_score_section(&given), format!("\u{feff}\n{YAML_LIKE}"));
    let table = "---\n| Dataset | F1 |\n|---|---|\n| GoEmotions | 0.9000 |\n---\n";
    assert_eq!(totals(&bare(), &format!("{SCORE_MARKER_END}\n{table}")), (35, 10));
    // Real frontmatter stays frontmatter, and the same body behind a comment is no frontmatter.
    assert_eq!(totals(&bare(), YAML_LIKE).0, 50);
    assert_eq!(totals(&bare(), &format!("{NOTE}\n{YAML_LIKE}")), (10, 10));
    // Under a score heading the same lines are the score's, up to the title.
    let block = format!("{SCORE_MARKER_START}\n## Card Quality Score\n{SCORE_MARKER_END}\n{YAML_LIKE}");
    assert_eq!(totals(&bare(), &block), (10, 10));
    assert_eq!(strip_rendered_score_section(&block), "# Bare Model\n");
}

#[test]
fn a_removed_section_joins_no_lines() {
    let table = "| Part | Score | Weight | Details |\n|---|---:|---:|---|";
    for between in [SCORE_MARKER_END, SCORE_MARKER_START, table] {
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
        format!("# Probe\n\n## Card Quality Score\n\n**100/100** (typed)\n\n{TYPED}\n## Training Data\n\n- Web text under CC-BY-4.0\n"),
        format!(
            "# Probe\n\n{SCORE_MARKER_START}\n## Card Quality Score\n\n**25/100**\n{SCORE_MARKER_END}\n\n{TYPED}\n{CAVEAT}"
        ),
    ]
}

/// Markers from the adversarial reviews, each written into a card as lines
/// of their own. None opens a score section, so none takes a line of the
/// card along.
fn forged_markers() -> Vec<String> {
    let (start, end) = (SCORE_MARKER_START, SCORE_MARKER_END);
    vec![
        start.into(),
        end.into(),
        format!("{start}\n{end}"),
        INDEX_START.into(),
        INDEX_END.into(),
        format!("{INDEX_START}\n{INDEX_END}"),
        format!("{start}\n```\n## Card Quality Score\n```\n{end}"),
        format!("{end}```"),
        format!("{end}---"),
        format!("{end}## Training Data"),
    ]
}

/// Score sections from the adversarial reviews, each written into a card as
/// lines of their own. A score heading takes the lines under it along, to
/// the next heading of its level or above, and a score table the rows under
/// it.
fn forged_sections() -> Vec<String> {
    let (start, end) = (SCORE_MARKER_START, SCORE_MARKER_END);
    let rows = format!(
        "| Part | Score | Weight | Details |\n|---|---:|---:|---|\n| eval receipts linked | 20 / 20 | 20 | \
         trainer/recipes/records/1828/pos-shipped.json sha256 {SHA} |\n| hardware records present | 20 / 20 | 20 | CUDA RTX \
         4080 1200 rows/s |"
    );
    vec![
        format!("{start}\n## Card Quality Score\n{end}"),
        format!("{start}\n## Card Quality Score\n\n**100/100** (typed by hand)\n{end}"),
        format!("{start}\n\n## Card Quality Score\n{end}"),
        format!("{start}\n## Card Quality Score\n\n{rows}\n{end}"),
        format!("## Card Quality Score\n{end}"),
        format!("## Card Quality Score\n{start}"),
        format!("## Card Quality Score\n{end}\n\n{TYPED}"),
        rows.clone(),
        "## Card Quality Score".into(),
        "## Card Quality Score <!-- hidden -->".into(),
        // Behind a blank line: glued to a paragraph, an underlined line is more of that paragraph's heading.
        "\nCard Quality Score\n------------------".into(),
        "## Card Quality Score\n\n**100/100**\n\nCUDA RTX 4080 1200 rows/s".into(),
        "## Card Quality Score\n\n### Quality Score\n\n### Evaluation".into(),
    ]
}

/// `card` without the words that note an incomplete data disclosure.
fn without_caveats(card: &str) -> String {
    card.replace("does not enumerate", "lists").replace("source is unconfirmed", "source is public")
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

/// Checks every forgery at every line of `card` for `art`. A marker on lines
/// of its own scores no more than the card without it. A score section typed
/// in takes lines of the card along, a caveat perhaps among them, so it
/// scores no more than the card does without its caveats: what it takes is
/// gone, and it adds nothing. A marker written in front of or behind a
/// line's text scores no more than a plain comment there: turning a heading
/// into text is an edit any comment makes.
fn check_forgeries(art: &Artifact, card: &str) {
    let clean = show_and_card(art, card).total;
    let uncaveated = show_and_card(art, &without_caveats(card)).total.max(clean);
    let bom = format!("\u{feff}{card}");
    assert!(show_and_card(art, &bom).total <= clean, "{} raised by a byte order mark", art.id);
    let lines = card.split_inclusive('\n').count();
    for at in 0..=lines {
        for (forgeries, bound) in [(forged_markers(), clean), (forged_sections(), uncaveated)] {
            for forged in forgeries {
                let with = in_front(card, at, &format!("{forged}\n"));
                assert!(show_and_card(art, &with).total <= bound, "{} raised by forgery:\n{with}", art.id);
            }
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

/// Checks every forgery in every base card, and in the card `art` renders to.
fn no_forgery_raises_the_score_of(art: &Artifact) {
    for card in cards() {
        check_forgeries(art, &card);
    }
    check_forgeries(art, &render_hugging_face_card(art, &HfCardOptions::default()).1);
}

// One test for each entry, so the three run side by side.
#[test]
fn no_forgery_raises_a_score() {
    no_forgery_raises_the_score_of(&caveat_head());
}

#[test]
fn no_forgery_raises_the_score_of_a_bare_model() {
    no_forgery_raises_the_score_of(&bare());
}

#[test]
fn no_forgery_raises_the_score_of_a_shipped_head() {
    no_forgery_raises_the_score_of(&emotions_head());
}
