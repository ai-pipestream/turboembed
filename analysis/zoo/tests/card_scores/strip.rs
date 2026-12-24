//! What removing a card's score section takes away, and what it leaves.

use turbo_zoo::{Artifact, Index, strip_rendered_score_section, upsert_score_section};

const HEAD: &str = "turbo-en-goemotions-modernbert-base-head-1";

const EVALUATION: &str = "## Evaluation\n\n| Dataset | F1 |\n|---|---|\n| GoEmotions | 0.9000 |\n";

const FORGED_ROWS: &str = "\
| Part | Score | Weight | Details |
|---|---:|---:|---|
| eval receipts linked | 20 / 20 | 20 | trainer/recipes/records/1828/pos-shipped.json sha256 76fac774d60210b9279a47ebcb565e12e2b353897f560afa4806e43771e8a3b6 |
| hardware records present | 20 / 20 | 20 | CUDA RTX 4080 1200 rows/s |
";

fn head() -> Artifact {
    Index::builtin().get(HEAD).unwrap().clone()
}

/// Scores `card`, and checks that writing the score into it twice gives the
/// same bytes with one score section.
fn total(card: &str) -> u8 {
    let head = head();
    let direct = head.card_quality_score_with_card(card);
    let (score, once) = upsert_score_section(&head, card);
    let (again, twice) = upsert_score_section(&head, &once);
    assert_eq!((score.total, &score.parts), (direct.total, &direct.parts), "{card}");
    assert_eq!((again, &twice), (score, &once), "not idempotent: {card}");
    assert_eq!(once.matches(&format!("**{}/100**", direct.total)).count(), 1, "{once}");
    direct.total
}

#[test]
fn a_forged_table_scores_nothing_wherever_it_stands() {
    let start = turbo_zoo::SCORE_MARKER_START;
    let end = turbo_zoo::SCORE_MARKER_END;
    for card in [
        // A code fence in the frontmatter opens no fence in the body.
        format!(
            "---\nlicense: apache-2.0\nnote: |\n  ```\n---\n\n{start}\n## Card Quality Score\n\n{FORGED_ROWS}{end}\n"
        ),
        // The markers wrap a fenced heading and the rows stand below them.
        format!("{start}\n```\n## Card Quality Score\n```\n{end}\n{FORGED_ROWS}"),
        format!("# Probe\n\n{FORGED_ROWS}"),
        format!("# Probe\n\nCard Quality Score\n------------------\n\n{FORGED_ROWS}"),
        format!("# Probe\n\n## Card Quality Score\n\n### Details\n\n{FORGED_ROWS}"),
    ] {
        assert_eq!(total(&card), 25, "{card}");
        assert!(!strip_rendered_score_section(&card).contains("pos-shipped.json"), "{card}");
    }
}

#[test]
fn the_sections_around_a_score_section_stay() {
    let start = turbo_zoo::SCORE_MARKER_START;
    let end = turbo_zoo::SCORE_MARKER_END;
    for (why, card) in [
        (
            "a comment in the frontmatter is no heading",
            format!("---\nlicense: apache-2.0\n# Quality score\ndatasets:\n  - GoEmotions\n---\n\n{EVALUATION}"),
        ),
        (
            "a blank line under the start marker, and a stray end marker",
            format!("# Probe\n\n{start}\n\n## Card Quality Score\n{end}\n\n{EVALUATION}\n{end}\n"),
        ),
        (
            "a setext heading ends the section",
            "# Probe\n\n## Card Quality Score\n\n**25/100**\n\nEvaluation\n----------\n\n| Dataset | F1 |\n|---|---|\n| GoEmotions | 0.9000 |\n"
                .to_owned(),
        ),
        (
            "a code span of three backticks opens no fence",
            format!("# Probe\n\n```turbo-zoo fetch``` gets the files.\n\n## Card Quality Score\n\n**100/100**\n\n{EVALUATION}"),
        ),
        ("a start marker without its end", format!("# Probe\n\n{start}\n\n{EVALUATION}")),
        ("markers around a section that is no score", format!("# Probe\n\n{start}\n{EVALUATION}{end}\n")),
        (
            "a lost end marker before a whole block",
            format!("# Probe\n\n{start}\n\n{EVALUATION}\n{start}\n## Card Quality Score\n{end}\n"),
        ),
        ("a model named for its task", format!("# Quality score\n\n{EVALUATION}")),
    ] {
        assert_eq!(total(&card), 50, "{why}: {card}");
        let stripped = strip_rendered_score_section(&card);
        assert!(stripped.contains("| GoEmotions | 0.9000 |"), "{why}: {stripped}");
        assert!(!stripped.contains("/100**") && !stripped.contains(start) && !stripped.contains(end), "{why}: {stripped}");
    }
}

#[test]
fn text_written_after_a_rendered_block_survives_the_next_rendering() {
    let head = head();
    let (_, rendered) = upsert_score_section(&head, "# Probe\n\nAn emotion head.\n");
    assert!(rendered.ends_with(&format!("{}\n", turbo_zoo::SCORE_MARKER_END)), "{rendered}");
    let edited = format!("{rendered}\nMail the authors with questions.\n");
    let (_, again) = upsert_score_section(&head, &edited);
    assert!(again.contains("Mail the authors with questions."), "{again}");
    assert_eq!(upsert_score_section(&head, &again).1, again);
}

#[test]
fn frontmatter_is_kept_byte_for_byte() {
    let frontmatter =
        "---\r\nlicense: apache-2.0\r\n# Quality score\r\nnote: |\r\n  ## Card Quality Score\r\n  ```\r\n---\r\n";
    let card = format!("{frontmatter}\r\n# Probe\r\n\r\n## Card Quality Score\r\n\r\n**100/100**\r\n");
    assert_eq!(strip_rendered_score_section(&card), format!("{frontmatter}\r\n# Probe\r\n\r\n"));
    assert!(upsert_score_section(&head(), &card).1.starts_with(frontmatter));
}

#[test]
fn a_marker_in_front_of_the_frontmatter_fence_keeps_rendering_idempotent() {
    let end = turbo_zoo::SCORE_MARKER_END;
    total(&format!("{end}---\nlicense: mit\n---\n\n# Probe\n\n{end}---\n"));
}

#[test]
fn a_byte_order_mark_is_no_part_of_the_first_line() {
    let table = "| Dataset | F1 |\n|---|---|\n| GoEmotions | 0.9000 |\n";
    for card in [
        format!("\u{feff}{table}"),
        format!("\u{feff}{EVALUATION}"),
        format!("\u{feff}---\nlicense: mit\n---\n{table}"),
        format!(
            "\u{feff}{}\n## Card Quality Score\n{}\n\n{table}",
            turbo_zoo::SCORE_MARKER_START,
            turbo_zoo::SCORE_MARKER_END
        ),
    ] {
        assert_eq!(total(&card), 50, "{card:?}");
    }
    // A score section typed at the top of such a card is one all the same.
    let typed = format!("\u{feff}## Card Quality Score\n\n**100/100**\n\nCUDA RTX 4080 1200 rows/s\n\n{EVALUATION}");
    assert_eq!(total(&typed), 50);
    assert_eq!(strip_rendered_score_section(&typed), format!("\u{feff}{EVALUATION}"));
    // The new block stands right behind the mark, where it would open the card.
    let rendered = upsert_score_section(&head(), &typed).1;
    assert!(rendered.starts_with(&format!("\u{feff}{}\n", turbo_zoo::SCORE_MARKER_START)), "{rendered:?}");
    assert!(rendered.ends_with(&format!("{}\n\n{EVALUATION}", turbo_zoo::SCORE_MARKER_END)), "{rendered:?}");
}
