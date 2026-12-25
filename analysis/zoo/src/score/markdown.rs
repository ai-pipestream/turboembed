//! Structural parser for Hugging Face model card Markdown (`README.md`).

use super::frontmatter::parse_frontmatter;
use super::hf_card::EVALUATION_HEADER;
use super::index_block::IndexText;
use super::measure::{find_hardware_device, find_hardware_measurement, find_hardware_unit, opens_with_quantity};
use super::receipts::{ReceiptLink, scan_receipt_references};
use super::rendered::EvidenceLine;
use super::said::{is_aim, is_denied, is_gone, is_no_change, is_none_at_all, is_plan_heading, stated_clauses};
use super::status::set_aside;
use super::strip::{strip_html_comments_inline, strip_score_sections};
use super::structure::{Line, LineKind, is_separator_row, lines, split_pipe_row, wraps};
use super::text::{
    MetricFinding, clean_number_token, contains_pinned_digest, contains_token_phrase, extract_paths_and_urls,
    find_named_eval, has_incomplete_data_caveat, has_iso_date, is_metric_number, is_metric_token, names_version,
    normalize_words, scan_prose_metric, split_clauses,
};
use super::visible::as_read;

/// Evidence extracted from a model card's YAML frontmatter and Markdown body
/// after removing any rendered score summary section. Text a rendered card
/// copied from the index is no evidence: the index entry is scored itself.
#[derive(Debug, Default)]
pub(super) struct ParsedCard {
    pub metrics: Vec<MetricFinding>,
    pub frontmatter_metrics: Vec<MetricFinding>,
    pub has_unpaired_metric: bool,
    pub frontmatter_datasets: Vec<String>,
    pub has_training_data_section: bool,
    /// Whether the card's frontmatter or its text, copied index text
    /// included, says that its data disclosure is incomplete. A score
    /// section is no text of the card: what stands in one goes when the card
    /// is written again, so a caveat in one is never read back.
    pub has_incomplete_data_caveat: bool,
    pub receipt_links: Vec<ReceiptLink>,
    /// Evidence lines a rendered card copied from the bundle's own files.
    pub evidence_lines: Vec<EvidenceLine>,
    pub hardware_measured: Option<String>,
    pub hardware_declared: Option<String>,
    pub revision_note: Option<String>,
}

impl ParsedCard {
    /// Reads `raw_markdown`. Its frontmatter is found once, in the card as
    /// given, before score sections come out of the body; `index` is the
    /// text a card rendered for the artifact copies from its index entry.
    pub fn parse(raw_markdown: &str, known_datasets: &[&str], index: &IndexText) -> Self {
        let mut card = ParsedCard::default();
        let body = strip_score_sections(parse_frontmatter(raw_markdown, &mut card));
        card.has_incomplete_data_caveat |= has_incomplete_data_caveat(&body);
        let fm_owned = card.frontmatter_datasets.clone();
        let mut all_datasets: Vec<&str> = known_datasets.to_vec();
        all_datasets.extend(fm_owned.iter().map(String::as_str));
        parse_markdown_body(&body, &all_datasets, index, &mut card);
        card
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SectionKind {
    Other,
    Files,
    Evaluation,
    TrainingData,
    Receipts,
    Hardware,
    RevisionNotes,
}

fn classify_heading(title: &str) -> SectionKind {
    let clean = strip_html_comments_inline(title);
    let norm = normalize_words(&clean);
    if matches!(
        norm.as_str(),
        "files"
            | "artifact files"
            | "bundle files"
            | "indexed files"
            | "manifest files"
            | "file manifest"
            | "file digests"
            | "checksums"
    ) {
        SectionKind::Files
    } else if matches!(
        norm.as_str(),
        "revision notes" | "revisions" | "revision history" | "changelog" | "release notes" | "version history"
    ) {
        SectionKind::RevisionNotes
    } else if norm.contains("hardware")
        || norm.contains("device")
        || norm.contains("throughput")
        || norm.contains("latency")
    {
        SectionKind::Hardware
    } else if norm.contains("receipt") || norm.contains("gate record") || norm == "reproducibility" {
        SectionKind::Receipts
    } else if matches!(norm.as_str(), "training data" | "training corpus" | "training datasets") {
        SectionKind::TrainingData
    } else if norm.contains("evaluation") || norm.contains("metric") || norm.contains("benchmark") || norm == "results"
    {
        SectionKind::Evaluation
    } else {
        SectionKind::Other
    }
}

/// The section the reader is in.
struct Section {
    kind: SectionKind,
    /// The named eval its heading or its text so far gives.
    eval: Option<String>,
    /// The level of the heading over it that sets it aside as a plan.
    planned: Option<usize>,
    /// Whether the card's title is still to come.
    before_title: bool,
    /// The text before a table, when it ends in a colon and says that the
    /// numbers in the table are there: `p50 in ms on CPU:`.
    caption: String,
    /// The kinds of evidence its text says there is none of.
    none_of: Vec<SectionKind>,
}

impl Section {
    fn open(&mut self, level: usize, title: &str, known_datasets: &[&str]) {
        self.kind = classify_heading(title);
        self.none_of.clear();
        self.caption.clear();
        self.eval = if self.kind == SectionKind::Files { None } else { find_named_eval(title, known_datasets) };
        // The title is the model's name, and sets nothing aside.
        let is_title = std::mem::take(&mut self.before_title) && level == 1;
        let sets_aside = !is_title && is_plan_heading(title);
        self.planned = self.planned.filter(|&over| level > over).or_else(|| sets_aside.then_some(level));
    }

    /// Whether the text in the section can be evidence.
    fn is_read(&self) -> bool {
        self.kind != SectionKind::Files && self.planned.is_none()
    }
}

fn parse_markdown_body(body: &str, known_datasets: &[&str], index: &IndexText, card: &mut ParsedCard) {
    let mut section = Section {
        kind: SectionKind::Other,
        eval: None,
        planned: None,
        before_title: true,
        none_of: Vec::new(),
        caption: String::new(),
    };
    let mut table_lines: Vec<&str> = Vec::new();
    let lines = lines(body);
    let aside = set_aside(&lines, index);
    let mut at = 0;

    while let Some(line) = lines.get(at) {
        let text = line.raw.trim();
        if is_table_row(line) {
            if !aside[at] {
                table_lines.push(text);
            }
            at += 1;
            continue;
        }
        flush_table(&mut table_lines, &section, known_datasets, card);
        if let Some(end) = index.block_end(&lines, at) {
            at = end + 1;
            continue;
        }
        let end = at + 1 + lines[at + 1..].iter().take_while(|next| wraps(line, next)).count();
        match &line.kind {
            LineKind::Heading { level, title } => section.open(*level, title, known_datasets),
            LineKind::Text if !text.is_empty() && !aside[at] && section.is_read() => {
                inspect_text(&unwrapped(&lines[at..end]), &mut section, known_datasets, card);
            }
            LineKind::Text | LineKind::Fenced { .. } | LineKind::HeadingRest => {}
        }
        at = end;
    }
    flush_table(&mut table_lines, &section, known_datasets, card);
}

fn is_table_row(line: &Line<'_>) -> bool {
    line.text().is_some_and(|text| text.starts_with('|') && text.ends_with('|') && text.len() > 2)
}

/// The lines of a paragraph, a quote or a list item as one line.
fn unwrapped(lines: &[Line<'_>]) -> String {
    let texts: Vec<&str> = lines
        .iter()
        .enumerate()
        .map(|(i, l)| if i == 0 { l.raw.trim() } else { l.raw.trim_matches(['>', ' ', '\t', '\r', '\n']) })
        .collect();
    texts.join(" ")
}

fn flush_table(lines: &mut Vec<&str>, section: &Section, known_datasets: &[&str], card: &mut ParsedCard) {
    if section.is_read() && lines.len() >= 3 {
        inspect_pipe_table(lines, section, known_datasets, card);
    }
    lines.clear();
}

/// Reads `line`, a paragraph, a quote or a list item.
fn inspect_text(line: &str, section: &mut Section, known_datasets: &[&str], card: &mut ParsedCard) {
    if let Some(evidence) = EvidenceLine::parse(line) {
        card.evidence_lines.push(evidence);
        return;
    }
    if section.eval.is_none() {
        section.eval = find_named_eval(line, known_datasets);
    }
    // `Hardware: none` is about the rest of its section too.
    let none = split_clauses(line).into_iter().filter(|clause| is_none_at_all(clause)).map(classify_heading);
    section.none_of.extend(none.filter(|kind| *kind != SectionKind::Other));
    let is_none = |kind: SectionKind| section.none_of.contains(&kind);
    let (found_metric, unpaired) = match is_none(SectionKind::Evaluation) {
        true => (None, false),
        false => scan_prose_metric(line, known_datasets),
    };
    if let Some(m) = found_metric {
        card.metrics.push(m);
    } else if unpaired {
        if let Some(eval_name) = section.eval.clone() {
            let ds = [eval_name.as_str()];
            if let Some(mut m) = scan_prose_metric(&format!("{eval_name}: {line}"), &ds).0 {
                m.eval_name = eval_name;
                card.metrics.push(m);
            }
        } else {
            card.has_unpaired_metric = true;
        }
    }

    let clauses = stated_clauses(line);
    if !is_none(SectionKind::Receipts) {
        clauses.iter().for_each(|clause| scan_receipt_references(clause, card));
    }
    if !is_none(SectionKind::Hardware) {
        scan_hardware(&clauses, card);
    }
    let stated = clauses.join("; ");
    section.caption.clear();
    if line.ends_with(':') && !is_none(SectionKind::Hardware) {
        let caption = clauses.last().filter(|clause| line.ends_with(**clause) && !is_aim(clause));
        if let Some(caption) = caption {
            // The device may stand in a sentence before the unit.
            let device =
                clauses.iter().rev().find(|clause| find_hardware_device(&clause.to_ascii_lowercase()).is_some());
            section.caption = format!("{caption}; {}", device.unwrap_or(caption)).to_ascii_lowercase();
        }
    }
    if section.kind == SectionKind::TrainingData && is_substantive_line(&stated) && has_licence_mention(&stated) {
        card.has_training_data_section = true;
    }
    if section.kind == SectionKind::RevisionNotes && card.revision_note.is_none() && is_valid_revision_note(&stated) {
        card.revision_note = Some(clean_bullet(&stated).to_owned());
    }
}

fn inspect_pipe_table(lines: &[&str], section: &Section, known_datasets: &[&str], card: &mut ParsedCard) {
    let (section, section_hint, caption) = (section.kind, section.eval.as_deref(), section.caption.as_str());
    if !is_separator_row(lines[1]) {
        return;
    }
    let headers = split_pipe_row(lines[0]);
    let head_col = headers.iter().position(|h| normalize_words(h) == "head");
    let eval_col = headers.iter().position(|h| {
        matches!(
            normalize_words(h).as_str(),
            "dataset" | "corpus" | "benchmark" | "eval" | "evaluation" | "split" | "treebank" | "task"
        )
    });
    let split_col = headers.iter().position(|h| normalize_words(h) == "split").filter(|&i| Some(i) != eval_col);
    let metric_name_col = headers.iter().position(|h| normalize_words(h) == "metric");
    let value_col = headers
        .iter()
        .position(|h| matches!(normalize_words(h).as_str(), "score" | "value" | "test" | "test score" | "result"));
    let baseline_col = headers.iter().position(|h| normalize_words(h) == "baseline");
    let direct_metric_cols: Vec<(usize, String)> = headers
        .iter()
        .enumerate()
        .filter_map(|(idx, h)| {
            let token = h.split_whitespace().next().unwrap_or("");
            is_metric_token(token).then(|| (idx, token.to_owned()))
        })
        .collect();

    // The names a rendered evaluation table copies from the bundle's files
    // are names: such a table is evidence for the metrics alone.
    let only_metrics = lines[0] == EVALUATION_HEADER;
    let aims: Vec<bool> = headers.iter().map(|h| is_aim(h) || is_denied(h)).collect();
    for &row_raw in &lines[2..] {
        let cells = split_pipe_row(row_raw);
        let denied: Vec<usize> =
            (0..cells.len()).filter(|&i| !is_placeholder_cell(cells[i]) && is_denied(cells[i])).collect();
        // A name may hold any word, so only the other cells deny a metric.
        if denied.iter().any(|&i| ![head_col, eval_col].contains(&Some(i))) {
            continue;
        }
        if !only_metrics && denied.is_empty() {
            scan_receipt_references(row_raw, card);
            let of_a_run = |i: &usize| !aims.get(*i).copied().unwrap_or_default();
            let read: Vec<&str> = (0..cells.len()).filter(of_a_run).map(|i| cells[i]).collect();
            scan_hardware(&[&read.join(" | ")], card);
            scan_hardware_columns(&headers, &cells, &aims, caption, card);
        }
        if section == SectionKind::RevisionNotes && card.revision_note.is_none() {
            let joined = cells.join(": ");
            if is_valid_revision_note(&joined) {
                card.revision_note = Some(joined);
            }
        }
        if section == SectionKind::TrainingData
            && cells.iter().any(|c| !is_placeholder_cell(c))
            && cells.iter().any(|c| has_licence_mention(c))
        {
            card.has_training_data_section = true;
        }
        let row_head = head_col.and_then(|i| cells.get(i).copied()).filter(|c| !is_placeholder_cell(c));
        let row_split = split_col.and_then(|i| cells.get(i).copied()).filter(|c| !is_placeholder_cell(c));
        let row_baseline =
            baseline_col.and_then(|i| cells.get(i).copied()).map(clean_number_token).filter(|v| is_metric_number(v));
        let row_eval = eval_col
            .and_then(|i| cells.get(i).copied())
            .filter(|c| !is_placeholder_cell(c))
            .map(str::to_owned)
            .or_else(|| find_named_eval(row_raw, known_datasets))
            .or_else(|| section_hint.map(str::to_owned));
        let ctx =
            RowMetricContext { head: row_head, eval: row_eval.as_deref(), split: row_split, baseline: row_baseline };

        for &(col_idx, ref metric_name) in &direct_metric_cols {
            if let Some(&val_raw) = cells.get(col_idx) {
                record_table_metric(card, &ctx, metric_name, clean_number_token(val_raw));
            }
        }
        if let (Some(m_col), Some(v_col)) = (metric_name_col, value_col)
            && let (Some(&m_cell), Some(&v_cell)) = (cells.get(m_col), cells.get(v_col))
        {
            let m_tok = m_cell.trim_matches('`').trim();
            if is_metric_token(m_tok) {
                record_table_metric(card, &ctx, m_tok, clean_number_token(v_cell));
            }
        }
    }
}

struct RowMetricContext<'a> {
    head: Option<&'a str>,
    eval: Option<&'a str>,
    split: Option<&'a str>,
    baseline: Option<&'a str>,
}

fn record_table_metric(card: &mut ParsedCard, ctx: &RowMetricContext<'_>, metric: &str, value: &str) {
    if !is_metric_number(value) {
        return;
    }
    match ctx.eval {
        Some(eval_name) => card.metrics.push(MetricFinding {
            head: ctx.head.map(str::to_owned),
            eval_name: eval_name.to_owned(),
            split: ctx.split.map(str::to_owned),
            metric: metric.to_owned(),
            value: value.to_owned(),
            baseline: ctx.baseline.map(str::to_owned),
        }),
        None => card.has_unpaired_metric = true,
    }
}

fn is_placeholder_cell(cell: &str) -> bool {
    let norm = normalize_words(cell);
    norm.is_empty() || matches!(norm.as_str(), "none" | "n a" | "na" | "tbd" | "todo" | "unknown" | "missing")
}

/// Reads a table row whose numbers have their unit in the column's header, or
/// in the table's caption. The device is in the row, the header or the caption.
fn scan_hardware_columns(headers: &[&str], cells: &[&str], aims: &[bool], caption: &str, card: &mut ParsedCard) {
    if card.hardware_measured.is_some() {
        return;
    }
    let row = cells.join(" | ").to_ascii_lowercase();
    let of_all = find_hardware_unit(caption);
    for i in (0..cells.len()).filter(|&i| opens_with_quantity(&as_read(cells[i]))) {
        let Some(header) = headers.get(i).filter(|_| !aims[i]).map(|header| header.to_ascii_lowercase()) else {
            continue;
        };
        let device = find_hardware_device(&row)
            .or_else(|| find_hardware_device(&header))
            .or_else(|| find_hardware_device(caption));
        // The first column names what the row is about.
        let unit = find_hardware_unit(&header).or(of_all.filter(|_| i > 0));
        if let (Some(device), Some(unit)) = (device, unit) {
            card.hardware_measured = Some(format!("{device} ({unit})"));
            return;
        }
    }
}

/// Reads what the clauses of one text say about hardware together: a device
/// may be named in one and its numbers in the next.
fn scan_hardware(clauses: &[&str], card: &mut ParsedCard) {
    let mut links = clauses.iter().filter(|clause| !is_gone(clause)).flat_map(|clause| extract_paths_and_urls(clause));
    let record = links.find(|link| {
        let lower = link.to_ascii_lowercase();
        lower.ends_with(".json") && (lower.contains("benchmarks/records/") || lower.contains("benchmarks/ranges/"))
    });
    if let Some(record) = record {
        card.hardware_measured = Some(format!("hardware benchmark record {record}"));
        return;
    }
    let lower = clauses.join("; ").to_ascii_lowercase();
    let run =
        clauses.iter().filter(|clause| !is_aim(clause)).copied().collect::<Vec<_>>().join("; ").to_ascii_lowercase();
    if let (Some(device), Some(unit)) = (find_hardware_device(&run), find_hardware_measurement(&run)) {
        card.hardware_measured.get_or_insert_with(|| format!("{device} ({unit})"));
    } else if let Some(device) = find_hardware_device(&lower)
        && (lower.contains(".hef") || lower.contains("openvino"))
    {
        card.hardware_declared.get_or_insert_with(|| format!("{device} compiled target"));
    }
}

/// Whether `line` names a licence. `MIT` is one as a word only: `submit`,
/// `limited` and `commit` hold its letters.
fn has_licence_mention(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    if contains_token_phrase(&lower, "mit") {
        return true;
    }
    [
        "apache",
        "bsd",
        "cc-by",
        "cc by",
        "cc0",
        "odc-by",
        "odbl",
        "lgpl",
        "gpl",
        "pddl",
        "publicdomain",
        "restrictedpublic",
    ]
    .iter()
    .any(|k| lower.contains(k))
}

fn clean_bullet(line: &str) -> &str {
    line.trim().trim_start_matches(['-', '*', '+']).trim()
}

fn is_substantive_line(line: &str) -> bool {
    let clean = clean_bullet(line);
    clean.len() >= 12 && !is_placeholder_cell(clean)
}

/// Whether `line` is a note on a revision it names by a date, a version
/// number, or a commit or digest.
fn is_valid_revision_note(line: &str) -> bool {
    let clean = clean_bullet(line);
    clean.len() >= 12
        && !is_placeholder_cell(clean)
        && !is_no_change(clean)
        && (has_iso_date(clean) || contains_pinned_digest(clean) || names_version(clean))
}
