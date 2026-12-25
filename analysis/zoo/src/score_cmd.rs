//! CLI formatting and subcommands for card quality scores (`show`, `scores`,
//! and `card`).

use std::fmt::Write as _;
use std::fs;

use turbo_zoo::{
    Artifact, CardEvidence, CardQualityScore, CatalogScoreReport, HfCardOptions, Home, Index, Licence, LocalOnlyReason,
    OwnedCardEvidence, Policy, render_hugging_face_card, upsert_score_section_with,
};

pub const SHOW_USAGE: &str = "\
usage: turbo-zoo [--index <zoo.json>] show <ref> [--card <README.md>]";

pub const SCORES_USAGE: &str = "\
usage: turbo-zoo [--index <zoo.json>] scores [--json]";

pub const CARD_USAGE: &str = "\
usage: turbo-zoo [--index <zoo.json>] card <ref> [--card <README.md>]";

/// Runs `turbo-zoo show <ref> [--card <README.md>]`.
pub fn show(index: &Index, args: &[&str]) -> Result<(), String> {
    let (target, card_path) = parse_ref_and_card(args, "show", SHOW_USAGE)?;
    let artifact = index.get(target).map_err(|e| e.to_string())?;
    let cached = load_cached_evidence(artifact);
    let score = match card_path {
        Some(path) => {
            let md = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
            let base = cached.as_ref().map(OwnedCardEvidence::as_evidence).unwrap_or_default();
            let ev = CardEvidence {
                card_markdown: Some(&md),
                manifest_json: base.manifest_json,
                card_json: base.card_json,
                gate_json: base.gate_json,
                from_cache: false,
            };
            artifact.card_quality_score_with(&ev)
        }
        None => match &cached {
            Some(ev) => artifact.card_quality_score_with(&ev.as_evidence()),
            None => artifact.card_quality_score(),
        },
    };
    print!("{}", format_show(artifact, &score));
    Ok(())
}

/// Runs `turbo-zoo scores [--json]`.
pub fn scores(index: &Index, args: &[&str]) -> Result<(), String> {
    let json = match args {
        [] => false,
        ["--json"] => true,
        [other, ..] => return Err(format!("{other}: unknown flag for `turbo-zoo scores`\n{SCORES_USAGE}")),
    };
    let report = index.card_scores();
    if json {
        let out = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        println!("{out}");
    } else {
        print!("{}", format_scores_table(&report));
    }
    Ok(())
}

/// Runs `turbo-zoo card <ref> [--card <README.md>]`, printing the rendered or
/// updated Hugging Face model card Markdown with its computed quality score.
pub fn card(index: &Index, args: &[&str]) -> Result<(), String> {
    let (target, card_path) = parse_ref_and_card(args, "card", CARD_USAGE)?;
    let artifact = index.get(target).map_err(|e| e.to_string())?;
    let cached = load_cached_evidence(artifact);
    let base = cached.as_ref().map(OwnedCardEvidence::as_evidence).unwrap_or_default();
    let rendered = match card_path {
        Some(path) => {
            let md = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
            upsert_score_section_with(artifact, &md, &base).1
        }
        None => {
            if let Some(existing_md) = base.card_markdown {
                upsert_score_section_with(artifact, existing_md, &base).1
            } else {
                let opts = HfCardOptions { evidence: base, ..Default::default() };
                render_hugging_face_card(artifact, &opts).1
            }
        }
    };
    print!("{rendered}");
    Ok(())
}

fn parse_ref_and_card<'a>(
    args: &'a [&'a str],
    subcmd: &str,
    usage: &str,
) -> Result<(&'a str, Option<&'a str>), String> {
    let mut target: Option<&'a str> = None;
    let mut card_path: Option<&'a str> = None;
    let mut at = 0usize;
    while at < args.len() {
        let arg = args[at];
        if arg == "--card" {
            let val = args.get(at + 1).copied().ok_or_else(|| format!("--card needs a file path\n{usage}"))?;
            if card_path.is_some() {
                return Err("--card is given twice".into());
            }
            card_path = Some(val);
            at += 2;
        } else if let Some(val) = arg.strip_prefix("--card=") {
            if val.is_empty() {
                return Err(format!("--card needs a file path\n{usage}"));
            }
            if card_path.is_some() {
                return Err("--card is given twice".into());
            }
            card_path = Some(val);
            at += 1;
        } else if arg.starts_with('-') {
            return Err(format!("{arg}: unknown flag for `turbo-zoo {subcmd}`\n{usage}"));
        } else if target.is_none() {
            target = Some(arg);
            at += 1;
        } else {
            return Err(usage.to_owned());
        }
    }
    let id = target.ok_or_else(|| usage.to_owned())?;
    Ok((id, card_path))
}

fn load_cached_evidence(artifact: &Artifact) -> Option<OwnedCardEvidence> {
    let home = Home::from_env()?;
    OwnedCardEvidence::from_cache_dir(artifact, &home.artifacts()).ok().flatten()
}

/// Formats `turbo-zoo show` output including all five quality score parts.
pub fn format_show(a: &Artifact, score: &CardQualityScore) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "id: {}\nkind: {}\nformat: {}\nversion: {}", a.id, a.kind, a.format, a.version);
    if let Some(rev) = a.active_revision() {
        let _ = writeln!(out, "revision: {} ({})", rev.date, rev.reason);
    } else if !a.revisions.is_empty() {
        let _ = writeln!(out, "revision: none (original release)");
    }
    if let Some(title) = &a.title {
        let _ = writeln!(out, "title: {title}");
    }
    if let Some(desc) = &a.description {
        let _ = writeln!(out, "description: {desc}");
    }
    if let Some(c) = a.component {
        let _ = writeln!(out, "component: {c}");
    }
    if let Some(l) = &a.language {
        let _ = writeln!(out, "language: {l}");
    }
    if let Some(tier) = a.device_tier {
        let _ = writeln!(out, "device_tier: {tier}");
    }
    let _ = writeln!(out, "class: {}", a.class);
    if let Some(b) = &a.bundle {
        let _ = writeln!(out, "type: {} of {} revision {} for {}", a.model_type, b.model, b.revision, b.task);
    }
    let _ = writeln!(out, "license: {} ({})", a.license, a.license_terms);
    for t in &a.trained_on {
        let _ = writeln!(out, "trained on: {} under {} ({})", t.name, t.license, t.license_terms);
    }
    if let Some(attr) = &a.attribution {
        let _ = writeln!(out, "attribution: {attr}");
    }
    for r in a.licences_to_accept(Policy::default()) {
        let _ = writeln!(out, "accept first: {} {}", r.licence, r.text);
    }
    if let Some(o) = &a.origin {
        let _ =
            writeln!(out, "origin: {o} (every file's address lies under it; redirects are followed over HTTPS only)");
    }
    let mut reasons: Vec<LocalOnlyReason> = Vec::new();
    for reason in a.licences().filter_map(Licence::local_only) {
        if !reasons.contains(&reason) {
            let _ = writeln!(out, "local only: {}", reason.terms());
            let _ = writeln!(out, "local only: {}", reason.policy());
            reasons.push(reason);
        }
    }
    for rev in &a.revisions {
        let _ = writeln!(out, "revision history: {} ({})", rev.date, rev.reason);
    }
    let _ = writeln!(out, "quality score: {}/{} (source: {})", score.total, score.max, score.source);
    for p in &score.parts {
        let _ = writeln!(out, "  {}: {}/{} ({}: {})", p.part.name(), p.earned, p.weight, p.part.label(), p.detail);
    }
    for f in &a.files {
        let _ = writeln!(out, "file: {} {} bytes sha256 {} from {}", f.path, f.size, f.sha256, f.url);
        for u in &f.also {
            let _ = writeln!(out, "file: {} also from {u}", f.path);
        }
    }
    out
}

/// Formats the catalog-wide score breakdown table printed by `turbo-zoo scores`.
pub fn format_scores_table(report: &CatalogScoreReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "id\tscore\tmetrics\tlicence_and_data\teval_receipts\thardware_records\trevision_notes");
    for entry in &report.entries {
        let s = &entry.score;
        let _ = writeln!(
            out,
            "{}\t{}/{}\t{}/{}\t{}/{}\t{}/{}\t{}/{}\t{}/{}",
            entry.id,
            s.total,
            s.max,
            s.metrics().earned,
            s.metrics().weight,
            s.licence_and_data().earned,
            s.licence_and_data().weight,
            s.eval_receipts().earned,
            s.eval_receipts().weight,
            s.hardware_records().earned,
            s.hardware_records().weight,
            s.revision_notes().earned,
            s.revision_notes().weight,
        );
    }
    let buckets: Vec<String> = report.histogram.iter().map(|(score, count)| format!("{score}={count}")).collect();
    let whole = report.mean_score_tenths / 10;
    let tenths = report.mean_score_tenths % 10;
    let _ = writeln!(
        out,
        "summary: {} entries, min {}/100, max {}/100, mean {whole}.{tenths}/100 ({})",
        report.total_entries,
        report.min_score,
        report.max_score,
        buckets.join(", "),
    );
    out
}
