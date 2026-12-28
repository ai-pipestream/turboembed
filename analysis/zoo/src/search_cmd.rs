//! `turbo-zoo search`: query, filter, facet, and page the local index from
//! the command line.

use std::fmt::Display;
use std::fmt::Write as _;

use turbo_zoo::{
    Component, DeviceTier, FacetCount, Index, Language, LicenceClass, SearchQuery, SearchResults, ZooTask,
};

pub const SEARCH_USAGE: &str = "\
usage: turbo-zoo [--index <zoo.json>] search [<query>...] [options]
  --component <COMPONENT_*|name>   filter by component (e.g. COMPONENT_POS or pos)
  --language, --lang <tag>         filter by language tag (e.g. en, es, mul)
  --class, --licence <CLASS_*|name>
                                   filter by licence class (e.g. CLASS_PERMISSIVE or permissive)
  --task <TASK_*|name>             filter by task (e.g. TASK_EMBED or embed)
  --device, --device-tier <TIER_*|name>
                                   filter by device tier (e.g. TIER_CPU or cpu)
  --limit <n>                      page size, at least 1 (default 20)
  --offset <n>                     zero-based result offset (default 0)
  --all-revisions                  include superseded artifact revisions
  --json                           print structured JSON results and facets";

/// Parsed command-line options for `turbo-zoo search`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchCommand {
    pub query: SearchQuery,
    pub json: bool,
}

#[derive(Default)]
struct ParseState {
    query: SearchQuery,
    seen_limit: bool,
    seen_offset: bool,
    seen_all_revisions: bool,
    json: bool,
}

/// Runs `turbo-zoo search` over `index` and prints the formatted output.
pub fn run(index: &Index, args: &[&str]) -> Result<(), String> {
    let cmd = parse_args(args)?;
    let results = index.search(&cmd.query);
    if cmd.json {
        let out = serde_json::to_string_pretty(&results).map_err(|e| e.to_string())?;
        println!("{out}");
    } else {
        print!("{}", format_human(&results));
    }
    Ok(())
}

/// Parses `args` after the `search` subcommand name.
pub fn parse_args(args: &[&str]) -> Result<SearchCommand, String> {
    let mut state = ParseState::default();
    let mut words: Vec<&str> = Vec::new();
    let mut positional_only = false;
    let mut at = 0usize;

    while at < args.len() {
        let arg = args[at];
        if positional_only {
            words.push(arg);
            at += 1;
        } else if arg == "--" {
            positional_only = true;
            at += 1;
        } else if !arg.starts_with('-') || arg == "-" {
            words.push(arg);
            at += 1;
        } else {
            at = apply_flag(&mut state, args, at)?;
        }
    }

    state.query.text = words.join(" ");
    Ok(SearchCommand { query: state.query, json: state.json })
}

fn apply_flag(state: &mut ParseState, args: &[&str], at: usize) -> Result<usize, String> {
    let (flag, inline_val) = match args[at].split_once('=') {
        Some((f, v)) if f.starts_with("--") => (f, Some(v)),
        _ => (args[at], None),
    };
    match flag {
        "--all-revisions" => {
            reject_inline_value(flag, inline_val)?;
            set_bool(&mut state.seen_all_revisions, flag)?;
            state.query.all_revisions = true;
            Ok(at + 1)
        }
        "--json" => {
            reject_inline_value(flag, inline_val)?;
            set_bool(&mut state.json, flag)?;
            Ok(at + 1)
        }
        "--component" => {
            let (val, next) = take_value(args, at, flag, inline_val)?;
            set_once(&mut state.query.component, "--component", parse_component(val)?)?;
            Ok(next)
        }
        "--language" | "--lang" => {
            let (val, next) = take_value(args, at, flag, inline_val)?;
            set_once(&mut state.query.language, "--language", val.parse::<Language>()?)?;
            Ok(next)
        }
        "--class" | "--licence" | "--license" | "--licence-class" | "--license-class" => {
            let (val, next) = take_value(args, at, flag, inline_val)?;
            set_once(&mut state.query.licence_class, "--class", parse_licence_class(val)?)?;
            Ok(next)
        }
        "--task" => {
            let (val, next) = take_value(args, at, flag, inline_val)?;
            set_once(&mut state.query.task, "--task", parse_task(val)?)?;
            Ok(next)
        }
        "--device" | "--device-tier" => {
            let (val, next) = take_value(args, at, flag, inline_val)?;
            set_once(&mut state.query.device_tier, "--device", parse_device_tier(val)?)?;
            Ok(next)
        }
        "--limit" => {
            let (val, next) = take_value(args, at, flag, inline_val)?;
            set_bool(&mut state.seen_limit, "--limit")?;
            let n = parse_usize(flag, val)?;
            if n == 0 {
                return Err("--limit must be at least 1".into());
            }
            state.query.limit = n;
            Ok(next)
        }
        "--offset" => {
            let (val, next) = take_value(args, at, flag, inline_val)?;
            set_bool(&mut state.seen_offset, "--offset")?;
            state.query.offset = parse_usize(flag, val)?;
            Ok(next)
        }
        _ => Err(format!("{flag}: unknown flag for `turbo-zoo search`\n{SEARCH_USAGE}")),
    }
}

/// Formats `results` for terminal output, including page bounds, matched
/// items, and unpaged facet counts.
pub fn format_human(results: &SearchResults<'_>) -> String {
    let mut out = String::new();
    if results.total == 0 {
        let _ = writeln!(out, "0 results");
    } else if results.items.is_empty() {
        let _ = writeln!(out, "showing 0 of {} results (offset {})", results.total, results.offset);
    } else {
        let first = results.offset + 1;
        let last = results.offset + results.items.len();
        let _ = writeln!(out, "showing {first}..{last} of {} results", results.total);
    }

    for a in &results.items {
        let lang = a.language.as_ref().map_or("-", Language::as_str);
        let comp = a.component.map_or_else(|| a.kind.name(), Component::name);
        let task = a.zoo_task().map_or("-", ZooTask::name);
        let tier = a.effective_device_tier().map_or("-", DeviceTier::name);
        let _ = writeln!(out, "{}\t{}\t{lang}\t{comp}\t{task}\t{tier}\t{}", a.id, a.class, a.display_version());
        let _ = writeln!(out, "  {}: {}", a.effective_title(), a.summary_description());
    }

    let _ = writeln!(out, "facets:");
    write_facet_line(&mut out, "component", &results.facets.component);
    write_facet_line(&mut out, "language", &results.facets.language);
    write_facet_line(&mut out, "class", &results.facets.licence_class);
    write_facet_line(&mut out, "task", &results.facets.task);
    write_facet_line(&mut out, "device", &results.facets.device_tier);
    out
}

fn write_facet_line<T: Display>(out: &mut String, label: &str, buckets: &[FacetCount<T>]) {
    if buckets.is_empty() {
        let _ = writeln!(out, "  {label}: none");
        return;
    }
    let joined = buckets.iter().map(|b| format!("{}={}", b.value, b.count)).collect::<Vec<_>>().join(", ");
    let _ = writeln!(out, "  {label}: {joined}");
}

fn take_value<'a>(
    args: &'a [&'a str],
    at: usize,
    flag: &str,
    inline_val: Option<&'a str>,
) -> Result<(&'a str, usize), String> {
    if let Some(v) = inline_val {
        return Ok((v, at + 1));
    }
    let val = args.get(at + 1).copied().ok_or_else(|| format!("{flag} needs a value\n{SEARCH_USAGE}"))?;
    Ok((val, at + 2))
}

fn reject_inline_value(flag: &str, inline_val: Option<&str>) -> Result<(), String> {
    if inline_val.is_some() {
        return Err(format!("{flag} takes no value\n{SEARCH_USAGE}"));
    }
    Ok(())
}

fn set_bool(slot: &mut bool, flag: &str) -> Result<(), String> {
    if *slot {
        return Err(format!("{flag} is given twice"));
    }
    *slot = true;
    Ok(())
}

fn set_once<T>(slot: &mut Option<T>, flag: &str, val: T) -> Result<(), String> {
    if slot.is_some() {
        return Err(format!("{flag} is given twice"));
    }
    *slot = Some(val);
    Ok(())
}

fn parse_usize(flag: &str, raw: &str) -> Result<usize, String> {
    raw.parse::<usize>().map_err(|_| format!("{flag}: {raw:?} is not a non-negative integer"))
}

fn normalize_enum_token(raw: &str, prefix: &str) -> String {
    let upper = raw.trim().replace('-', "_").to_ascii_uppercase();
    if upper.starts_with(prefix) { upper } else { format!("{prefix}{upper}") }
}

fn parse_prefixed<T: std::str::FromStr>(raw: &str, prefix: &str, what: &str) -> Result<T, String> {
    if raw.trim().is_empty() {
        return Err(format!("{raw:?} is not {what}"));
    }
    normalize_enum_token(raw, prefix).parse::<T>().map_err(|_| format!("{raw:?} is not {what}"))
}

fn parse_component(raw: &str) -> Result<Component, String> {
    parse_prefixed(raw, "COMPONENT_", "a component")
}

fn parse_licence_class(raw: &str) -> Result<LicenceClass, String> {
    parse_prefixed(raw, "CLASS_", "a licence class")
}

fn parse_task(raw: &str) -> Result<ZooTask, String> {
    parse_prefixed(raw, "TASK_", "a task")
}

fn parse_device_tier(raw: &str) -> Result<DeviceTier, String> {
    parse_prefixed(raw, "TIER_", "a device tier")
}
