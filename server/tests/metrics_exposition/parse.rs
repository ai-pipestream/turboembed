//! A strict reader of the two exposition formats, for the scrape tests:
//! the Prometheus text format 0.0.4 and OpenMetrics 1.0, held to the
//! shape the server writes (every family has its HELP and TYPE lines, in
//! that order, once, ahead of its samples). It refuses what a lenient
//! scraper would let through, so a line that only happens to parse fails
//! here first.

use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub name: String,
    pub labels: Vec<(String, String)>,
    pub value: f64,
}

impl Sample {
    pub fn label(&self, name: &str) -> Option<&str> {
        self.labels.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Family {
    pub name: String,
    pub kind: String,
    pub samples: Vec<Sample>,
}

fn is_name(s: &str, colon: bool) -> bool {
    let ok = |c: char, first: bool| {
        c == '_' || c.is_ascii_alphabetic() || (colon && c == ':') || (!first && c.is_ascii_digit())
    };
    !s.is_empty() && s.chars().enumerate().all(|(i, c)| ok(c, i == 0))
}

/// `k="v",k2="v2"` with only the escapes `\\`, `\"` and `\n`.
fn labels(mut s: &str) -> Result<Vec<(String, String)>, String> {
    let mut out: Vec<(String, String)> = Vec::new();
    while !s.is_empty() {
        let (key, rest) = s.split_once("=\"").ok_or_else(|| format!("label without =\": {s}"))?;
        if !is_name(key, false) || out.iter().any(|(k, _)| k == key) {
            return Err(format!("bad or repeated label name {key:?}"));
        }
        let (mut value, mut chars, mut end) = (String::new(), rest.char_indices(), None);
        while let Some((i, c)) = chars.next() {
            match c {
                '"' => {
                    end = Some(i);
                    break;
                }
                '\\' => match chars.next() {
                    Some((_, '\\')) => value.push('\\'),
                    Some((_, '"')) => value.push('"'),
                    Some((_, 'n')) => value.push('\n'),
                    other => return Err(format!("bad escape {other:?} in {rest}")),
                },
                '\n' => return Err("raw line break in a label value".into()),
                c => value.push(c),
            }
        }
        let end = end.ok_or_else(|| format!("unterminated label value: {rest}"))?;
        out.push((key.to_owned(), value));
        s = match &rest[end + 1..] {
            "" => "",
            more => {
                more.strip_prefix(',').filter(|m| !m.is_empty()).ok_or_else(|| format!("junk after a label: {more}"))?
            }
        };
    }
    Ok(out)
}

fn sample(line: &str) -> Result<Sample, String> {
    let (series, value) = line.rsplit_once(' ').ok_or_else(|| format!("no value: {line}"))?;
    let (name, labels) = match series.split_once('{') {
        Some((name, rest)) => {
            (name, labels(rest.strip_suffix('}').ok_or_else(|| format!("no closing brace: {line}"))?)?)
        }
        None => (series, Vec::new()),
    };
    if !is_name(name, true) {
        return Err(format!("bad sample name: {line}"));
    }
    if value.is_empty() || value.contains(char::is_whitespace) {
        return Err(format!("bad value: {line}"));
    }
    let value = value.parse::<f64>().map_err(|_| format!("value is not a number: {line}"))?;
    Ok(Sample { name: name.to_owned(), labels, value })
}

/// Checks one histogram family: per label set, buckets in rising `le`
/// order with rising counts, a last `+Inf` bucket equal to the count,
/// and a sum.
fn histogram(family: &Family, open: bool) -> Result<(), String> {
    let name = &family.name;
    let key = |s: &Sample| -> Vec<(String, String)> { s.labels.iter().filter(|(k, _)| k != "le").cloned().collect() };
    let mut seen = Vec::new();
    for s in &family.samples {
        if !seen.contains(&key(s)) {
            seen.push(key(s));
        }
    }
    for set in seen {
        let of = |suffix: &str| -> Vec<&Sample> {
            family.samples.iter().filter(|s| s.name == format!("{name}{suffix}") && key(s) == set).collect()
        };
        let (buckets, sums, counts) = (of("_bucket"), of("_sum"), of("_count"));
        if sums.len() != 1 || counts.len() != 1 || buckets.is_empty() {
            return Err(format!("{name}{set:?}: needs buckets, one sum and one count"));
        }
        let (mut last_bound, mut last_count) = (f64::NEG_INFINITY, 0.0);
        for b in &buckets {
            if b.labels.last().map(|(k, _)| k.as_str()) != Some("le") {
                return Err(format!("{name}: a bucket's last label must be le"));
            }
            let le = b.label("le").unwrap();
            let bound =
                if le == "+Inf" { f64::INFINITY } else { le.parse().map_err(|_| format!("{name}: le {le}"))? };
            if open && bound.is_finite() && bound.fract() == 0.0 && !le.contains('.') {
                return Err(format!("{name}: OpenMetrics spells the bound {le} with a decimal point"));
            }
            if bound <= last_bound || b.value < last_count {
                return Err(format!("{name}{set:?}: buckets must rise, at le={le}"));
            }
            (last_bound, last_count) = (bound, b.value);
        }
        if last_bound != f64::INFINITY || last_count != counts[0].value {
            return Err(format!("{name}{set:?}: the last bucket must be +Inf and equal the count"));
        }
    }
    Ok(())
}

/// Reads a scrape, `open` for OpenMetrics.
pub fn parse(body: &str, open: bool) -> Result<Vec<Family>, String> {
    let body = body.strip_suffix('\n').ok_or("the scrape does not end with a line break")?;
    let mut lines: Vec<&str> = body.split('\n').collect();
    if open && lines.pop() != Some("# EOF") {
        return Err("an OpenMetrics scrape must end with # EOF".into());
    }
    let mut families: Vec<Family> = Vec::new();
    let mut series = HashSet::new();
    let mut helped: Option<&str> = None;
    for line in lines {
        if line.is_empty() || line.trim_end() != line || line.contains('\r') {
            return Err(format!("empty line or stray whitespace: {line:?}"));
        }
        if let Some(rest) = line.strip_prefix("# HELP ") {
            let (name, help) = rest.split_once(' ').ok_or_else(|| format!("HELP without text: {line}"))?;
            if helped.is_some() || help.is_empty() || !is_name(name, true) {
                return Err(format!("misplaced or malformed HELP: {line}"));
            }
            helped = Some(name);
        } else if let Some(rest) = line.strip_prefix("# TYPE ") {
            let (name, kind) = rest.split_once(' ').ok_or_else(|| format!("TYPE without a type: {line}"))?;
            if helped.take() != Some(name) || families.iter().any(|f| f.name == name) {
                return Err(format!("a TYPE must follow its own HELP, once per family: {line}"));
            }
            let known = matches!(kind, "counter" | "gauge" | "histogram") || (open && kind == "info");
            let named = match (kind, open) {
                ("counter", false) => name.ends_with("_total"),
                ("counter", true) => !name.ends_with("_total"),
                ("info", _) => !name.ends_with("_info"),
                _ => true,
            };
            if !known || !named {
                return Err(format!("unknown type or a family name against its type: {line}"));
            }
            families.push(Family { name: name.to_owned(), kind: kind.to_owned(), samples: Vec::new() });
        } else if line.starts_with('#') {
            return Err(format!("unexpected comment: {line}"));
        } else {
            let s = sample(line)?;
            let family = families
                .last_mut()
                .filter(|_| helped.is_none())
                .ok_or_else(|| format!("sample before its TYPE: {line}"))?;
            let base = &family.name;
            let belongs = match (family.kind.as_str(), open) {
                ("counter", true) => s.name == format!("{base}_total"),
                ("info", _) => s.name == format!("{base}_info") && s.value == 1.0,
                ("histogram", _) => ["_bucket", "_sum", "_count"].iter().any(|x| s.name == format!("{base}{x}")),
                _ => s.name == *base,
            };
            if !belongs {
                return Err(format!("{} is not a sample of the {} {base}", s.name, family.kind));
            }
            if family.kind == "counter" && !(s.value.is_finite() && s.value >= 0.0) {
                return Err(format!("a counter is finite and not negative: {line}"));
            }
            if !series.insert((s.name.clone(), s.labels.clone())) {
                return Err(format!("series written twice: {line}"));
            }
            family.samples.push(s);
        }
    }
    if helped.is_some() {
        return Err("a HELP with no TYPE".into());
    }
    for family in families.iter().filter(|f| f.kind == "histogram") {
        histogram(family, open)?;
    }
    Ok(families)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = "# HELP a_total A.\n# TYPE a_total counter\na_total{x=\"1\",y=\"q\\\"\\\\\\n\"} 3\n\
        # HELP h H.\n# TYPE h histogram\nh_bucket{le=\"1\"} 1\nh_bucket{le=\"+Inf\"} 2\nh_sum 1.5\nh_count 2\n";

    #[test]
    fn a_well_formed_scrape_reads() {
        let families = parse(GOOD, false).unwrap();
        assert_eq!(families.len(), 2);
        assert_eq!(families[0].samples[0].label("y"), Some("q\"\\\n"));
        assert_eq!(families[1].samples[3].value, 2.0);
    }

    /// Each malformed scrape is refused: the reader is not lenient.
    #[test]
    fn malformed_scrapes_are_refused() {
        for (why, bad) in [
            ("no final line break", GOOD.trim_end().to_owned()),
            ("blank line", GOOD.replace("# HELP h", "\n# HELP h")),
            ("sample before TYPE", "a_total 1\n".to_owned()),
            ("TYPE without HELP", "# TYPE a_total counter\na_total 1\n".to_owned()),
            ("family twice", format!("{GOOD}# HELP a_total A.\n# TYPE a_total counter\n")),
            ("series twice", GOOD.replace("h_sum 1.5\n", "h_sum 1.5\nh_sum 1.5\n")),
            ("foreign sample", GOOD.replace("h_count 2", "g_count 2")),
            ("counter without _total", GOOD.replace("a_total", "a")),
            ("bad escape", GOOD.replace("q\\\"", "q\\t")),
            ("trailing comma", GOOD.replace("y=\"q\\\"\\\\\\n\"}", "y=\"q\",}")),
            ("repeated label", GOOD.replace("y=", "x=")),
            ("timestamp", GOOD.replace("} 3", "} 3 1700000000")),
            ("falling buckets", GOOD.replace("le=\"1\"} 1", "le=\"1\"} 5")),
            ("no +Inf", GOOD.replace("h_bucket{le=\"+Inf\"} 2\n", "")),
            ("+Inf is not the count", GOOD.replace("h_count 2", "h_count 3")),
            ("negative counter", GOOD.replace("} 3", "} -3")),
            ("EOF in the text format", format!("{GOOD}# EOF\n")),
        ] {
            assert!(parse(&bad, false).is_err(), "{why} was let through:\n{bad}");
        }
    }

    #[test]
    fn openmetrics_has_its_own_rules() {
        let open = "# HELP a A.\n# TYPE a counter\na_total 3\n# HELP b B.\n# TYPE b info\nb_info{v=\"1\"} 1\n\
            # HELP h H.\n# TYPE h histogram\nh_bucket{le=\"1.0\"} 1\nh_bucket{le=\"+Inf\"} 1\nh_sum 1\nh_count 1\n# EOF\n";
        assert_eq!(parse(open, true).unwrap().len(), 3);
        for (why, bad) in [
            ("no EOF", open.replace("# EOF\n", "")),
            (
                "counter family with _total",
                open.replace("# HELP a A.\n# TYPE a counter", "# HELP a_total A.\n# TYPE a_total counter"),
            ),
            ("counter sample without _total", open.replace("a_total 3", "a 3")),
            ("bare whole bound", open.replace("le=\"1.0\"", "le=\"1\"")),
            ("info that is not 1", open.replace("} 1\n# HELP h", "} 2\n# HELP h")),
        ] {
            assert!(parse(&bad, true).is_err(), "{why} was let through:\n{bad}");
        }
        assert!(parse(open, false).is_err(), "the text format has no info type and no EOF");
    }
}
