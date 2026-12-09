//! The two exposition formats a scrape can ask for (issue #3240): the
//! Prometheus text format 0.0.4 and OpenMetrics 1.0. The sample lines are
//! the same in both; what differs is a family's header (OpenMetrics names
//! a counter family without `_total` and has an `info` type), the spelling
//! of a histogram's `le` bounds, and the closing `# EOF`.

use std::fmt::{Display, Write as _};

/// The exposition format of one scrape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Format {
    /// `text/plain; version=0.0.4`.
    Text,
    /// `application/openmetrics-text; version=1.0.0`.
    OpenMetrics,
}

impl Format {
    /// The Content-Type a scrape in this format is answered with.
    pub(crate) fn content_type(self) -> &'static str {
        match self {
            Format::Text => "text/plain; version=0.0.4; charset=utf-8",
            Format::OpenMetrics => "application/openmetrics-text; version=1.0.0; charset=utf-8",
        }
    }
}

/// A family's type. The name given with it is the sample name: a
/// counter's ends in `_total` and an info's in `_info`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Counter,
    Gauge,
    Histogram,
    /// A constant 1 whose labels carry the facts: an `info` family in
    /// OpenMetrics, a gauge in the text format.
    Info,
}

/// One scrape being written.
pub(crate) struct Expo {
    pub(crate) out: String,
    format: Format,
}

/// A label value with `\` and `"` escaped, and a line break written as
/// `\n`, as both formats say.
pub(crate) fn escaped(v: &str) -> String {
    v.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

impl Expo {
    pub(crate) fn new(format: Format) -> Self {
        Self { out: String::with_capacity(8192), format }
    }

    /// A family's HELP and TYPE lines, ahead of its samples.
    pub(crate) fn family(&mut self, name: &str, kind: Kind, help: &str) {
        let open = self.format == Format::OpenMetrics;
        let (family, kind) = match kind {
            Kind::Counter if open => (name.strip_suffix("_total").unwrap_or(name), "counter"),
            Kind::Counter => (name, "counter"),
            Kind::Gauge => (name, "gauge"),
            Kind::Histogram => (name, "histogram"),
            Kind::Info if open => (name.strip_suffix("_info").unwrap_or(name), "info"),
            Kind::Info => (name, "gauge"),
        };
        let _ = writeln!(self.out, "# HELP {family} {help}");
        let _ = writeln!(self.out, "# TYPE {family} {kind}");
    }

    /// One sample: `labels` is the label list without its braces, empty
    /// for a sample with none.
    pub(crate) fn sample(&mut self, name: &str, labels: &str, value: impl Display) {
        let _ = if labels.is_empty() {
            writeln!(self.out, "{name} {value}")
        } else {
            writeln!(self.out, "{name}{{{labels}}} {value}")
        };
    }

    /// A histogram's bucket, sum and count samples. `buckets[i]` counts
    /// the observations at or under `bounds[i]`.
    pub(crate) fn histogram(
        &mut self,
        name: &str,
        labels: &str,
        bounds: &[f64],
        buckets: &[u64],
        sum: impl Display,
        count: u64,
    ) {
        let sep = if labels.is_empty() { "" } else { "," };
        for (n, &bound) in buckets.iter().zip(bounds) {
            let le = self.bound(bound);
            let _ = writeln!(self.out, "{name}_bucket{{{labels}{sep}le=\"{le}\"}} {n}");
        }
        let _ = writeln!(self.out, "{name}_bucket{{{labels}{sep}le=\"+Inf\"}} {count}");
        self.sample(&format!("{name}_sum"), labels, sum);
        self.sample(&format!("{name}_count"), labels, count);
    }

    /// A bucket bound as its `le` value: OpenMetrics spells a whole
    /// number with its decimal point (`1.0`), the text format without.
    fn bound(&self, bound: f64) -> String {
        if self.format == Format::OpenMetrics && bound.fract() == 0.0 {
            format!("{bound:.1}")
        } else {
            bound.to_string()
        }
    }

    /// The finished scrape; OpenMetrics ends with `# EOF`.
    pub(crate) fn finish(mut self) -> String {
        if self.format == Format::OpenMetrics {
            self.out.push_str("# EOF\n");
        }
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn written(format: Format) -> String {
        let mut e = Expo::new(format);
        e.family("x_calls_total", Kind::Counter, "Calls.");
        e.sample("x_calls_total", "a=\"b\"", 3);
        e.family("x_build_info", Kind::Info, "Build.");
        e.sample("x_build_info", "version=\"1\"", 1);
        e.family("x_rows", Kind::Histogram, "Rows.");
        e.histogram("x_rows", "", &[1.0, 2.5], &[1, 2], 4, 2);
        e.histogram("x_rows", "m=\"n\"", &[1.0], &[0], "0.500000", 1);
        e.finish()
    }

    /// The text format keeps a counter's `_total` in its header, calls an
    /// info a gauge, and writes whole bounds bare.
    #[test]
    fn the_text_format_names_families_by_their_samples() {
        let want = "# HELP x_calls_total Calls.\n# TYPE x_calls_total counter\nx_calls_total{a=\"b\"} 3\n\
                    # HELP x_build_info Build.\n# TYPE x_build_info gauge\nx_build_info{version=\"1\"} 1\n\
                    # HELP x_rows Rows.\n# TYPE x_rows histogram\n\
                    x_rows_bucket{le=\"1\"} 1\nx_rows_bucket{le=\"2.5\"} 2\nx_rows_bucket{le=\"+Inf\"} 2\n\
                    x_rows_sum 4\nx_rows_count 2\n\
                    x_rows_bucket{m=\"n\",le=\"1\"} 0\nx_rows_bucket{m=\"n\",le=\"+Inf\"} 1\n\
                    x_rows_sum{m=\"n\"} 0.500000\nx_rows_count{m=\"n\"} 1\n";
        assert_eq!(written(Format::Text), want);
    }

    /// OpenMetrics names a counter family without `_total` and an info
    /// family without `_info`, writes whole bounds with a decimal point,
    /// and ends with `# EOF`.
    #[test]
    fn openmetrics_strips_the_type_suffix_and_ends_with_eof() {
        let want = "# HELP x_calls Calls.\n# TYPE x_calls counter\nx_calls_total{a=\"b\"} 3\n\
                    # HELP x_build Build.\n# TYPE x_build info\nx_build_info{version=\"1\"} 1\n\
                    # HELP x_rows Rows.\n# TYPE x_rows histogram\n\
                    x_rows_bucket{le=\"1.0\"} 1\nx_rows_bucket{le=\"2.5\"} 2\nx_rows_bucket{le=\"+Inf\"} 2\n\
                    x_rows_sum 4\nx_rows_count 2\n\
                    x_rows_bucket{m=\"n\",le=\"1.0\"} 0\nx_rows_bucket{m=\"n\",le=\"+Inf\"} 1\n\
                    x_rows_sum{m=\"n\"} 0.500000\nx_rows_count{m=\"n\"} 1\n# EOF\n";
        assert_eq!(written(Format::OpenMetrics), want);
    }

    #[test]
    fn label_values_are_escaped() {
        assert_eq!(escaped("a\"b\\c\nd"), "a\\\"b\\\\c\\nd");
    }
}
