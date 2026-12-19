//! The year of a dotted date cannot count toward the next length.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(iso: &str) -> Option<i64> {
    Some(DateTime::parse(iso).unwrap().local_seconds())
}

#[test]
fn a_dotted_date_and_a_fractional_move_keep_both_spans() {
    for language in ["en", "es", "nl"] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .with_default_language(language)
            .build()
            .unwrap();
        for (prefix, day, from, until) in [
            ("$", "2.1.2026", "2026-01-02T00:00:00", "2026-01-03T00:00:00"),
            ("€", "2.1.2026", "2026-01-02T00:00:00", "2026-01-03T00:00:00"),
            ("$", "2.1.26", "2026-01-02T00:00:00", "2026-01-03T00:00:00"),
            ("€", "02.01.2026", "2026-01-02T00:00:00", "2026-01-03T00:00:00"),
            ("£", "31.12.2026", "2026-12-31T00:00:00", "2027-01-01T00:00:00"),
            ("", "2.1.2026", "2026-01-02T00:00:00", "2026-01-03T00:00:00"),
        ] {
            for tail in ["½ hour ago", "1/2 hour ago", "half hour ago"] {
                let query = format!("{prefix}{day} {tail}");
                let plan = analyzer.analyze(&query).unwrap();
                assert_eq!(plan.filters.len(), 2, "{language} {query}: {:?}", plan.filters);
                assert!(plan.free_text.is_empty(), "{language} {query}: {:?}", plan.free_text);
                for (filter, (surface, start, end)) in
                    plan.filters.iter().zip([(day, from, until), (tail, "2026-07-13T23:30:00", "2026-07-14T00:30:00")])
                {
                    assert_eq!(filter.surface, surface, "{language} {query}");
                    assert_eq!(&query[filter.span.range()], surface, "{language} {query}");
                    assert_eq!(filter.comparison, QueryComparisonOp::Range);
                    let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                        panic!("{language} {query}: {filter:?}");
                    };
                    assert_eq!(
                        (t.start_epoch_seconds, t.end_epoch_seconds),
                        (local(start), local(end)),
                        "{language} {query}"
                    );
                }
            }
        }
    }
}

#[test]
fn each_dotted_date_keeps_its_year() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let query = "$2.1.2026 ½ hour ago $3.1.2026 1/2 hour ago";
    let plan = analyzer.analyze(query).unwrap();
    let spans: Vec<_> = plan.filters.iter().map(|f| &query[f.span.range()]).collect();
    assert_eq!(spans, ["2.1.2026", "½ hour ago", "3.1.2026", "1/2 hour ago"]);
}
