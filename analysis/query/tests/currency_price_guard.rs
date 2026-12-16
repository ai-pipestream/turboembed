//! A number right after a currency symbol (`$`, `€`, `£`, `¥`, etc.) is a
//! price and never the whole part of a following fractional length. Suffix
//! prices (`5$`, `5€`) stay separate the same way, while a bare number (`5 ½
//! hour ago`) still reads as a mixed-number length.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

#[derive(Debug, PartialEq)]
enum Kind {
    Money(String, f64),
    Temporal(String, QueryComparisonOp, Option<i64>, Option<i64>),
    Duration(String, Option<i64>),
    Other(String),
}

fn kinds(a: &OnePassQueryAnalyzer, query: &str) -> (Vec<Kind>, String) {
    let plan = a.analyze(query).unwrap();
    let out = plan
        .filters
        .iter()
        .map(|f| match &f.payload {
            StructuredFilterPayload::Money { amount_f64, .. } => Kind::Money(f.surface.clone(), *amount_f64),
            StructuredFilterPayload::Temporal(t)
                if t.start_epoch_seconds.is_none() && t.end_epoch_seconds.is_none() =>
            {
                Kind::Duration(f.surface.clone(), t.duration_ms)
            }
            StructuredFilterPayload::Temporal(t) => {
                Kind::Temporal(f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
            }
            _ => Kind::Other(f.surface.clone()),
        })
        .collect();
    (out, plan.free_text)
}

#[test]
fn currency_prefix_and_suffix_keep_price_separate_from_half_hour_in_english() {
    let half_ago = (Some(local("2026-07-13T23:30:00")), Some(local("2026-07-14T00:30:00")));
    for lang in ["en", "es", "nl"] {
        let a = analyzer(lang);
        for (query, price, time_surface) in [
            ("$5 ½ hour ago", "$5", "½ hour ago"),
            ("€5 ½ hour ago", "€5", "½ hour ago"),
            ("£5 ½ hour ago", "£5", "½ hour ago"),
            ("¥5 ½ hour ago", "¥5", "½ hour ago"),
            ("€5 1/2 hour ago", "€5", "1/2 hour ago"),
            ("£5 1/2 hour ago", "£5", "1/2 hour ago"),
            ("5$ ½ hour ago", "5$", "½ hour ago"),
            ("5€ ½ hour ago", "5€", "½ hour ago"),
            ("5€ 1/2 hour ago", "5€", "1/2 hour ago"),
        ] {
            let (got, free) = kinds(&a, query);
            let want = vec![
                Kind::Money(price.into(), 5.0),
                Kind::Temporal(time_surface.into(), QueryComparisonOp::Range, half_ago.0, half_ago.1),
            ];
            assert_eq!((got, free), (want, String::new()), "{lang} {query:?}");
        }
    }
}

#[test]
fn currency_prefix_and_suffix_keep_price_separate_in_spanish_and_dutch() {
    let es = analyzer("es");
    let half_ago = (Some(local("2026-07-13T23:30:00")), Some(local("2026-07-14T00:30:00")));
    for (query, price) in [("€5 ½ hora atrás", "€5"), ("£5 ½ hora atrás", "£5"), ("5€ ½ hora atrás", "5€")]
    {
        let (got, free) = kinds(&es, query);
        let want = vec![Kind::Money(price.into(), 5.0), Kind::Duration("½ hora".into(), Some(1_800_000))];
        assert_eq!((got, free), (want, "atrás".into()), "es {query:?}");
    }
    for (query, price) in [("€5 hace ½ hora", "€5"), ("£5 hace ½ hora", "£5")] {
        let (got, free) = kinds(&es, query);
        let want = vec![
            Kind::Money(price.into(), 5.0),
            Kind::Temporal("hace ½ hora".into(), QueryComparisonOp::Range, half_ago.0, half_ago.1),
        ];
        assert_eq!((got, free), (want, String::new()), "es {query:?}");
    }

    let nl = analyzer("nl");
    for (query, price) in [("5$ ½ uur geleden", "5$"), ("5€ ½ uur geleden", "5€")] {
        let (got, free) = kinds(&nl, query);
        let want = vec![
            Kind::Money(price.into(), 5.0),
            Kind::Temporal("½ uur geleden".into(), QueryComparisonOp::Range, half_ago.0, half_ago.1),
        ];
        assert_eq!((got, free), (want, String::new()), "nl {query:?}");
    }
}

#[test]
fn bare_mixed_number_without_currency_still_reads_five_and_a_half_hours() {
    let five_half_ago = (Some(local("2026-07-13T18:30:00")), Some(local("2026-07-13T19:30:00")));
    for lang in ["en", "es", "nl"] {
        let a = analyzer(lang);
        for query in ["5 ½ hour ago", "5 1/2 hour ago"] {
            let (got, free) = kinds(&a, query);
            let want = vec![Kind::Temporal(query.into(), QueryComparisonOp::Range, five_half_ago.0, five_half_ago.1)];
            assert_eq!((got, free), (want, String::new()), "{lang} {query:?}");
        }
    }
}
