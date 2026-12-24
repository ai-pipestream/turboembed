//! Calendar evidence stays in source coordinates when another phrase
//! splits a time window or excludes a priced number from a duration.
use turbo_query::{Date, OnePassQueryAnalyzer};

#[test]
fn an_inverted_pair_cannot_disturb_a_counted_range_or_a_price() {
    for (lang, pair, control, surfaces) in [
        ("en", "july 31 to 2", "1.5 to 3 months from today to 2026-08-01", &["from today", "2026-08-01"][..]),
        (
            "es",
            "del 31 al 2 de julio de 2026",
            "de 1,5 a 3 meses desde ahora hasta mañana",
            &["desde ahora hasta mañana"],
        ),
        ("nl", "van 31 tot 2 juli", "1,5 tot 3 maanden na nu tot volgende week", &["nu tot volgende week"]),
        ("en", "july 31 to 2", "€5 ½ hour ago", &["€5", "½ hour ago"]),
    ] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(lang)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let baseline = analyzer.analyze(control).unwrap();
        assert_eq!(baseline.filters.iter().map(|f| f.surface.as_str()).collect::<Vec<_>>(), surfaces);
        let residual = match lang {
            "en" => "july 31 2",
            "es" => "31 2 julio 2026",
            _ => "31 2 juli",
        };
        for (text, free) in [
            (format!("{control}; {pair}"), format!("{} {residual}", baseline.free_text)),
            (format!("{pair}; {control}"), format!("{residual} {}", baseline.free_text)),
        ] {
            let plan = analyzer.analyze(&text).unwrap();
            assert_eq!(plan.filters.len(), baseline.filters.len(), "{text}: {:?}", plan.filters);
            let offset = text.find(control).unwrap();
            for (f, expected) in plan.filters.iter().zip(&baseline.filters) {
                assert_eq!(f.span.start as usize, offset + expected.span.start as usize, "{text}");
                assert_eq!(&text[f.span.range()], expected.surface, "{text}");
                assert_eq!(&text[f.value_span.range()], &control[expected.value_span.range()], "{text}");
                assert_eq!(f.comparison, expected.comparison, "{text}");
                assert_eq!(f.payload, expected.payload, "{text}");
            }
            assert_eq!(plan.free_text, free.trim(), "{text}");
        }
    }
}
