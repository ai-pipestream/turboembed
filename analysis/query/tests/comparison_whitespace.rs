//! Comparison words can be separated from each other and from the
//! amount by whitespace of any byte width.

use turbo_query::{OnePassQueryAnalyzer, QueryComparisonOp};

#[test]
fn wide_gaps_keep_the_comparison_and_the_inner_value() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    let analyzer = OnePassQueryAnalyzer::builder().build().unwrap();
    for gap in ["     ", "\t \t \t", "\u{2003}\u{2003}", "\u{a0}\u{a0}\u{a0}"] {
        for (cue, value, op) in [
            ("at least", "$50", Gte),
            ("at most", "2 days", Lte),
            ("under", "2 kilograms", Lt),
            ("over", "$10", Gt),
            ("longer than", "3 hours", Gt),
        ] {
            for query in [format!("{cue}{gap}{value}"), format!("{} {value}", cue.replace(' ', gap))] {
                let plan = analyzer.analyze(&query).unwrap();
                let [filter] = plan.filters.as_slice() else { panic!("{query:?}: {:?}", plan.filters) };
                assert_eq!(filter.comparison, op, "{query:?}");
                assert_eq!(&query[filter.span.range()], query);
                assert_eq!(filter.surface, query);
                assert_eq!(&query[filter.value_span.range()], value);
            }
        }
    }
}

#[test]
fn line_breaks_punctuation_and_intervening_words_break_the_comparison() {
    let analyzer = OnePassQueryAnalyzer::builder().build().unwrap();
    for query in [
        "under     , $50",
        "at     ; least $50",
        "over     budget $50",
        "under \n\n     $50",
        "at\r\nleast $50",
        "under\u{2029}$50",
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        assert_eq!(filter.comparison, QueryComparisonOp::Eq, "{query}");
        assert_eq!(filter.surface, "$50", "{query}");
    }
}
