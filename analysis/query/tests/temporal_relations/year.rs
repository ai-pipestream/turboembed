use super::*;

#[test]
fn a_year_with_an_equals_sign_keeps_its_whole_surface() {
    use QueryComparisonOp::Range;
    use Relation::None as Plain;
    let start = local("2019-01-01T00:00");
    let end = local("2020-01-01T00:00");
    for lang in ["en", "nl"] {
        let analyzer = OnePassQueryAnalyzer::builder().with_default_language(lang).build().unwrap();
        for (query, surface) in [
            ("=2019", "=2019"),
            ("café = 2019", "= 2019"),
            ("mail\n> = 2019", "2019"),
            ("!>=2019", "2019"),
            ("≤ = 2019", "2019"),
            ("≥ = 2019", "2019"),
            ("⩽ = 2019", "2019"),
            ("⩾ = 2019", "2019"),
            ("!=2019", "2019"),
            ("=\u{2003}2019", "=\u{2003}2019"),
        ] {
            assert_eq!(row(&analyzer, query), (surface.into(), Range, start, end, Plain), "{lang} {query:?}");
        }
    }
}
