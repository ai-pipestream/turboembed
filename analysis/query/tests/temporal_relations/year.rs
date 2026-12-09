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

/// `> =` and `< =` reach the window as `>=` and `<=` do. A spaced `>` at
/// the start of a quoted line, and a sign with an address before its time,
/// leave the time a plain range; a glued `>=` there still compares.
#[test]
fn spaced_inclusive_signs_reach_the_window() {
    use QueryComparisonOp::{Gte, Lt, Range};
    use Relation::{None as Plain, Since, Until};
    let (y2016, y2017) = (local("2016-01-01T00:00"), local("2017-01-01T00:00"));
    check(&[
        ("> = 2016", Gte, y2016, None, Since),
        ("< =2016", Lt, None, y2017, Until),
        (">\t= tomorrow", Gte, local("2026-07-15T00:00"), None, Since),
    ]);
    let analyzer = on_2026_07_14();
    for (query, surface, op, start, end, relation) in [
        ("flights > = 2016", "> = 2016", Gte, y2016, None, Since),
        ("mail\n> = 2016", "2016", Range, y2016, y2017, Plain),
        ("mail\n>=2016", ">=2016", Gte, y2016, None, Since),
        ("status > http://x.example/y 2016", "2016", Range, y2016, y2017, Plain),
    ] {
        assert_eq!(row(&analyzer, query), (surface.to_owned(), op, start, end, relation), "{query:?}");
    }
}
