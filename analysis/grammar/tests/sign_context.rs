//! Symbolic comparison signs are read in their source context.
use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

/// `> =` and `< =` are `>=` and `<=` with a space inside, in the grammar's
/// sign rules and in `comparison_prefix`, which bounds timestamps and
/// starts a query's time window. A spaced `>` that starts a later line is a
/// quote marker, and a glued `>=` there still compares. A sign binds its
/// operand only across spaces and tabs: an address between them, which the
/// lexer skips, leaves the time unsigned. Where a `<` or `>` before an `=`
/// compares nothing, the `=` stays out of the year, as a query reads it.
#[test]
fn spaced_signs_addresses_and_the_equals_of_a_refused_sign() {
    use turbo_analysis_layers::Relation::{self, After, None as Plain, Since, Until};
    use turbo_grammar::time::comparison_prefix;

    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let mentions = |annotator: &TimeAnnotator, text: &str| -> Vec<(String, Relation)> {
        let times = annotator.find(text, ViewId::SOURCE, Some(reference));
        times.spans.iter().map(|(ix, span)| (text[span.range()].to_owned(), times.get(ix).modifier.relation)).collect()
    };
    for annotator in [TimeAnnotator::english(), TimeAnnotator::spanish()] {
        for (text, want) in [
            ("> = 2019", &[("> = 2019", Since)][..]),
            ("<td> = 2016", &[("2016", Plain)]),
            ("<td> = 2026-07-14T15:00", &[("2026-07-14T15:00", Plain)]),
            ("< =2019", &[("< =2019", Until)]),
            ("x >\t= 2019", &[(">\t= 2019", Since)]),
            ("> = 2026-07-14T15:00", &[("> = 2026-07-14T15:00", Since)]),
            ("mail\n> = 2019", &[("2019", Plain)]),
            ("mail\n>=2016", &[(">=2016", Since)]),
            ("mail\n>=2026-07-14T15:00", &[(">=2026-07-14T15:00", Since)]),
            ("!>= 2016", &[("2016", Plain)]),
            ("<<= 2016", &[("2016", Plain)]),
            ("status > http://x.example/y 2016", &[("2016", Plain)]),
            ("status >= http://x.example/y 2016", &[("2016", Plain)]),
            ("status < http://x.example/y 2016", &[("2016", Plain)]),
            ("status > 2016", &[("> 2016", After)]),
        ] {
            let want: Vec<_> = want.iter().map(|&(s, r)| (s.to_owned(), r)).collect();
            assert_eq!(mentions(&annotator, text), want, "{text:?}");
        }
    }
    assert_eq!(
        mentions(&TimeAnnotator::spanish(), "fecha > http://x.example/y el lunes"),
        [("lunes".to_owned(), Plain)]
    );
    for grammar in [TimeAnnotator::english(), TimeAnnotator::dutch()] {
        for (text, surface) in [
            ("=2019", "=2019"),
            ("café = 2019", "= 2019"),
            ("mail\n> = 2019", "2019"),
            ("!>=2019", "2019"),
            ("!=2019", "2019"),
            ("=\u{2003}2019", "=\u{2003}2019"),
        ] {
            assert_eq!(mentions(&grammar, text), [(surface.to_owned(), Plain)], "{text:?}");
        }
    }
    for (prefix, want) in [
        ("> = ", Some((0, Since))),
        ("x < \t= ", Some((2, Until))),
        ("mail\n>= ", Some((5, Since))),
        ("mail\n> = ", None),
        (">\n= ", None),
        ("> =\n", None),
        ("!> = ", None),
        ("<td> = ", None),
        ("x = ", None),
    ] {
        assert_eq!(comparison_prefix(prefix), want, "{prefix:?}");
    }
}
