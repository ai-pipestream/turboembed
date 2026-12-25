//! Sign guards the Spanish grammar and the query filter step share: a
//! comparison sign that is part of another operator, or that sits across
//! a line break from its clock, bounds nothing in either reader, for a
//! clock on its own and for a clock after a weekday.

use turbo_analysis::ViewId;
use turbo_analysis_layers::Relation;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

#[test]
fn weekday_and_standalone_clocks_share_sign_guards_in_both_readers() {
    use QueryComparisonOp::{Gt, Gte, Range};
    use Relation::{After, None as Plain, Since};

    type FilterRow<'a> = (&'a str, QueryComparisonOp, Relation);

    let reference = Date::new(2026, 7, 14).unwrap();
    let analyzer = OnePassQueryAnalyzer::builder().with_reference_date(reference).build().unwrap();
    let reference = DateTime::midnight(reference);
    let grammar = TimeAnnotator::spanish().with_reference(reference);
    let cases: &[(&str, &[FilterRow<'_>])] = &[
        ("|> las 15:00", &[("15:00", Range, Plain)]),
        ("+> las 15:00", &[("15:00", Range, Plain)]),
        ("%> las 15:00", &[("15:00", Range, Plain)]),
        ("lunes |> las 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("lunes +> las 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("lunes %> las 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("lunes |> las 3", &[("lunes", Range, Plain), ("3", Range, Plain)]),
        ("turno >\nlas 15:00", &[("15:00", Range, Plain)]),
        ("lunes >\nlas 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("texto\n> las 15:00", &[("15:00", Range, Plain)]),
        ("texto\n> las 15:00 del lunes", &[("15:00 del lunes", Range, Plain)]),
        ("lunes\n> las 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("> las 15:00\n> las 16:00", &[("> las 15:00", Gt, After), ("16:00", Range, Plain)]),
        ("lunes > las 15:00", &[("lunes > las 15:00", Gt, After)]),
        ("lunes >= las 15:00", &[("lunes >= las 15:00", Gte, Since)]),
    ];
    for &(query, want) in cases {
        let plan = analyzer.analyze(query).unwrap();
        let got_query: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => Some((f.surface.as_str(), f.comparison, t.modifier.relation)),
                _ => None,
            })
            .collect();
        assert_eq!(got_query, want, "query: {query:?}");

        let times = grammar.find(query, ViewId::SOURCE, Some(reference));
        let got_grammar: Vec<_> =
            times.spans.iter().map(|(i, sp)| (&query[sp.range()], times.get(i).modifier.relation)).collect();
        let want_grammar: Vec<_> = want.iter().map(|&(s, _, r)| (s, r)).collect();
        assert_eq!(got_grammar, want_grammar, "grammar: {query:?}");
    }

    // English `moded_date` must not wrap a rejected sign across a line break either.
    for (query, want) in [
        ("monday >\n3pm", vec![("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday\n> 3pm", vec![("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday > 3pm", vec![("monday > 3pm", Gt, After)]),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => Some((f.surface.as_str(), f.comparison, t.modifier.relation)),
                _ => None,
            })
            .collect();
        assert_eq!(got, want, "en: {query:?}");
    }
}

/// An orphan combining mark before a Spanish article has no base letter to
/// fold onto, so both the query analyzer and the Spanish grammar leave the
/// comparison sign unattached while genuine NFD/NFC accented articles still
/// carry the sign.
#[test]
fn leading_combining_mark_before_spanish_article_agrees_with_grammar() {
    use QueryComparisonOp::{Gt, Gte, Lt, Range};
    use Relation::{After, Before, None as Plain, Since};

    let reference_date = Date::new(2026, 7, 14).unwrap();
    let analyzer_en = OnePassQueryAnalyzer::builder().with_reference_date(reference_date).build().unwrap();
    let analyzer_es = OnePassQueryAnalyzer::builder()
        .with_reference_date(reference_date)
        .with_default_language("es")
        .build()
        .unwrap();
    let reference = DateTime::midnight(reference_date);
    let grammar = TimeAnnotator::spanish().with_reference(reference);

    let local = |s: &str| DateTime::parse(s).unwrap().local_seconds();
    let mon_start = local("2026-07-20T00:00");
    let mon_end = local("2026-07-21T00:00");
    let tmr_start = local("2026-07-15T00:00");
    let tmr_end = local("2026-07-16T00:00");

    type WantRow<'a> = (&'a str, QueryComparisonOp, &'a str, Option<i64>, Option<i64>, Relation);
    type Case<'a> = (&'a str, &'a [WantRow<'a>], &'a str, &'a str);

    #[rustfmt::skip]
    let cases: &[Case<'_>] = &[
        ("> \u{0301}las 15:00", &[("15:00", Range, "T15:00", Some(54_000), Some(54_060), Plain)], "las", ""),
        (">= \u{0301}las 15:00", &[("15:00", Range, "T15:00", Some(54_000), Some(54_060), Plain)], "las", ""),
        ("< \u{0301}la 1:00", &[("1:00", Range, "T01:00", Some(3_600), Some(3_660), Plain)], "la", ""),
        ("<= \u{0301}las 9:30", &[("9:30", Range, "T09:30", Some(34_200), Some(34_260), Plain)], "las", ""),
        ("> \u{0301}el 15:00", &[("15:00", Range, "T15:00", Some(54_000), Some(54_060), Plain)], "el", ""),
        ("> \u{0301}los 15:00", &[("15:00", Range, "T15:00", Some(54_000), Some(54_060), Plain)], "los", ""),
        ("\u{2265} \u{0301}las 15:00", &[("15:00", Range, "T15:00", Some(54_000), Some(54_060), Plain)], "las", ""),
        ("> \u{0301}las 15.00", &[("15.00", Range, "T15:00", Some(54_000), Some(54_060), Plain)], "las", ""),
        ("> \u{036f}las 15:00", &[("15:00", Range, "T15:00", Some(54_000), Some(54_060), Plain)], "las", ""),
        (">= \u{0363}las 15:00", &[("15:00", Range, "T15:00", Some(54_000), Some(54_060), Plain)], "las", ""),
        ("< \u{0345}la 1:00", &[("1:00", Range, "T01:00", Some(3_600), Some(3_660), Plain)], "la", ""),
        ("> \u{036f}\u{0301}las 15:00", &[("15:00", Range, "T15:00", Some(54_000), Some(54_060), Plain)], "las", ""),
        ("> \u{0301}las15:00", &[], "las15 00", "las15 00"),
        ("caf\u{e9} > \u{0301}las 15:00", &[("15:00", Range, "T15:00", Some(54_000), Some(54_060), Plain)], "caf\u{e9} las", "caf\u{e9}"),
        ("> \u{0301}el lunes", &[("lunes", Range, "XXXX-WXX-1", Some(mon_start), Some(mon_end), Plain)], "el", ""),
        ("> \u{0301}ma\u{00f1}ana", &[("ma\u{00f1}ana", Range, "2026-07-15", Some(tmr_start), Some(tmr_end), Plain)], "", ""),
        ("lunes > \u{0301}las 3", &[("lunes", Range, "XXXX-WXX-1", Some(mon_start), Some(mon_end), Plain), ("3", Range, "T03", Some(10_800), Some(14_400), Plain)], "las", ""),
        ("lunes > \u{0301}las 3 personas", &[("lunes", Range, "XXXX-WXX-1", Some(mon_start), Some(mon_end), Plain)], "las 3 personas", "3 personas"),
        ("despu\u{e9}s de \u{0301}las 15:00", &[("15:00", Range, "T15:00", Some(54_000), Some(54_060), Plain)], "despu\u{e9}s de las", "despu\u{e9}s"),
        ("> \u{0301}l\u{00e1}s 15:00", &[("15:00", Range, "T15:00", Some(54_000), Some(54_060), Plain)], "l\u{00e1}s", "l\u{00e1}s"),
        ("> \u{0301}la\u{0301}s 15:00", &[("15:00", Range, "T15:00", Some(54_000), Some(54_060), Plain)], "la\u{0301}s", "la\u{0301}s"),
        // The accent blocks the negation, and the stray `no` stays free (`#4238`).
        ("no \u{0301}antes de las 3 de la tarde", &[("antes de las 3 de la tarde", Lt, "T15", None, Some(54_000), Before)], "no", "no"),
        // Genuine accented forms keep the comparison bound in both layers.
        ("> la\u{0301}s 15:00", &[("> la\u{0301}s 15:00", Gt, "T15:00", Some(54_000), None, After)], "", ""),
        ("> l\u{00e1}s 15:00", &[("> l\u{00e1}s 15:00", Gt, "T15:00", Some(54_000), None, After)], "", ""),
        (">= la\u{0301}s 15:00", &[(">= la\u{0301}s 15:00", Gte, "T15:00", Some(54_000), None, Since)], "", ""),
        ("< la\u{0301} 1:00", &[("< la\u{0301} 1:00", Lt, "T01:00", None, Some(3_600), Before)], "", ""),
        ("> e\u{0301}l 15:00", &[("> e\u{0301}l 15:00", Gt, "T15:00", Some(54_000), None, After)], "", ""),
        ("> la\u{0301}s15:00", &[("> la\u{0301}s15:00", Gt, "T15:00", Some(54_000), None, After)], "", ""),
    ];

    let mut misses = Vec::new();
    for &(query, want, free_en, free_es) in cases {
        for (lang, analyzer, want_free) in [("en", &analyzer_en, free_en), ("es", &analyzer_es, free_es)] {
            let plan = analyzer.analyze(query).unwrap();
            let got_query: Vec<_> = plan
                .filters
                .iter()
                .filter_map(|f| match &f.payload {
                    StructuredFilterPayload::Temporal(t) => Some((
                        f.surface.as_str(),
                        f.comparison,
                        t.value_text.as_str(),
                        t.start_epoch_seconds,
                        t.end_epoch_seconds,
                        t.modifier.relation,
                    )),
                    _ => None,
                })
                .collect();
            for f in &plan.filters {
                if query[f.span.range()] != f.surface {
                    misses.push(format!("{lang} {query:?}: span {:?} != surface {:?}", f.span.range(), f.surface));
                }
            }
            if got_query != want || plan.free_text != want_free {
                misses.push(format!(
                    "{lang} {query:?}: got ({got_query:?}, free={:?}), want ({want:?}, free={want_free:?})",
                    plan.free_text
                ));
            }
        }
        let times = grammar.find(query, ViewId::SOURCE, Some(reference));
        let got_grammar: Vec<_> = times
            .spans
            .iter()
            .map(|(i, sp)| {
                let m = times.get(i);
                (&query[sp.range()], m.timex, m.modifier.relation)
            })
            .collect();
        let want_grammar: Vec<_> = want.iter().map(|&(s, _, timex, _, _, r)| (s, timex, r)).collect();
        if got_grammar != want_grammar {
            misses.push(format!("grammar {query:?}: got {got_grammar:?}, want {want_grammar:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
