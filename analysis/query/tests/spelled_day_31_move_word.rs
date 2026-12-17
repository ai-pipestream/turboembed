//! A move word before a comparator head whose duration is a spelled 31
//! (`en por lo menos treinta y uno días`) stays with the head, as it does
//! before the digit twin (`en por lo menos 31 días`).

use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (String, String, QueryComparisonOp, Option<i64>, Option<i64>, String);

fn row(language: &str, query: &str) -> Row {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{language} {query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{language} {query}: {filter:?}") };
    (
        filter.surface.clone(),
        query[filter.value_span.range()].to_owned(),
        filter.comparison,
        t.start_epoch_seconds,
        t.end_epoch_seconds,
        plan.free_text,
    )
}

#[test]
fn a_spelled_31_after_a_long_head_keeps_the_move_word() {
    let heads = [
        "en por lo menos",
        "en un máximo de",
        "en un mínimo de",
        "hace por lo menos",
        "hace un máximo de",
        "En Por Lo Menos",
    ];
    let mut wrong = Vec::new();
    for language in ["en", "es"] {
        for head in heads {
            let spelled = format!("{head} treinta y uno días");
            let digit = format!("{head} 31 días");
            let (_, _, op, start, end, free) = row(language, &digit);
            let want = (spelled.clone(), "treinta y uno días".to_owned(), op, start, end, free);
            let got = row(language, &spelled);
            if got != want {
                wrong.push(format!("{language} {spelled}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}
