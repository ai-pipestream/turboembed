use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, Relation, TimeGrain, TimeKind};
use turbo_grammar::TimeAnnotator;

fn at(text: &str) -> Option<i64> {
    let owned;
    let text = if text.contains('T') {
        text
    } else {
        owned = format!("{text}T00:00");
        owned.as_str()
    };
    DateTime::parse(text).map(DateTime::local_seconds)
}

#[test]
fn uncounted_spanish_next_business_day_is_a_date() {
    let spanish = TimeAnnotator::spanish();
    let english = TimeAnnotator::english();
    for (text, reference, date) in [
        ("el próximo día hábil", "2026-07-17T00:00", "2026-07-20"),
        ("el proximo dia habil", "2026-07-18T00:00", "2026-07-20"),
        ("el siguiente día laborable", "2026-07-19T00:00", "2026-07-20"),
        ("el próximo día laboral", "2026-07-20T00:00", "2026-07-21"),
        ("próximo día hábil", "2026-07-17T00:00", "2026-07-20"),
        ("siguiente día laborable", "2026-07-17T00:00", "2026-07-20"),
        ("siguiente dia habil", "2026-07-18T00:00", "2026-07-20"),
        ("el siguiente dia laboral", "2026-07-15T00:00", "2026-07-16"),
        ("EL PRÓXIMO DÍA HÁBIL", "2026-07-17T15:30", "2026-07-20"),
        ("el pro\u{0301}ximo d\u{00ed}a h\u{00e1}bil", "2026-07-17T00:00", "2026-07-20"),
        ("el pro\u{0301}ximo di\u{0301}a ha\u{0301}bil", "2026-07-19T00:00", "2026-07-20"),
        ("pro\u{0301}ximo di\u{0301}a laborable", "2026-07-18T00:00", "2026-07-20"),
        // A Friday holiday is still a business day. Thursday names that
        // Friday; the Friday names the following Monday.
        ("el próximo día hábil", "2026-12-24T00:00", "2026-12-25"),
        ("el siguiente día laborable", "2026-12-25T00:00", "2026-12-28"),
    ] {
        let rows = spanish.find(text, ViewId::SOURCE, DateTime::parse(reference));
        let base_rows = english.find("next business day", ViewId::SOURCE, DateTime::parse(reference));
        let base = base_rows.get(base_rows.spans.iter().next().unwrap().0);
        let mentions: Vec<_> = rows
            .spans
            .iter()
            .map(|(i, span)| {
                let row = rows.get(i);
                (&text[span.range()], row.kind, row.grain, row.timex, row.start, row.end)
            })
            .collect();
        assert_eq!(
            mentions,
            [(text, TimeKind::Date, TimeGrain::Day, date, base.start, base.end)],
            "{text} at {reference}",
        );
        assert_eq!(base.timex, date, "{text} at {reference}");
        assert_eq!(base.start, at(date), "{text} at {reference}");
        assert_eq!(base.end, None, "{text} at {reference}");
    }

    let sentence = "Si se entrega el viernes, el próximo día hábil es el lunes";
    let rows = spanish.find(sentence, ViewId::SOURCE, DateTime::parse("2026-07-17T00:00"));
    let mentions: Vec<_> =
        rows.spans.iter().map(|(i, span)| (&sentence[span.range()], rows.get(i).kind, rows.get(i).timex)).collect();
    assert_eq!(
        mentions,
        [
            ("viernes", TimeKind::Date, "XXXX-WXX-5"),
            ("el próximo día hábil", TimeKind::Date, "2026-07-20"),
            ("lunes", TimeKind::Date, "XXXX-WXX-1"),
        ],
    );
}

#[test]
fn spanish_next_business_day_composes_with_a_clock_and_a_morning() {
    let annotator = TimeAnnotator::spanish();
    let friday = DateTime::parse("2026-07-17T09:00");
    for (text, kind, timex, start, end) in [
        ("el próximo día hábil a las 9", TimeKind::DateTime, "2026-07-20T09", "2026-07-20T09:00", None),
        ("el próximo día hábil a las 3", TimeKind::DateTime, "2026-07-20T03", "2026-07-20T03:00", None),
        ("el próximo día hábil a las 3 de la tarde", TimeKind::DateTime, "2026-07-20T15", "2026-07-20T15:00", None),
        ("siguiente día laborable a las 3 de la tarde", TimeKind::DateTime, "2026-07-20T15", "2026-07-20T15:00", None),
        (
            "el próximo día hábil por la mañana",
            TimeKind::DateTimeRange,
            "2026-07-20TMO",
            "2026-07-20T08:00",
            Some("2026-07-20T12:00"),
        ),
        (
            "el siguiente día laboral por la mañana",
            TimeKind::DateTimeRange,
            "2026-07-20TMO",
            "2026-07-20T08:00",
            Some("2026-07-20T12:00"),
        ),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, friday);
        let mentions: Vec<_> = rows
            .spans
            .iter()
            .map(|(i, span)| {
                let row = rows.get(i);
                (&text[span.range()], row.kind, row.timex, row.start, row.end)
            })
            .collect();
        assert_eq!(mentions, [(text, kind, timex, at(start), end.and_then(at))], "{text}");
    }

    let text = "antes del próximo día hábil";
    let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-17T00:00"));
    let mentions: Vec<_> = rows
        .spans
        .iter()
        .map(|(i, span)| {
            let row = rows.get(i);
            (&text[span.range()], row.kind, row.modifier.relation, row.timex, row.start, row.end)
        })
        .collect();
    assert_eq!(mentions, [(text, TimeKind::DateRange, Relation::Before, "2026-07-20", None, at("2026-07-20T00:00"))]);
}

#[test]
fn spanish_next_business_day_keeps_a_weekday_end_in_its_week() {
    let spanish = TimeAnnotator::spanish();
    let friday = DateTime::parse("2026-07-17T09:00");
    for (text, analogue) in [
        ("desde el próximo día hábil hasta el viernes", "desde el próximo lunes hasta el viernes"),
        ("entre el próximo día hábil y el viernes", "entre el próximo lunes y el viernes"),
        ("desde el siguiente día laborable hasta el viernes", "desde el próximo lunes hasta el viernes"),
        ("desde el próximo día hábil hasta el jueves", "desde el próximo lunes hasta el jueves"),
        ("desde el próximo día hábil hasta el viernes a las 9", "desde el próximo lunes hasta el viernes a las 9"),
        ("del próximo día hábil al viernes a las 9", "del próximo lunes al viernes a las 9"),
    ] {
        let rows = spanish.find(text, ViewId::SOURCE, friday);
        let analogue_rows = spanish.find(analogue, ViewId::SOURCE, friday);
        let got: Vec<_> = rows
            .spans
            .iter()
            .map(|(i, span)| {
                let row = rows.get(i);
                (row.kind, row.timex, row.start, row.end, &text[span.range()] == text)
            })
            .collect();
        let expected: Vec<_> = analogue_rows
            .spans
            .iter()
            .map(|(i, span)| {
                let row = analogue_rows.get(i);
                (row.kind, row.timex, row.start, row.end, &analogue[span.range()] == analogue)
            })
            .collect();
        assert_eq!(got, expected, "{text} vs {analogue}");
        assert!(!got.is_empty(), "{text}");
        if !text.contains("a las") {
            assert!(
                got.iter().any(|row| row.0 == TimeKind::DateRange && row.1.contains("2026-07-20")),
                "{text}: {got:?}"
            );
        }
    }
}

#[test]
fn spanish_next_business_day_leaves_other_readings_alone() {
    let annotator = TimeAnnotator::spanish();
    let friday = "2026-07-17T00:00";
    for text in [
        "un hábil carpintero",
        "próximos días hábiles",
        "los próximos días hábiles",
        "el pasado día hábil",
        "pasado día hábil",
        "el anterior día laborable",
        "anterior día hábil",
        "el próximo día",
        "el siguiente día",
        "próximo día",
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse(friday));
        assert!(rows.spans.is_empty(), "{text} produces {:?}", rows.spans.iter().count());
    }

    let rows = annotator.find("dentro de 1 hábil", ViewId::SOURCE, DateTime::parse(friday));
    let mentions: Vec<_> = rows
        .spans
        .iter()
        .map(|(i, span)| {
            ("dentro de 1 hábil"[span.range()].to_string(), rows.get(i).kind, rows.get(i).timex.to_string())
        })
        .collect();
    assert_eq!(
        mentions,
        [("dentro de 1 hábil".to_string(), TimeKind::DateRange, "(2026-07-17,2026-07-18,P1BD)".to_string())]
    );

    let rows = annotator.find("el día siguiente", ViewId::SOURCE, DateTime::parse(friday));
    let mentions: Vec<_> = rows
        .spans
        .iter()
        .map(|(i, span)| (&"el día siguiente"[span.range()], rows.get(i).kind, rows.get(i).timex))
        .collect();
    assert_eq!(mentions, [("el día siguiente", TimeKind::Date, "2026-07-18")]);
}
