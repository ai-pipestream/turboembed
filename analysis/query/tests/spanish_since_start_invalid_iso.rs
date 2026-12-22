//! A directional cue does not rescue a fully invalid ISO date: `desde
//! 2026-13-01` and `a partir de 2026-13-01` name month 13, which never
//! resolves, so both paths read nothing, as they do without the cue and
//! as English already does. The look-back reaches the cue through
//! `de`/`del` and the articles. A document can contain an impossible
//! day. Only a resolvable date supplies a query bound.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{Date, DateTime, Relation};
use turbo_grammar::TimeAnnotator;
use turbo_query::{OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn document(text: &str) -> Vec<String> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, Some(reference));
    times.spans.iter().map(|(_, s)| text[s.range()].to_owned()).collect()
}

fn english_document(text: &str) -> Vec<String> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let times = TimeAnnotator::english().find(text, ViewId::SOURCE, Some(reference));
    times.spans.iter().map(|(_, s)| text[s.range()].to_owned()).collect()
}

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn query(text: &str) -> (Vec<String>, String) {
    let plan = analyzer().analyze(text).unwrap();
    (plan.filters.iter().map(|f| f.surface.clone()).collect(), plan.free_text)
}

#[test]
fn a_since_or_start_cue_does_not_rescue_a_fully_invalid_iso_date() {
    for (text, free) in [
        ("desde 2026-13-01", "2026 13 01"),
        ("a partir de 2026-13-01", "partir 2026 13 01"),
        ("desde el 2026-13-01", "2026 13 01"),
        ("desde la 2026-13-01", "2026 13 01"),
        ("a partir del 2026-13-01", "partir 2026 13 01"),
        ("a partir de la 2026-13-01", "partir 2026 13 01"),
        ("desde 2026-00-10", "2026 00 10"),
        ("desde 2026-12-32", "2026 12 32"),
        ("desde 2026-13-32", "2026 13 32"),
    ] {
        assert_eq!(document(text), Vec::<String>::new(), "document {text}");
        let (filters, got_free) = query(text);
        assert_eq!(filters, Vec::<String>::new(), "query {text}");
        assert_eq!(got_free, free, "{text}");
    }
}

#[test]
fn an_impossible_start_cannot_bind_the_query_but_keeps_a_valid_end() {
    for (text, expected) in
        [("desde 2026-02-30", vec![]), ("desde 2026-02-30 hasta 2026-03-01", vec!["hasta 2026-03-01"])]
    {
        assert_eq!(document(text), [text]);
        let (filters, free) = query(text);
        assert_eq!(filters, expected, "{text}");
        assert_eq!(free, "2026 02 30", "{text}");
    }
}

#[test]
fn since_start_controls_keep_their_readings() {
    for text in [
        "desde 2026-12-01",
        "a partir de 2026-12-01",
        "desde 2026",
        "desde el 15 de agosto",
        "desde las 3",
        "desde 2026-12-01 hasta 2027-01-01",
    ] {
        let doc = document(text);
        assert_eq!(doc, vec![text.to_owned()], "document {text}");
        let (filters, _) = query(text);
        assert_eq!(filters, vec![text.to_owned()], "query {text}");
    }
    // The plain malformed readings without the cue are unchanged: the
    // document keeps its mention and the query keeps declining it.
    assert_eq!(document("de 2026-13-01"), vec!["de 2026-13-01".to_owned()]);
    assert_eq!(query("de 2026-13-01").0, Vec::<String>::new());
    assert_eq!(query("2026-13-01").0, Vec::<String>::new());
    // English parity: since/from already read nothing on the document path.
    assert_eq!(english_document("since 2026-13-01"), Vec::<String>::new());
    assert_eq!(english_document("from 2026-13-01"), Vec::<String>::new());
}

#[test]
fn end_and_directional_cues_refuse_a_fully_invalid_iso_date() {
    for (text, free) in [
        ("hasta 2026-13-01", "2026 13 01"),
        ("hasta el 2026-13-01", "2026 13 01"),
        ("antes de 2026-13-01", "2026 13 01"),
        ("después de 2026-13-01", "después 2026 13 01"),
        ("despues del 2026-13-01", "despues 2026 13 01"),
    ] {
        assert_eq!(query(text), (vec![], free.to_owned()), "{text}");
        assert!(document(text).is_empty(), "{text}");
    }
    let text = "hasta 2026-02-30";
    assert_eq!(document(text), [text]);
    assert_eq!(query(text), (vec![], "2026 02 30".to_owned()));
}

type Bound = (String, QueryComparisonOp, Relation, Option<i64>, Option<i64>);

fn bounds(text: &str) -> (Vec<Bound>, String) {
    let plan = analyzer().analyze(text).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{text}: {filter:?}") };
            (filter.surface.clone(), filter.comparison, t.modifier.relation, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

fn december(day: u8) -> Option<i64> {
    Some(DateTime::midnight(Date::new(2026, 12, day).unwrap()).local_seconds())
}

#[test]
fn valid_bounds_keep_their_inclusivity_and_invalid_ends_leave_the_start() {
    use QueryComparisonOp::{Gte, Lt};
    for (text, op, relation, start, end) in [
        ("hasta 2026-12-01", Lt, Relation::Until, None, december(2)),
        ("hasta el 2026-12-01", Lt, Relation::Until, None, december(2)),
        ("antes de 2026-12-01", Lt, Relation::Before, None, december(1)),
        ("después de 2026-12-01", Gte, Relation::After, december(2), None),
    ] {
        assert_eq!(document(text), [text]);
        assert_eq!(bounds(text), (vec![(text.to_owned(), op, relation, start, end)], String::new()), "{text}");
    }
    let text = "desde 2026-12-01 hasta 2026-13-01";
    assert_eq!(document(text), ["desde 2026-12-01"]);
    let start = ("desde 2026-12-01".to_owned(), Gte, Relation::Since, december(1), None);
    assert_eq!(bounds(text), (vec![start], "2026 13 01".to_owned()));
}

#[test]
fn a_malformed_start_cannot_take_the_year_from_the_next_date() {
    // The numeric cursor independently recognizes the second date without a cue, too.
    let day = ("2026-12-01".to_owned(), QueryComparisonOp::Range, Relation::None, december(1), december(2));
    let expected = (vec![day], "2026 13 01".to_owned());
    assert_eq!(bounds("2026-13-01, 2026-12-01"), expected);
    for text in [
        "desde 2026-13-01, 2026-12-01",
        "desde 2026-13-01 y 2026-12-01",
        "desde 2026-13-01 al 2026-12-01",
        "desde 2026-13-01; 2026-12-01",
        "desde 2026-13-01, el 2026-12-01",
    ] {
        assert_eq!(document(text), ["2026-12-01"]);
        assert_eq!(bounds(text), expected, "{text}");
    }
}

#[test]
fn a_valid_comma_list_keeps_both_december_dates() {
    let text = "desde 2026-12-01, 2026-12-02";
    assert_eq!(document(text), ["desde 2026-12-01", "2026-12-02"]);
    let start = ("desde 2026-12-01".to_owned(), QueryComparisonOp::Gte, Relation::Since, december(1), None);
    let day = ("2026-12-02".to_owned(), QueryComparisonOp::Range, Relation::None, december(2), december(3));
    assert_eq!(bounds("desde 2026-12-01, 2026-13-02"), (vec![start.clone()], "2026 13 02".to_owned()));
    assert_eq!(bounds(text), (vec![start.clone(), day.clone()], String::new()));

    let three = "desde 2026-12-01, 2026-12-02, 2026-12-03";
    assert_eq!(document(three), ["desde 2026-12-01", "2026-12-02", "2026-12-03"]);
    let third = ("2026-12-03".to_owned(), QueryComparisonOp::Range, Relation::None, december(3), december(4));
    assert_eq!(bounds(three), (vec![start, day, third], String::new()));
}

#[test]
fn adjacent_clauses_and_decimal_amounts_stay_separate() {
    let text = "desde 2026-13-01; hasta 2026-12-01";
    assert_eq!(document(text), ["hasta 2026-12-01"]);
    let end = ("hasta 2026-12-01".to_owned(), QueryComparisonOp::Lt, Relation::Until, None, december(2));
    assert_eq!(bounds(text), (vec![end], "2026 13 01".to_owned()));

    let text = "desde 2026-12-01, 50,25 euros";
    assert_eq!(document(text), ["desde 2026-12-01"]);
    let plan = analyzer().analyze(text).unwrap();
    let [date, price] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!(date.surface, "desde 2026-12-01");
    assert_eq!(price.surface, "50,25 euros");
    assert!(matches!(&price.payload, StructuredFilterPayload::Money { raw, .. } if raw.decimal_text == "50.25"));
    assert!(plan.free_text.is_empty());
}

#[test]
fn a_following_year_or_timestamp_is_a_separate_operand() {
    let local = |s| Some(DateTime::parse(s).unwrap().local_seconds());
    for (tail, start, end) in [
        ("2026", "2026-01-01T00:00", "2027-01-01T00:00"),
        ("2026-12-01T10:30Z", "2026-12-01T10:30", "2026-12-01T10:31"),
        // Query bounds use local seconds. The offset stays on the timestamp.
        ("2027-12-02T11:45:00-05:00", "2027-12-02T11:45:00", "2027-12-02T11:45:01"),
        ("2026-12-02 12:30", "2026-12-02T12:30", "2026-12-02T12:31"),
    ] {
        let second = (tail.to_owned(), QueryComparisonOp::Range, Relation::None, local(start), local(end));
        let invalid = format!("desde 2026-13-01, {tail}");
        assert_eq!(document(&invalid), [tail], "{invalid}");
        assert_eq!(bounds(&invalid), (vec![second.clone()], "2026 13 01".to_owned()), "{invalid}");

        let valid = format!("desde 2026-12-01, {tail}");
        let first = ("desde 2026-12-01".to_owned(), QueryComparisonOp::Gte, Relation::Since, december(1), None);
        assert_eq!(document(&valid), ["desde 2026-12-01", tail], "{valid}");
        assert_eq!(bounds(&valid), (vec![first, second], String::new()), "{valid}");
    }
}

#[test]
fn an_invalid_timestamp_does_not_supply_a_year() {
    let text = "desde 2026-13-01, 2026-12-01T99:99Z";
    assert!(document(text).is_empty());
    assert_eq!(bounds(text), (vec![], "2026 13 01 2026 12 01T99 99Z".to_owned()));
}

#[test]
fn four_digits_followed_by_currency_remain_an_amount() {
    let text = "desde 2026-13-01, 2027 USD";
    let plan = analyzer().analyze(text).unwrap();
    let [amount] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!(amount.surface, "2027 USD");
    assert!(matches!(&amount.payload, StructuredFilterPayload::Money { raw, .. } if raw.decimal_text == "2027"));
    assert_eq!(plan.free_text, "2026 13 01");
}
