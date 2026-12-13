use super::*;

/// An impossible date never resolves to an epoch bound, and a prefix or
/// suffix relation around it binds nothing: no filter stands and the whole
/// query stays free text, as for `2026-13-45` (`#3800`).
#[test]
fn relations_on_an_impossible_date_leave_free_text() {
    let english = on_2026_07_14();
    let spanish = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for (analyzer, query, free) in [
        (&english, "2026-02-30 or later", "2026 02 30 later"),
        (&english, "after 2026-02-30", "2026 02 30"),
        (&spanish, "2026-02-30 o posterior", "2026 02 30 posterior"),
        (&spanish, "antes de 2026-02-30", "2026 02 30"),
        (&english, "2026-13-45", "2026 13 45"),
        (&spanish, "2026-13-45", "2026 13 45"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
        assert_eq!(plan.free_text, free, "{query}");
    }
}

/// A relation on a resolvable date is unchanged: comparison, bound,
/// relation and exact span stay, in English and in Spanish.
#[test]
fn relations_on_a_valid_date_keep_their_bound() {
    use QueryComparisonOp::{Gte, Lt};
    use Relation::{After, Before, Since};
    let day = local("2026-02-28T00:00");
    let next_day = local("2026-03-01T00:00");
    check(&[("2026-02-28 or later", Gte, day, None, Since), ("after 2026-02-28", Gte, next_day, None, After)]);
    let spanish = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    assert_eq!(row(&spanish, "2026-02-28 o posterior"), ("2026-02-28 o posterior".to_owned(), Gte, day, None, Since));
    assert_eq!(row(&spanish, "antes de 2026-02-28"), ("antes de 2026-02-28".to_owned(), Lt, None, day, Before));
}

/// A recurrence carries no epoch bound by nature, so a relation the
/// grammar reads on it stays: `after 5pm every day` is not `5pm every day`.
#[test]
fn relations_on_a_recurrence_keep_their_cue() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    use Relation::{After, Before, Since};
    let spanish = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let english = on_2026_07_14();
    for (analyzer, query, comparison, relation) in [
        (&english, "after 5pm every day", Gt, After),
        (&english, "before every monday", Lt, Before),
        (&english, "since every monday", Gte, Since),
        (&spanish, "después de cada lunes", Gt, After),
        (&spanish, "antes de cada lunes", Lt, Before),
    ] {
        assert_eq!(row(analyzer, query), (query.to_owned(), comparison, None, None, relation), "{query}");
    }
}

/// A plain impossible date, and one with a suffix relation the grammar
/// leaves outside the mention (`or earlier`, `onwards`), names no day:
/// no filter stands and the whole query stays free text (`#3890`).
#[test]
fn a_plain_impossible_date_leaves_free_text() {
    let english = on_2026_07_14();
    let spanish = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for (analyzer, query, free) in [
        (&english, "2026-02-30", "2026 02 30"),
        (&english, "2026-02-30 or earlier", "2026 02 30 earlier"),
        (&english, "2026-02-30 onwards", "2026 02 30 onwards"),
        (&english, "2026-02-30 to 2026-03-02", "2026 02 30 2026 03 02"),
        (&spanish, "30 de febrero de 2026", "30 febrero 2026"),
        (&spanish, "2026-02-30 o anterior", "2026 02 30 anterior"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
        assert_eq!(plan.free_text, free, "{query}");
    }
}

/// A recurrence and a duration carry no epoch bound by nature and keep
/// their plain filter.
#[test]
fn a_plain_recurrence_or_duration_keeps_its_filter() {
    use QueryComparisonOp::Eq;
    let english = on_2026_07_14();
    assert_eq!(row(&english, "every monday"), ("every monday".to_owned(), Eq, None, None, Relation::None));
    assert_eq!(row(&english, "3 days"), ("3 days".to_owned(), Eq, None, None, Relation::None));
}
