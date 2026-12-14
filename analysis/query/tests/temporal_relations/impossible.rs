use super::*;

/// An impossible date never resolves to an epoch bound, and a prefix or
/// suffix relation around it binds nothing: no filter stands and the whole
/// query stays free text, as for `2026-13-45`.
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

/// A relation carries across a determiner to a resolvable date, but an
/// impossible date binds nothing on either side of one: a word, two- or
/// three-word cue, or a sign before `the`/`el`/`la` leaves no filter and
/// the mention stays free text, in English and in Spanish.
#[test]
fn prefix_relations_across_a_determiner_on_an_impossible_date_leave_free_text() {
    let english = on_2026_07_14();
    let spanish = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for (analyzer, query, free) in [
        (&english, "after the 2026-02-30", "2026 02 30"),
        (&english, "before the 2026-02-30", "2026 02 30"),
        (&english, "since the 2026-02-30", "since 2026 02 30"),
        (&english, "until the 2026-02-30", "2026 02 30"),
        (&english, "< the 2026-02-30", "2026 02 30"),
        (&english, "> the 2026-02-30", "2026 02 30"),
        (&english, "<= the 2026-02-30", "2026 02 30"),
        (&english, ">= the 2026-02-30", "2026 02 30"),
        (&english, "later than the 2026-02-30", "later 2026 02 30"),
        (&english, "earlier than the 2026-02-30", "earlier 2026 02 30"),
        (&english, "prior to the 2026-02-30", "prior 2026 02 30"),
        (&english, "as late as the 2026-02-30", "late 2026 02 30"),
        (&english, "as early as the 2026-02-30", "early 2026 02 30"),
        (&english, "no later than the 2026-02-30", "later 2026 02 30"),
        (&english, "not before the 2026-02-30", "2026 02 30"),
        (&spanish, "después del 2026-02-30", "después 2026 02 30"),
        (&spanish, "despues de el 2026-02-30", "despues 2026 02 30"),
        (&spanish, "antes del 2026-02-30", "2026 02 30"),
        (&spanish, "desde el 2026-02-30", "2026 02 30"),
        (&spanish, "hasta el 2026-02-30", "2026 02 30"),
        (&spanish, "< el 2026-02-30", "2026 02 30"),
        (&spanish, "> el 2026-02-30", "2026 02 30"),
        (&spanish, "<= el 2026-02-30", "2026 02 30"),
        (&spanish, ">= el 2026-02-30", "2026 02 30"),
        (&spanish, ">= la 2026-02-30", "2026 02 30"),
        (&spanish, "posterior al 2026-02-30", "posterior 2026 02 30"),
        (&spanish, "anterior al 2026-02-30", "anterior 2026 02 30"),
        (&spanish, "a partir del 2026-02-30", "partir 2026 02 30"),
        (&spanish, "posterior a el 2026-02-30", "posterior 2026 02 30"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
        assert_eq!(plan.free_text, free, "{query}");
    }
}

/// A trailing relation phrase binds nothing on an impossible date either,
/// with or without a determiner before it: no filter stands and the whole
/// query stays free text.
#[test]
fn suffix_relations_on_an_impossible_date_leave_free_text() {
    let english = on_2026_07_14();
    let spanish = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for (analyzer, query, free) in [
        (&english, "2026-02-30 or later", "2026 02 30 later"),
        (&english, "the 2026-02-30 or later", "2026 02 30 later"),
        (&english, "the 2026-02-30 and after", "2026 02 30"),
        (&spanish, "2026-02-30 o posterior", "2026 02 30 posterior"),
        (&spanish, "el 2026-02-30 o posterior", "2026 02 30 posterior"),
        (&spanish, "el 2026-02-30 o más tarde", "2026 02 30 tarde"),
        (&spanish, "el 2026-02-30 y después", "2026 02 30 después"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
        assert_eq!(plan.free_text, free, "{query}");
    }
}

/// The same surfaces on a resolvable date, a duration anchor, a recurrence
/// and a bare valid day keep their filter, comparison, bound and relation:
/// the fix drops only the relation on an operand with no epoch bound and
/// no duration.
#[test]
fn determiner_relations_on_resolvable_operands_keep_their_filter() {
    use QueryComparisonOp::{Gt, Gte, Lt, Range};
    use Relation::{After, Before, More, None as Plain, Since, Until};
    let day = local("2026-02-28T00:00");
    let next_day = local("2026-03-01T00:00");
    check(&[
        ("after the 2026-02-28", Gte, next_day, None, After),
        ("before the 2026-02-28", Lt, None, day, Before),
        ("<= the 2026-02-28", Lt, None, next_day, Until),
        (">= the 2026-02-28", Gte, day, None, Since),
        ("after 2 hours", Gt, None, None, More),
        ("after 5pm every day", Gt, None, None, After),
        ("2026-02-28", Range, day, next_day, Plain),
    ]);
    let spanish = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    assert_eq!(row(&spanish, ">= el 2026-02-28"), (">= el 2026-02-28".to_owned(), Gte, day, None, Since));
    assert_eq!(
        row(&spanish, "después del 2026-02-28"),
        ("después del 2026-02-28".to_owned(), Gte, next_day, None, After)
    );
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
        (&spanish, "30 de febrero de 2026", "30 febrero 2026"),
        (&spanish, "2026-02-30 o anterior", "2026 02 30 anterior"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
        assert_eq!(plan.free_text, free, "{query}");
    }
    // The impossible date names no day, but the valid date after `to` still
    // does: its own filter stands and only the impossible date stays free text.
    assert_eq!(
        row(&english, "2026-02-30 to 2026-03-02"),
        (
            "2026-03-02".to_owned(),
            QueryComparisonOp::Range,
            local("2026-03-02T00:00"),
            local("2026-03-03T00:00"),
            Relation::None
        )
    );
}

/// their plain filter.
#[test]
fn a_plain_recurrence_or_duration_keeps_its_filter() {
    use QueryComparisonOp::Eq;
    let english = on_2026_07_14();
    assert_eq!(row(&english, "every monday"), ("every monday".to_owned(), Eq, None, None, Relation::None));
    assert_eq!(row(&english, "3 days"), ("3 days".to_owned(), Eq, None, None, Relation::None));
}
