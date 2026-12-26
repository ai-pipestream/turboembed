//! Which requests share an analyzer, and that a shared one answers as a
//! new one does (#2418).

use super::*;
use crate::proto::result::QueryDenseTargetProto;

fn body_field() -> QueryFieldProfileProto {
    QueryFieldProfileProto {
        field: "body".into(),
        tokenizer: QueryFieldTokenizerProto::QueryFieldTokenizerWord as i32,
        term_form: QueryTermFormProto::QueryTermFormStem as i32,
        language: String::new(),
        keep_invisible: false,
        include_stopwords_in_residual: false,
        synonyms: Vec::new(),
    }
}

fn nyc() -> QuerySynonymRuleProto {
    QuerySynonymRuleProto {
        trigger: vec!["new".into(), "york".into(), "city".into()],
        expansion: vec!["nyc".into()],
        bidirectional: true,
    }
}

fn request(query: &str) -> AnalyzeQueryRequest {
    AnalyzeQueryRequest {
        query: query.into(),
        default_language: "en".into(),
        reference_date_iso: "2026-07-14".into(),
        field_profiles: vec![body_field()],
        global_synonyms: vec![nyc()],
        ..Default::default()
    }
}

#[test]
fn requests_of_one_profile_share_one_analyzer() {
    let kept = AnalyzerCache::default();
    let first = analyzer_for(&kept, &request("startups in Berlin")).unwrap();

    // The query, the offset mode and the targets are not part of a profile.
    let mut other = request("new york city since 2024");
    other.offsets = crate::proto::result::OffsetMode::Utf16 as i32;
    other.dense_targets.push(QueryDenseTargetProto { target_id: "dense".into(), ..Default::default() });
    // The language and the date are trimmed before they are read.
    other.default_language = " en ".into();
    other.reference_date_iso = "2026-07-14 ".into();

    assert!(Arc::ptr_eq(&first, &analyzer_for(&kept, &other).unwrap()));
    assert_eq!(kept.len(), 1);
}

#[test]
fn each_field_of_the_profile_gives_an_analyzer_of_its_own() {
    let field = |change: fn(&mut QueryFieldProfileProto)| {
        let mut req = request("q");
        change(&mut req.field_profiles[0]);
        req
    };
    let top = |change: fn(&mut AnalyzeQueryRequest)| {
        let mut req = request("q");
        change(&mut req);
        req
    };
    let profiles = [
        request("q"),
        top(|r| r.default_language = "es".into()),
        top(|r| r.default_language.clear()),
        top(|r| r.reference_date_iso = "2026-07-15".into()),
        top(|r| r.reference_date_iso.clear()),
        top(|r| r.global_synonyms.clear()),
        top(|r| r.global_synonyms[0].bidirectional = false),
        top(|r| r.global_synonyms[0].expansion[0] = "ny".into()),
        top(|r| r.field_profiles.clear()),
        top(|r| r.field_profiles.push(QueryFieldProfileProto { field: "title".into(), ..body_field() })),
        // The same rule, for the one field and not for every field.
        top(|r| r.field_profiles[0].synonyms = std::mem::take(&mut r.global_synonyms)),
        field(|f| f.field = "title".into()),
        field(|f| f.tokenizer = QueryFieldTokenizerProto::QueryFieldTokenizerWhitespace as i32),
        field(|f| f.term_form = QueryTermFormProto::QueryTermFormFolded as i32),
        field(|f| f.language = "es".into()),
        field(|f| f.keep_invisible = true),
        field(|f| f.include_stopwords_in_residual = true),
        field(|f| f.synonyms.push(nyc())),
    ];
    let kept = AnalyzerCache::default();
    let analyzers: Vec<_> = profiles.iter().map(|req| analyzer_for(&kept, req).unwrap()).collect();
    for (i, a) in analyzers.iter().enumerate() {
        for (j, b) in analyzers.iter().enumerate().skip(i + 1) {
            assert!(!Arc::ptr_eq(a, b), "profiles {i} and {j} share an analyzer");
        }
    }
    assert_eq!(kept.len(), profiles.len());
    // Asked again, each profile gets the analyzer it got before.
    for (req, before) in profiles.iter().zip(&analyzers) {
        assert!(Arc::ptr_eq(before, &analyzer_for(&kept, req).unwrap()));
    }
}

#[test]
fn a_refused_profile_is_refused_each_time_and_not_kept() {
    let kept = AnalyzerCache::default();
    let mut bad_date = request("q");
    bad_date.reference_date_iso = "2026-02-30".into();
    let mut bad_rule = request("q");
    bad_rule.global_synonyms[0].expansion.clear();
    for req in [&bad_date, &bad_rule, &bad_date, &bad_rule] {
        let Err(refused) = analyzer_for(&kept, req) else { panic!("the profile is refused") };
        assert_eq!(refused.code, TURBO_E_INVALID_ARGUMENT);
    }
    assert_eq!(kept.len(), 0);
}

#[test]
fn a_shared_analyzer_answers_each_query_as_a_new_one_does() {
    let queries = [
        "Caf\u{e9} \u{200B} new york city \u{1F680} startups over $5M in Berlin since 2024",
        "",
        "invoices from last week under 200 EUR",
        "new york city",
        "the running of the bulls in Pamplona, 12 km from here",
        "Caf\u{e9} \u{200B} new york city \u{1F680} startups over $5M in Berlin since 2024",
    ];
    let kept = AnalyzerCache::default();
    for query in queries {
        let req = request(query);
        let shared = analyzer_for(&kept, &req).unwrap().analyze(query).unwrap();
        let new = build_analyzer(&req).unwrap().analyze(query).unwrap();
        assert_eq!(shared, new, "query {query:?}");
    }
    assert_eq!(kept.len(), 1);
}

#[tokio::test]
async fn the_call_keeps_one_analyzer_for_the_requests_of_one_profile() {
    let state = Arc::new(State::new(Vec::new(), Vec::new()));
    let call = |req: AnalyzeQueryRequest| {
        analyze_query(
            Arc::clone(&state),
            req,
            crate::priority::Priority::Interactive,
            crate::deadline::Deadline::none(),
        )
    };
    let first = call(request("new york city since 2024")).await.unwrap();
    assert_eq!(state.query_analyzers.len(), 1);
    let again = call(request("new york city since 2024")).await.unwrap();
    assert_eq!(first, again);
    call(request("startups in Berlin")).await.unwrap();
    assert_eq!(state.query_analyzers.len(), 1);

    let mut spanish = request("startups en Berlin");
    spanish.default_language = "es".into();
    call(spanish).await.unwrap();
    assert_eq!(state.query_analyzers.len(), 2);
}

/// A range of amounts sends both ends and a rough amount its mark, and the
/// round trip refuses an end that does not go with the comparison (#5032,
/// #5034).
#[tokio::test]
async fn both_ends_and_the_rough_mark_go_over_the_wire() {
    use crate::proto::result::query_structured_filter_proto::Payload;
    use crate::results::Wire;

    let state = Arc::new(State::new(Vec::new(), Vec::new()));
    let query = "laptops $5000 to $7000 about 500 g to 2 kg";
    let deadline = crate::deadline::Deadline::none();
    let priority = crate::priority::Priority::Interactive;
    let response = analyze_query(state, request(query), priority, deadline).await.unwrap();
    let [money, weight] = &response.filters[..] else { panic!("{:?}", response.filters) };
    assert_eq!((money.surface.as_str(), money.comparison.as_str()), ("$5000 to $7000", "range"));
    let Some(Payload::Money(m)) = &money.payload else { panic!("{money:?}") };
    let upper = m.upper.as_ref().unwrap();
    assert_eq!((m.decimal_text.as_str(), upper.decimal_text.as_str()), ("5000", "7000"));
    assert_eq!((m.amount_f64, upper.amount_f64, m.approximate), (5000.0, 7000.0, false));
    assert_eq!((weight.surface.as_str(), weight.comparison.as_str()), ("about 500 g to 2 kg", "range"));
    let Some(Payload::Quantity(q)) = &weight.payload else { panic!("{weight:?}") };
    let upper = q.upper.as_ref().unwrap();
    assert_eq!((q.written_unit.as_str(), upper.written_unit.as_str(), q.si_base_unit.as_str()), ("g", "kg", "kg"));
    assert_eq!((q.si_plain_value.as_str(), upper.si_plain_value.as_str(), q.approximate), ("0.5", "2", true));
    assert_eq!(AnalyzeQueryResponse::from_msg(&response.to_msg()).unwrap(), response);

    let refused = |change: fn(&mut QueryStructuredFilterProto), needle: &str| {
        let mut wrong = response.clone();
        change(&mut wrong.filters[0]);
        let err = AnalyzeQueryResponse::from_msg(&wrong).unwrap_err();
        assert_eq!(err.code, TURBO_E_INVALID_ARGUMENT);
        assert!(err.message.contains(needle), "{}", err.message);
    };
    refused(|f| f.comparison = "eq".into(), "money.upper must be set exactly when");
    refused(
        |f| {
            let Some(Payload::Money(m)) = &mut f.payload else { unreachable!() };
            m.upper = None;
        },
        "money.upper must be set exactly when",
    );
}

/// The round trip holds the ends of a range to the parser's own rule: both
/// are finite and the first is not above the second, by the exact decimals.
#[tokio::test]
async fn the_round_trip_refuses_a_range_with_wrong_ends() {
    use crate::proto::result::query_structured_filter_proto::Payload;
    use crate::results::Wire;

    let state = Arc::new(State::new(Vec::new(), Vec::new()));
    let deadline = crate::deadline::Deadline::none();
    let priority = crate::priority::Priority::Interactive;
    let query = request("laptops $5000 to $7000 about 500 g to 2 kg");
    let response = analyze_query(state, query, priority, deadline).await.unwrap();
    // The ends of the money range (0) or the quantity range (1).
    let with_ends = |filter: usize, low: (&str, f64), high: (&str, f64)| {
        let mut changed = response.clone();
        match &mut changed.filters[filter].payload {
            Some(Payload::Money(m)) => {
                (m.decimal_text, m.amount_f64) = (low.0.into(), low.1);
                let u = m.upper.as_mut().unwrap();
                (u.decimal_text, u.amount_f64) = (high.0.into(), high.1);
            }
            Some(Payload::Quantity(q)) => {
                (q.si_plain_value, q.si_value_f64) = (low.0.into(), low.1);
                let u = q.upper.as_mut().unwrap();
                (u.si_plain_value, u.si_value_f64) = (high.0.into(), high.1);
            }
            other => panic!("{other:?}"),
        }
        AnalyzeQueryResponse::from_msg(&changed).map(|back| assert_eq!(back, changed))
    };
    // Two decimals that round to one float.
    let (below, above) = ("9007199254740992", "9007199254740993");
    let same = 9_007_199_254_740_992.0;
    for (filter, what) in [(0, "money"), (1, "quantity")] {
        for (low, high) in [
            (("0.5", 0.5), ("0.5", 0.5)),
            (("0.50", 0.5), ("0.5", 0.5)),
            (("-10", -10.0), ("-5", -5.0)),
            ((below, same), (above, same)),
        ] {
            assert!(with_ends(filter, low, high).is_ok(), "{what} {low:?} {high:?}");
        }
        for (low, high, needle) in [
            (("5000", 5000.0), ("4000", 4000.0), "must not end below its start"),
            (("0.5", 0.5), ("0.4", 0.4), "must not end below its start"),
            (("-5", -5.0), ("-10", -10.0), "must not end below its start"),
            // Text order would take 9 to 10 for a range that goes down.
            (("10", 10.0), ("9", 9.0), "must not end below its start"),
            ((above, same), (below, same), "must not end below its start"),
            // Decimals and floats that disagree.
            (("5000", 5000.0), ("7000", 4000.0), "must not end below its start"),
            (("5000", 5000.0), ("4000", 7000.0), "must not end below its start"),
            (("5000", f64::NAN), ("7000", 7000.0), "must be finite"),
            (("5000", f64::NEG_INFINITY), ("7000", 7000.0), "must be finite"),
            (("5000", 5000.0), ("7000", f64::NAN), "must be finite"),
            (("5000", 5000.0), ("7000", f64::INFINITY), "must be finite"),
            (("", 5000.0), ("7000", 7000.0), "is not a decimal"),
            (("5000", 5000.0), ("NaN", 7000.0), "is not a decimal"),
        ] {
            let err = with_ends(filter, low, high).unwrap_err();
            assert_eq!(err.code, TURBO_E_INVALID_ARGUMENT);
            assert!(err.message.contains(what) && err.message.contains(needle), "{what}: {}", err.message);
        }
    }
    // The converted ends count too.
    let mut converted = response.clone();
    let Some(Payload::Money(m)) = &mut converted.filters[0].payload else { unreachable!() };
    (m.ecb_currency, m.ecb_decimal_text, m.ecb_amount_f64) = (Some("EUR".into()), Some("4600".into()), Some(4600.0));
    let u = m.upper.as_mut().unwrap();
    (u.ecb_decimal_text, u.ecb_amount_f64) = (Some("6440".into()), Some(6440.0));
    assert_eq!(AnalyzeQueryResponse::from_msg(&converted).unwrap(), converted);
    let Some(Payload::Money(m)) = &mut converted.filters[0].payload else { unreachable!() };
    m.ecb_amount_f64 = Some(f64::NAN);
    assert!(AnalyzeQueryResponse::from_msg(&converted).unwrap_err().message.contains("money.ecb range ends"));
}

#[test]
fn dense_query_write_uses_model_default_when_bundle_is_unnormalized() {
    use crate::api::{Failure, TURBO_E_UNSUPPORTED_OPTION};
    use turbo::{TURBO_NORMALIZE_MODEL, TURBO_NORMALIZE_NONE, TURBO_PROMPT_QUERY};

    let mut seen = Vec::new();
    encode::write_dense_query_with(TURBO_NORMALIZE_NONE, |opts| {
        seen.push((opts.prompt_role, opts.normalize));
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, vec![(TURBO_PROMPT_QUERY, TURBO_NORMALIZE_MODEL)]);

    let mut prompt_calls = 0usize;
    let err = encode::write_dense_query_with(TURBO_NORMALIZE_NONE, |_opts| {
        prompt_calls += 1;
        Err(Failure::new(TURBO_E_UNSUPPORTED_OPTION, 3, "prompt_role unsupported"))
    })
    .unwrap_err();
    assert_eq!(prompt_calls, 1);
    assert_eq!((err.code, err.field), (TURBO_E_UNSUPPORTED_OPTION, 3));
}

#[test]
fn dense_query_write_requires_unnormalized_without_fallback_for_l2_bundles() {
    use crate::api::{Failure, TURBO_E_UNSUPPORTED_OPTION};
    use crate::status::grpc_code;
    use tonic::Code;
    use turbo::{TURBO_NORMALIZE_L2, TURBO_NORMALIZE_NONE, TURBO_PROMPT_QUERY};

    let mut seen = Vec::new();
    encode::write_dense_query_with(TURBO_NORMALIZE_L2, |opts| {
        seen.push((opts.prompt_role, opts.normalize));
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, vec![(TURBO_PROMPT_QUERY, TURBO_NORMALIZE_NONE)]);

    for field in [0u32, 3, 4] {
        let mut calls = Vec::new();
        let err = encode::write_dense_query_with(TURBO_NORMALIZE_L2, |opts| {
            calls.push(opts.normalize);
            Err(Failure::new(TURBO_E_UNSUPPORTED_OPTION, field, "option unsupported"))
        })
        .unwrap_err();
        assert_eq!(calls, vec![TURBO_NORMALIZE_NONE], "field {field} must not retry with model normalize");
        assert_eq!((err.code, err.field), (TURBO_E_UNSUPPORTED_OPTION, field));
        assert_eq!(grpc_code(err.code), Code::Unimplemented);
    }
}
