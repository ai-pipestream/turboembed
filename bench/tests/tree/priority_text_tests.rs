//! The checks of `priority_text.rs` on the committed texts and on mutated
//! copies: each case is a wrong claim the texts could make, a handler shape
//! that could change a lane unseen, or a way the check could pass on nothing.

use super::{check, is_test_file, server_sources};

/// A line that says the search service always queues and leaves out the
/// `AnalyzeQuery`, `RerankAndHighlight` and `AnalyzeDocumentProgressive`
/// defaults.
const ALWAYS_QUEUE_LINE: &str = "- Per-call `x-turbo-priority` metadata (`interactive` or `bulk`): a call
  that sends it waits in a bounded two-lane queue in front of the
  model's session pool, within its `grpc-timeout`, before an excess
  caller is refused with `UNAVAILABLE` (`TURBO_E_BUSY`) (#2370). For
  `ModelInfer` the queue is opt-in: without the header a call with every
  session held is still refused at once with `UNAVAILABLE`, as in
  v0.1.0. The search service and `ProjectChunks` always queue, with a
  default priority when the header is absent: `interactive` for
  `Search` and `ProjectChunks`, `bulk` for `IndexDocuments` and
  `Reindex` (#2614).
";

/// An `AnalyzeStream` sentence with no fairness bound, which also has
/// document-graph batches take a session.
const STREAM_UNBOUNDED: &str = "`AnalyzeStream`
  ignores the header: its batches take a free session as `bulk` work,
  yield to queued `interactive` calls, and otherwise wait in the
  stream's own backlog (#2370).
";

/// A docs/grpc.md `AnalyzeStream` sentence with no fairness bound.
const STREAM_DOC_UNBOUNDED: &str = "`AnalyzeStream` ignores the header: its model-backed batches take an idle
session as `bulk` work, and its document-graph batches take none.";

/// A handler that reads the header in one statement and defaults it in the
/// next, the shape kserve.rs uses for ModelInfer.
const TWO_STATEMENT_HANDLER: &str = "impl Sneaky {
    async fn sneaky_call(&self, req: Request<SneakyRequest>) -> Reply<SneakyResponse> {
        let parsed = crate::priority::Priority::from_metadata(req.metadata())?;
        let priority = parsed.unwrap_or(crate::priority::Priority::Bulk);
        todo!()
    }
}
";

struct Tree {
    files: Vec<(String, String)>,
    changelog: String,
    grpc: String,
}

fn tree() -> Tree {
    let root = crate::common::workspace();
    Tree {
        files: server_sources(&root),
        changelog: std::fs::read_to_string(root.join("CHANGELOG.md")).unwrap(),
        grpc: std::fs::read_to_string(root.join("docs/grpc.md")).unwrap(),
    }
}

fn replaced(text: &str, old: &str, new: &str) -> String {
    assert!(text.contains(old), "fixture text not found: {old:?}");
    text.replacen(old, new, 1)
}

/// The CHANGELOG with its x-turbo-priority paragraph, `(start, end)`.
fn paragraph(changelog: &str) -> (usize, usize) {
    let start = changelog.find("- Per-call `x-turbo-priority`").unwrap();
    (start, start + 1 + changelog[start + 1..].find("\n- ").unwrap() + 1)
}

fn with_paragraph(changelog: &str, edit: impl Fn(&str) -> String) -> String {
    let (start, end) = paragraph(changelog);
    format!("{}{}{}", &changelog[..start], edit(&changelog[start..end]), &changelog[end..])
}

fn problems(t: &Tree, changelog: &str, grpc: &str) -> Vec<String> {
    check(&t.files, changelog, Some(grpc)).unwrap_or_else(|e| panic!("unusable input: {e}"))
}

/// `problems` holds one naming `expect`, so a case fails for its own reason.
fn says(problems: &[String], expect: &str) {
    assert!(problems.iter().any(|p| p.contains(expect)), "no problem says {expect:?}: {problems:#?}");
}

fn refused_changelog(expect: &str, edit: impl Fn(&str) -> String) {
    let t = tree();
    let changelog = with_paragraph(&t.changelog, edit);
    says(&problems(&t, &changelog, &t.grpc), expect);
}

fn refused_grpc(expect: &str, old: &str, new: &str) {
    let t = tree();
    let grpc = replaced(&t.grpc, old, new);
    says(&problems(&t, &t.changelog, &grpc), expect);
}

fn with_extra_file(name: &str) -> Result<Vec<String>, String> {
    let t = tree();
    let mut files = t.files.clone();
    files.push((format!("server/src/{name}"), TWO_STATEMENT_HANDLER.to_owned()));
    check(&files, &t.changelog, Some(&t.grpc))
}

#[test]
fn the_committed_texts_pass() {
    let t = tree();
    assert_eq!(problems(&t, &t.changelog, &t.grpc), Vec::<String>::new());
}

#[test]
fn a_line_saying_the_search_service_always_queues_is_refused() {
    refused_changelog("is not named among the calls", |_| ALWAYS_QUEUE_LINE.to_owned());
}

#[test]
fn no_server_source_is_an_error() {
    let t = tree();
    assert!(check(&[], &t.changelog, Some(&t.grpc)).is_err());
}

#[test]
fn server_source_without_handlers_is_an_error() {
    let t = tree();
    let files = [("server/src/lib.rs".to_owned(), "pub fn nothing() {}\n".to_owned())];
    assert!(check(&files, &t.changelog, Some(&t.grpc)).is_err());
}

#[test]
fn an_rpc_in_both_lanes_is_refused() {
    refused_changelog(r#"AnalyzeQuery is in ["interactive", "bulk"]"#, |p| {
        replaced(p, "`bulk` for `IndexDocuments`", "`bulk` for `AnalyzeQuery`, `IndexDocuments`")
    });
}

#[test]
fn an_rpc_in_both_lanes_after_the_bulk_attribution_is_refused() {
    refused_changelog(r#"AnalyzeQuery is in ["interactive", "bulk"]"#, |p| {
        replaced(
            p,
            "`Reindex` (#2614). `AnalyzeStream`",
            "`Reindex` (#2614) and `AnalyzeQuery` (#2370). `AnalyzeStream`",
        )
    });
}

#[test]
fn an_rpc_in_the_wrong_lane_is_refused() {
    refused_changelog(r#"Search is in ["bulk"]"#, |p| {
        let p = replaced(p, "`Search` and\n  `ProjectChunks` (#2614)", "`ProjectChunks` (#2614)");
        replaced(&p, "`bulk` for `IndexDocuments`", "`bulk` for `Search`, `IndexDocuments`")
    });
}

#[test]
fn an_rpc_missing_from_the_calls_that_use_the_queue_is_refused() {
    refused_changelog("RerankAndHighlight is not named among", |p| {
        replaced(p, "`AnalyzeQuery`, `RerankAndHighlight`, `ProjectChunks`,", "`AnalyzeQuery`, `ProjectChunks`,")
    });
}

#[test]
fn an_unknown_rpc_in_a_lane_is_refused() {
    refused_changelog("BogusCall is in a lane", |p| {
        replaced(p, "`interactive` for\n  `AnalyzeQuery`", "`interactive` for\n  `BogusCall`, `AnalyzeQuery`")
    });
}

#[test]
fn an_unknown_rpc_among_the_calls_that_use_the_queue_is_refused() {
    refused_changelog("BogusCall is named among", |p| {
        replaced(p, "`AnalyzeQuery`, `RerankAndHighlight`,", "`BogusCall`, `AnalyzeQuery`, `RerankAndHighlight`,")
    });
}

#[test]
fn an_analyze_stream_sentence_without_its_bound_is_refused() {
    refused_changelog(r#"no longer says "document-graph batches take no session""#, |p| {
        format!("{}{STREAM_UNBOUNDED}", &p[..p.find("`AnalyzeStream`").unwrap()])
    });
}

#[test]
fn model_infer_said_to_wait_without_the_header_is_refused() {
    refused_changelog(r#"no longer says "never waits""#, |p| replaced(p, "a call never\n  waits", "a call\n  waits"));
}

#[test]
fn always_queue_is_refused() {
    refused_changelog(r#"says "always queue""#, |p| replaced(p, "use the queue whenever", "always queue whenever"));
}

#[test]
fn a_missing_grpc_doc_is_an_error() {
    let t = tree();
    assert!(check(&t.files, &t.changelog, None).is_err());
}

#[test]
fn an_unknown_rpc_in_the_grpc_routing_list_is_refused() {
    refused_grpc(
        "BogusCall is in the list of routed calls",
        "`AnalyzeDocumentProgressive`, `Search`, `IndexDocuments`, and `Reindex`\nthrough",
        "`AnalyzeDocumentProgressive`, `BogusCall`, `IndexDocuments`, and `Reindex`\nthrough",
    );
}

#[test]
fn model_infer_missing_from_the_grpc_routing_list_is_refused() {
    refused_grpc(
        "ModelInfer is not in the list of routed calls",
        "routes\n`ModelInfer`, `AnalyzeQuery`",
        "routes\n`AnalyzeQuery`",
    );
}

#[test]
fn a_grpc_analyze_stream_sentence_without_its_bound_is_refused() {
    let t = tree();
    let start = t.grpc.find("`AnalyzeStream` ignores the header.").unwrap();
    let end = start + t.grpc[start..].find("backlog.").unwrap() + "backlog.".len();
    let grpc = format!("{}{STREAM_DOC_UNBOUNDED}{}", &t.grpc[..start], &t.grpc[end..]);
    says(&problems(&t, &t.changelog, &grpc), "MAX_INTERACTIVE_BURST` (8)");
}

/// The sources with kserve.rs's ModelInfer header read replaced by `read`.
fn with_model_infer_read(read: &str) -> Result<Vec<String>, String> {
    let t = tree();
    let mut files = t.files.clone();
    let kserve = files.iter_mut().find(|(p, _)| p == "server/src/kserve.rs").unwrap();
    kserve.1 = replaced(&kserve.1, "let priority = Priority::from_metadata(req.metadata())?;", read);
    check(&files, &t.changelog, Some(&t.grpc))
}

#[test]
fn a_model_infer_read_given_a_default_in_the_same_statement_is_an_error() {
    let read = "let priority = Priority::from_metadata(req.metadata())?.or(Some(Priority::Bulk));";
    let err = with_model_infer_read(read).expect_err("a defaulted ModelInfer read passed as opt-in");
    assert!(err.contains("model_infer"), "{err}");
}

#[test]
fn a_model_infer_read_defaulted_in_a_second_statement_is_an_error() {
    let read = "let priority = Priority::from_metadata(req.metadata())?;\n        let priority = priority.or(Some(Priority::Bulk));";
    let err = with_model_infer_read(read).expect_err("a rebound ModelInfer read passed as opt-in");
    assert!(err.contains("model_infer"), "{err}");
}

#[test]
fn a_model_infer_read_with_a_lane_default_is_refused() {
    let read = "let priority = Some(Priority::from_metadata(req.metadata())?.unwrap_or(Priority::Bulk));";
    let found = with_model_infer_read(read).expect("a lane default is a handler, not an error");
    says(&found, "ModelInfer is in []");
}

#[test]
fn an_rpc_attributed_to_bulk_later_in_the_grpc_sentence_is_refused() {
    refused_grpc(
        r#"Search is in ["interactive", "bulk"]"#,
        "`Reindex` queue as `bulk`.",
        "`Reindex` queue as `bulk`, and so does `Search`.",
    );
}

#[test]
fn an_rpc_named_in_the_sentence_after_the_grpc_lanes_is_not_read_as_a_lane() {
    let t = tree();
    let grpc = replaced(&t.grpc, "`Reindex` queue as `bulk`.", "`Reindex` queue as `bulk`. `Search` returns quickly.");
    assert_eq!(problems(&t, &t.changelog, &grpc), Vec::<String>::new());
}

#[test]
fn a_two_statement_handler_is_an_error() {
    let err = with_extra_file("sneaky.rs").expect_err("an unclassified header read passed");
    assert!(err.contains("sneaky_call"), "{err}");
}

#[test]
fn a_two_statement_handler_in_a_file_named_like_a_test_is_an_error() {
    let err = with_extra_file("latest_handler.rs").expect_err("a file with \"test\" in its name was skipped");
    assert!(err.contains("sneaky_call"), "{err}");
    assert!(!is_test_file("server/src/attest.rs") && is_test_file("server/src/a/b_tests.rs"));
    assert!(is_test_file("server/src/stream/testing.rs") && is_test_file("server/src/catalog/data/tests/x.rs"));
}

#[test]
fn a_grpc_doc_without_the_missing_header_sentence_is_refused() {
    refused_grpc(r#"no "When the header is absent" sentence"#, "When the header is absent,", "Without the header,");
}

#[test]
fn an_rpc_in_both_grpc_lanes_is_refused() {
    refused_grpc(
        r#"Reindex is in ["interactive", "bulk"]"#,
        "`Search` queue as\n`interactive`",
        "`Search`, and `Reindex` queue as\n`interactive`",
    );
}

/// The acquire ModelInfer's read reaches through held_session, whose
/// `deadline` is already a reference.
const MODEL_INFER_ACQUIRE: &str = "loaded.take_or_acquire_async(priority, deadline).await";

fn with_model_infer_acquire(other_path: &str) -> Result<Vec<String>, String> {
    let two_paths = format!("if loaded.task == TURBO_TASK_EMBED {{ {MODEL_INFER_ACQUIRE} }} else {{ {other_path} }}");
    let t = tree();
    let mut files = t.files.clone();
    let kserve = files.iter_mut().find(|(p, _)| p == "server/src/kserve.rs").unwrap();
    kserve.1 = replaced(&kserve.1, MODEL_INFER_ACQUIRE, &two_paths);
    check(&files, &t.changelog, Some(&t.grpc))
}

/// How kserve.rs hands ModelInfer's read to the request batcher.
const MODEL_INFER_BATCH: &str = "crate::batching::admits(&loaded, &req, priority)";

#[test]
fn a_model_infer_read_handed_to_anything_but_the_batcher_is_an_error() {
    let t = tree();
    let mut files = t.files.clone();
    let kserve = files.iter_mut().find(|(p, _)| p == "server/src/kserve.rs").unwrap();
    kserve.1 = replaced(&kserve.1, MODEL_INFER_BATCH, "crate::lanes::choose(&loaded, &req, priority)");
    let err = check(&files, &t.changelog, Some(&t.grpc)).expect_err("the read went somewhere unknown");
    assert!(err.contains("model_infer"), "{err}");
}

#[test]
fn a_batcher_that_gives_a_call_with_no_header_another_lane_is_an_error() {
    let t = tree();
    let mut files = t.files.clone();
    let batcher = files.iter_mut().find(|(p, _)| p == "server/src/batching.rs").unwrap();
    let lane = "interactive: priority == Some(Priority::Interactive)";
    batcher.1 = replaced(&batcher.1, lane, "interactive: priority != Some(Priority::Bulk)");
    let err = check(&files, &t.changelog, Some(&t.grpc)).expect_err("a call with no header went interactive");
    assert!(err.contains("server/src/batching.rs"), "{err}");
}

#[test]
fn a_batching_model_infer_the_text_is_silent_about_is_refused() {
    refused_grpc("join request batching", "it waits with the `bulk` calls\ninstead", "it is refused as before");
}

#[test]
fn a_text_that_claims_batching_no_handler_joins_is_refused() {
    let t = tree();
    let mut files = t.files.clone();
    let kserve = files.iter_mut().find(|(p, _)| p == "server/src/kserve.rs").unwrap();
    kserve.1 = replaced(&kserve.1, MODEL_INFER_BATCH, "None::<((), usize)>");
    let found = check(&files, &t.changelog, Some(&t.grpc)).expect("usable input");
    says(&found, "docs/grpc.md: says a call waits under request batching; no handler joins it");
}

#[test]
fn a_model_infer_second_path_defaulting_the_read_is_an_error() {
    let other = "loaded.take_or_acquire_async(priority.or(Some(Priority::Bulk)), &deadline).await";
    let err = with_model_infer_acquire(other).expect_err("a bulk default on a second path passed as opt-in");
    assert!(err.contains("model_infer"), "{err}");
}

#[test]
fn a_model_infer_second_path_with_a_fixed_lane_is_an_error() {
    let other = "loaded.take_or_acquire_async(Some(Priority::Bulk), &deadline).await";
    let err = with_model_infer_acquire(other).expect_err("a fixed lane on a second path passed as opt-in");
    assert!(err.contains("model_infer"), "{err}");
}

#[test]
fn a_model_infer_second_path_acquiring_another_way_is_an_error() {
    let other = "loaded.acquire_async(Priority::Bulk, &deadline).await";
    let err = with_model_infer_acquire(other).expect_err("acquire_async on a second path passed as opt-in");
    assert!(err.contains("model_infer"), "{err}");
}

#[test]
fn a_model_infer_second_path_forwarding_the_read_stays_opt_in() {
    let found = with_model_infer_acquire(MODEL_INFER_ACQUIRE).expect("two forwarding paths are still opt-in");
    assert_eq!(found, Vec::<String>::new());
}

#[test]
fn a_model_infer_second_path_taking_a_session_directly_is_an_error() {
    let err = with_model_infer_acquire("loaded.take()").expect_err("a bare take() on a second path passed as opt-in");
    assert!(err.contains("model_infer"), "{err}");
}

#[test]
fn a_model_infer_second_path_after_a_string_holding_fn_is_an_error() {
    let other = "let _s = \"fn helper\"; loaded.acquire_async(Priority::Bulk, &deadline).await";
    let err = with_model_infer_acquire(other).expect_err("an acquisition after \"fn \" in a string was not seen");
    assert!(err.contains("model_infer"), "{err}");
}

#[test]
fn a_model_infer_string_holding_fn_and_braces_stays_opt_in() {
    let one_path = format!("{{ let _s = \"fn helper }} }} '\"; {MODEL_INFER_ACQUIRE} }}");
    let t = tree();
    let mut files = t.files.clone();
    let kserve = files.iter_mut().find(|(p, _)| p == "server/src/kserve.rs").unwrap();
    kserve.1 = replaced(&kserve.1, MODEL_INFER_ACQUIRE, &one_path);
    assert_eq!(check(&files, &t.changelog, Some(&t.grpc)), Ok(Vec::new()));
}

#[test]
fn a_model_infer_second_path_after_a_brace_in_a_block_comment_is_an_error() {
    let other = "/* } /* } */ } */ loaded.acquire_async(Priority::Bulk, &deadline).await";
    let err = with_model_infer_acquire(other).expect_err("an acquisition after `}` in a block comment was not seen");
    assert!(err.contains("model_infer"), "{err}");
}

#[test]
fn a_model_infer_second_path_after_a_brace_in_a_raw_string_is_an_error() {
    let other = "let _s = r#\"\"}}}}}}}}\"#; loaded.acquire_async(Priority::Bulk, &deadline).await";
    let err = with_model_infer_acquire(other).expect_err("an acquisition after `}` in a raw string was not seen");
    assert!(err.contains("model_infer"), "{err}");
}

const HELPER_READ: &str = "let priority = Priority::from_metadata(req.metadata())?.unwrap_or(default_priority);";

/// The sources with search/service.rs's `check_rpc_headers` text `old`
/// replaced by `new`.
fn with_helper(old: &str, new: &str) -> Result<Vec<String>, String> {
    let t = tree();
    let mut files = t.files.clone();
    let service = files.iter_mut().find(|(p, _)| p == "server/src/search/service.rs").unwrap();
    service.1 = replaced(&service.1, old, new);
    check(&files, &t.changelog, Some(&t.grpc))
}

#[test]
fn a_helper_overriding_its_callers_lane_is_an_error() {
    let read =
        "let priority = Priority::from_metadata(req.metadata())?.or(Some(Priority::Bulk)).unwrap_or(default_priority);";
    let err = with_helper(HELPER_READ, read).expect_err("a helper that ignores its caller's lane passed");
    assert!(err.contains("check_rpc_headers"), "{err}");
}

#[test]
fn a_helper_with_a_fixed_lane_is_an_error() {
    let read = "let _ = default_priority;\n    let priority = Priority::from_metadata(req.metadata())?.unwrap_or(Priority::Bulk);";
    let err = with_helper(HELPER_READ, read).expect_err("a helper with a fixed lane passed");
    assert!(err.contains("check_rpc_headers"), "{err}");
}

#[test]
fn a_helper_returning_a_fixed_lane_is_an_error() {
    let err = with_helper("Ok((priority, deadline))", "Ok((Priority::Bulk, deadline))")
        .expect_err("a helper that returns a fixed lane passed");
    assert!(err.contains("check_rpc_headers"), "{err}");
}

#[test]
fn a_helper_returning_a_fixed_lane_on_an_early_path_is_an_error() {
    let early = "if req.metadata().is_empty() {\n        return Ok((Priority::Bulk, Deadline::from_request(req)?));\n    }\n    ";
    let err = with_helper(HELPER_READ, &format!("{early}{HELPER_READ}"))
        .expect_err("a helper that returns a fixed lane before its read passed");
    assert!(err.contains("check_rpc_headers"), "{err}");
}

#[test]
fn a_helper_returning_a_fixed_lane_on_a_second_path_is_an_error() {
    let second = "if req.metadata().is_empty() {\n        return Ok((Priority::Bulk, deadline));\n    }\n    Ok((priority, deadline))";
    let err = with_helper("Ok((priority, deadline))", second)
        .expect_err("a helper that returns a fixed lane beside its read passed");
    assert!(err.contains("check_rpc_headers"), "{err}");
}

/// A lane returned without an `Ok` in the helper's body: mapped from the
/// deadline, handed to another fn, or as one arm of the last expression.
#[test]
fn a_helper_returning_a_fixed_lane_without_an_ok_is_an_error() {
    let last = "Ok((priority, deadline))";
    let empty = "if req.metadata().is_empty()";
    for (old, new) in [
        (
            HELPER_READ,
            format!(
                "{empty} {{ return Deadline::from_request(req).map(|d| (Priority::Bulk, d)); }}\n    {HELPER_READ}"
            ),
        ),
        (last, format!("{empty} {{ return fixed_bulk(deadline); }}\n    {last}")),
        (last, format!("{empty} {{ fixed_bulk(deadline) }} else {{ {last} }}")),
    ] {
        let err = with_helper(old, &new).expect_err("a helper that returns a lane without an Ok passed");
        assert!(err.contains("check_rpc_headers"), "{new}: {err}");
    }
}

#[test]
fn a_burst_value_that_differs_from_the_code_is_refused() {
    let t = tree();
    let mut files = t.files.clone();
    let priority = files.iter_mut().find(|(p, _)| p == "server/src/priority.rs").unwrap();
    priority.1 = replaced(&priority.1, "MAX_INTERACTIVE_BURST: u32 = 8;", "MAX_INTERACTIVE_BURST: u32 = 4;");
    let found = check(&files, &t.changelog, Some(&t.grpc)).expect("usable input");
    says(&found, "CHANGELOG: the x-turbo-priority text no longer says \"`MAX_INTERACTIVE_BURST` (4)\"");
    says(&found, "docs/grpc.md: the x-turbo-priority text no longer says \"`MAX_INTERACTIVE_BURST` (4)\"");
}

/// The outer forwarding call in `model_infer` that delegates session
/// acquisition to `held_session`.
const MODEL_INFER_HELD: &str = "held_session(&loaded, priority, &deadline, server_span.as_ref()).await?";

fn with_kserve_edit(old: &str, new: &str) -> Result<Vec<String>, String> {
    let t = tree();
    let mut files = t.files.clone();
    let kserve = files.iter_mut().find(|(p, _)| p == "server/src/kserve.rs").unwrap();
    kserve.1 = replaced(&kserve.1, old, new);
    check(&files, &t.changelog, Some(&t.grpc))
}

#[test]
fn a_model_infer_held_session_call_defaulting_the_read_is_an_error() {
    let defaulted = "held_session(&loaded, priority.or(Some(Priority::Bulk)), &deadline, server_span.as_ref()).await?";
    let err = with_kserve_edit(MODEL_INFER_HELD, defaulted)
        .expect_err("defaulting priority at the held_session call site passed as opt-in");
    assert!(err.contains("model_infer"), "{err}");
}

#[test]
fn a_model_infer_second_held_session_call_with_a_fixed_lane_is_an_error() {
    let second = format!(
        "if loaded.task == TURBO_TASK_EMBED {{ {MODEL_INFER_HELD} }} else {{ held_session(&loaded, Some(Priority::Bulk), &deadline, server_span.as_ref()).await? }}"
    );
    let err = with_kserve_edit(MODEL_INFER_HELD, &second)
        .expect_err("a second held_session branch with a fixed lane passed as opt-in");
    assert!(err.contains("model_infer"), "{err}");
}

#[test]
fn a_model_infer_outer_body_taking_a_session_directly_is_an_error() {
    let bare = format!("if loaded.task == TURBO_TASK_EMBED {{ {MODEL_INFER_HELD} }} else {{ loaded.take().unwrap() }}");
    let err = with_kserve_edit(MODEL_INFER_HELD, &bare)
        .expect_err("a bare loaded.take() inside model_infer passed as opt-in");
    assert!(err.contains("model_infer"), "{err}");
}

#[test]
fn held_session_calling_arbitrary_methods_on_priority_is_an_error() {
    for bad in [
        "if priority.or(Some(Priority::Bulk)).is_none()",
        "let _ = priority.filter(|p| *p == Priority::Interactive); if priority.is_none()",
        "if priority.is_none().then_some(Priority::Bulk).is_none()",
    ] {
        let err = with_kserve_edit("if priority.is_none()", bad)
            .expect_err("an arbitrary method call on priority in held_session passed");
        assert!(err.contains("model_infer"), "{bad}: {err}");
    }
}

#[test]
fn comments_and_literals_do_not_change_the_helper_lane() {
    let last = "Ok((priority, deadline))";
    let with_noise = r###"// Return the parsed priority in Ok.
    let _description = r#"Ok((default_priority, return))"#;
    Ok(/* return Err( */ (priority, deadline))"###;
    assert_eq!(with_helper(last, with_noise), Ok(Vec::new()));
}
