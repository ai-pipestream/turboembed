//! Regression tests for unpaired grammar dates, composite `DateTime`
//! splitting, and ISO `T`-joined timestamps across both standalone
//! `turbo-namefind:rule-entities` and `ClockTimeEntityProjector` consensus.

use turbo_analysis::export::export;
use turbo_analysis::{Annotator, Document, Evidence, Key, Provenance, ViewId};
use turbo_analysis_layers::{Entities, Temporals, Tokens};
use turbo_kserve::proto::result::*;
use turbo_kserve::results::document::codecs;
use turbo_namefind::{DATE_ENTITY, RuleEntitiesAnnotator, TIME_ENTITY};
use turbo_tokenize::uax29::UntypedWordTokenizer;

use super::gliner_fixture;
use super::support::*;

const RULE_ENTITIES_STEP: &str = RuleEntitiesAnnotator::ID;
const RULE_TIMES_INSTANCE: &str = "rule-times";
const RULE_TEMPORAL_INSTANCE: &str = "rule-temporal";

fn expected_byte_spans<'a>(text: &str, expected: &[(&str, &'a str)]) -> Vec<(u32, u32, &'a str)> {
    let mut cursor = 0usize;
    expected
        .iter()
        .map(|&(slice, kind)| {
            let rel =
                text[cursor..].find(slice).unwrap_or_else(|| panic!("missing {slice:?} in {:?}", &text[cursor..]));
            let start = cursor + rel;
            let end = start + slice.len();
            cursor = end;
            (start as u32, end as u32, kind)
        })
        .collect()
}

type SplitCase<'a> = (&'a str, &'a [(&'a str, &'a str)], &'a [&'a str]);

#[tokio::test]
async fn unpaired_grammar_dates_split_datetimes_and_iso_t_clocks_in_standalone_and_projector_paths() {
    let (server, mut client) = serve_with(Vec::new()).await;

    let cases: &[SplitCase<'_>] = &[
        ("tomorrow", &[("tomorrow", DATE_ENTITY)], &["turbo-grammar:times"]),
        ("next Friday", &[("next Friday", DATE_ENTITY)], &["turbo-grammar:times"]),
        (
            "tomorrow at 3:30 PM",
            &[("tomorrow", DATE_ENTITY), ("3:30 PM", TIME_ENTITY)],
            &["turbo-grammar:times", "turbo-grammar:times"],
        ),
        (
            "next Friday at 3pm",
            &[("next Friday", DATE_ENTITY), ("3pm", TIME_ENTITY)],
            &["turbo-grammar:times", "turbo-grammar:times"],
        ),
        (
            "in 3 days at 5pm",
            &[("in 3 days", DATE_ENTITY), ("5pm", TIME_ENTITY)],
            &["turbo-grammar:times", "turbo-grammar:times"],
        ),
        (
            "2026-03-15T15:30:00",
            &[("2026-03-15", DATE_ENTITY), ("15:30:00", TIME_ENTITY)],
            &["turbo-numeric:temporal", "turbo-grammar:times"],
        ),
        (
            "2026-03-15T15:30:00Z",
            &[("2026-03-15", DATE_ENTITY), ("15:30:00Z", TIME_ENTITY)],
            &["turbo-numeric:temporal", "turbo-grammar:times"],
        ),
        (
            "2026-03-15T15:30:00+02:00",
            &[("2026-03-15", DATE_ENTITY), ("15:30:00+02:00", TIME_ENTITY)],
            &["turbo-numeric:temporal", "turbo-grammar:times"],
        ),
        (
            "2026-03-15T07:30:00-05:00",
            &[("2026-03-15", DATE_ENTITY), ("07:30:00-05:00", TIME_ENTITY)],
            &["turbo-numeric:temporal", "turbo-grammar:times"],
        ),
        (
            "2026-03-15T15:30:00.125Z",
            &[("2026-03-15", DATE_ENTITY), ("15:30:00.125Z", TIME_ENTITY)],
            &["turbo-numeric:temporal", "turbo-grammar:times"],
        ),
        (
            "2026-03-15T07:30-0500",
            &[("2026-03-15", DATE_ENTITY), ("07:30-0500", TIME_ENTITY)],
            &["turbo-grammar:times", "turbo-grammar:times"],
        ),
        (
            "3:30 PM on next Friday",
            &[("3:30 PM", TIME_ENTITY), ("next Friday", DATE_ENTITY)],
            &["turbo-grammar:times", "turbo-grammar:times"],
        ),
        (
            "tomorrow at 5",
            &[("tomorrow", DATE_ENTITY), ("5", TIME_ENTITY)],
            &["turbo-grammar:times", "turbo-grammar:times"],
        ),
        (
            "from next Friday 9am to 2026-03-15T17:00:00Z",
            &[
                ("next Friday", DATE_ENTITY),
                ("9am", TIME_ENTITY),
                ("2026-03-15", DATE_ENTITY),
                ("17:00:00Z", TIME_ENTITY),
            ],
            &["turbo-grammar:times", "turbo-grammar:times", "turbo-numeric:temporal", "turbo-grammar:times"],
        ),
        ("tonight", &[("tonight", TIME_ENTITY)], &["turbo-grammar:times"]),
    ];

    let standalone_steps = ["turbo-tokenize:uax29-untyped", RULE_ENTITIES_STEP];
    let projector_steps = ["turbo-tokenize:uax29-untyped", "turbo-geo:names", RULE_ENTITIES_STEP];

    for &(text, expected, expected_producers) in cases {
        let want_rows: Vec<(&str, &str, f64)> = expected.iter().map(|&(s, k)| (s, k, 0.0)).collect();
        let want_bytes = expected_byte_spans(text, expected);

        // 1. Standalone path (`StandaloneRuleEntitiesStep`).
        let (_, standalone_done) =
            run_progressive(&mut client, pipeline_req("standalone-split", text, &standalone_steps)).await;
        let standalone_doc = import_doc(&standalone_done.graph);
        let standalone_ents = standalone_doc.get::<Entities>().unwrap();
        assert_eq!(entity_rows(text, standalone_ents), want_rows, "standalone text={text:?}");
        verify_all_graph_rpcs(&mut client, "standalone-split", text, &standalone_done.graph, &want_bytes).await;

        // 2. Projector + Consensus path (`ClockTimeEntityProjector` -> `RULE_TIMES_INSTANCE`).
        let projector_text = format!("{text} in Paris.");
        let mut proj_expected: Vec<(&str, &str)> = expected.to_vec();
        proj_expected.push(("Paris", "location"));
        let mut proj_rows: Vec<(&str, &str, f64)> = proj_expected.iter().map(|&(s, k)| (s, k, 0.0)).collect();
        // The place-name step scores its names; the rules write 0.
        proj_rows.last_mut().unwrap().2 = 0.94;
        let proj_bytes = expected_byte_spans(&projector_text, &proj_expected);

        let (_, proj_done) =
            run_progressive(&mut client, pipeline_req("projector-split", &projector_text, &projector_steps)).await;
        let proj_doc = import_doc(&proj_done.graph);
        let merged = proj_doc.get::<Entities>().unwrap();
        assert_eq!(entity_rows(&projector_text, merged), proj_rows, "projector text={projector_text:?}");
        assert!(proj_doc.get_key(&Key::<Entities>::named(RULE_TIMES_INSTANCE)).is_some());
        assert!(proj_doc.get_key(&Key::<Entities>::named(RULE_TEMPORAL_INSTANCE)).is_some());

        let ev = proj_doc.get_key(&Key::<Evidence<Entities>>::DEFAULT).unwrap();
        ev.verify(&proj_doc).unwrap();
        let mut want_producers: Vec<&str> = expected_producers.to_vec();
        want_producers.push("turbo-geo:names");
        let got_producers: Vec<&str> = (0..merged.spans.len()).map(|i| ev.producer_of(i).annotator.as_str()).collect();
        assert_eq!(got_producers, want_producers, "producers for {projector_text:?}");

        verify_all_graph_rpcs(&mut client, "projector-split", &projector_text, &proj_done.graph, &proj_bytes).await;
    }

    server.stop().await;
}

#[tokio::test]
async fn iso_t_and_unpaired_dates_preserve_source_offsets_under_normalizers_and_gliner_words() {
    let (server, mut client) = serve_with(Vec::new()).await;
    client
        .load_bundle(LoadBundleRequest {
            name: "gliner".into(),
            bundle: gliner_fixture::package().to_string_lossy().into_owned(),
            sessions: 1,
            select_device: true,
            ..Default::default()
        })
        .await
        .unwrap();

    // Normalized + case-folded text with astral emoji, zero-width space inside ISO time and relative time.
    let dirty = "Zo\u{eb} \u{1f680} 2026-03-15T15:\u{200b}30:00Z and tomorrow at 3:\u{200b}30 PM in Paris.";
    let expected = [
        ("2026-03-15", DATE_ENTITY),
        ("15:\u{200b}30:00Z", TIME_ENTITY),
        ("tomorrow", DATE_ENTITY),
        ("3:\u{200b}30 PM", TIME_ENTITY),
        ("Paris", "location"),
    ];
    let want_bytes = expected_byte_spans(dirty, &expected);
    let steps = [
        "turbo:normalize:invisible",
        "turbo:normalize:case-fold",
        "turbo-tokenize:uax29-untyped",
        RULE_ENTITIES_STEP,
        "turbo-geo:names",
    ];
    let (_, complete) = run_progressive(&mut client, pipeline_req("dirty-iso-t", dirty, &steps)).await;
    let doc = import_doc(&complete.graph);
    let merged = doc.get::<Entities>().unwrap();
    assert_eq!(merged.spans.view(), ViewId::SOURCE);
    let got: Vec<(&str, &str)> = entity_rows(dirty, merged).into_iter().map(|(s, k, _)| (s, k)).collect();
    assert_eq!(got, expected);
    verify_all_graph_rpcs(&mut client, "dirty-iso-t", dirty, &complete.graph, &want_bytes).await;

    // Seeded empty Temporals layer still splits ISO T timestamps in standalone rule-entities.
    let iso_text = "2026-03-15T15:30:00";
    let mut seeded = Document::new(iso_text);
    let view = seeded.get::<turbo_analysis::View>().unwrap().clone();
    let (toks,) = Annotator::annotate(&UntypedWordTokenizer::default(), (&view, None)).unwrap();
    seeded.add(&Key::<Tokens>::DEFAULT, toks, Provenance::by("turbo-tokenize:uax29-untyped")).unwrap();
    seeded.add(&Key::<Temporals>::DEFAULT, Temporals::new(ViewId::SOURCE), Provenance::by("seed:empty")).unwrap();
    let mut seeded_req = pipeline_req("empty-temporals-iso", "", &[RULE_ENTITIES_STEP]);
    seeded_req.initial_graph = export(&seeded, codecs()).unwrap().to_bytes().unwrap();
    let (_, seeded_done) = run_progressive(&mut client, seeded_req).await;
    let seeded_doc = import_doc(&seeded_done.graph);
    assert_eq!(
        entity_rows(iso_text, seeded_doc.get::<Entities>().unwrap()),
        [("2026-03-15", DATE_ENTITY, 0.0), ("15:30:00", TIME_ENTITY, 0.0)]
    );

    // Single whitespace token (`turbo-tokenize:gliner-words`) covering both date and time of `2026-03-15T15:30:00Z`.
    let gliner_text = "Ann met Paris. 2026-03-15T15:30:00Z tomorrow.";
    let mut gliner_req = pipeline_req(
        "gliner-words-iso-t",
        gliner_text,
        &["turbo-tokenize:gliner-words", "turbo:subwords", "turbo:gliner", RULE_ENTITIES_STEP],
    );
    gliner_req.model = "gliner".into();
    gliner_req.open_span = Some(OpenSpanSchema {
        labels: vec!["person".into(), "org".into()],
        threshold: Some(0.0),
        ..Default::default()
    });
    let (_, gliner_done) = run_progressive(&mut client, gliner_req).await;
    let gliner_doc = import_doc(&gliner_done.graph);
    let gliner_merged = gliner_doc.get::<Entities>().unwrap();
    let gliner_rows = entity_rows(gliner_text, gliner_merged);
    for (slice, kind) in [("2026-03-15", DATE_ENTITY), ("15:30:00Z", TIME_ENTITY), ("tomorrow", DATE_ENTITY)] {
        assert!(
            gliner_rows.iter().any(|&(s, k, _)| s == slice && k == kind),
            "missing {slice:?} ({kind}) in {gliner_rows:?}"
        );
    }

    // Seeded `Times` with custom producer preserves custom provenance on unpaired dates and ISO T clock times,
    // while `Temporals` retains dateline-resolved `"tomorrow"` provenance.
    let mix = "2026-03-15T15:30:00Z tomorrow at 3:30 PM and next Friday at 5pm in Paris.";
    let mut custom_doc = Document::new(mix);
    let custom_view = custom_doc.get::<turbo_analysis::View>().unwrap().clone();
    let (custom_toks,) = Annotator::annotate(&UntypedWordTokenizer::default(), (&custom_view, None)).unwrap();
    custom_doc.add(&Key::<Tokens>::DEFAULT, custom_toks, Provenance::by("turbo-tokenize:uax29-untyped")).unwrap();
    let (custom_times,) = turbo_grammar::TimeAnnotator::english().annotate((&custom_view, None)).unwrap();
    custom_doc
        .add(
            &turbo_analysis::Key::<turbo_analysis_layers::Times>::DEFAULT,
            custom_times,
            Provenance::by("seed:custom-times"),
        )
        .unwrap();
    let mut custom_req = pipeline_req("seeded-custom-times-split", "", &["turbo-geo:names", RULE_ENTITIES_STEP]);
    custom_req.initial_graph = export(&custom_doc, codecs()).unwrap().to_bytes().unwrap();
    let (_, custom_done) = run_progressive(&mut client, custom_req).await;
    let out_doc = import_doc(&custom_done.graph);
    let out_ents = out_doc.get::<Entities>().unwrap();
    let custom_expected = [
        ("2026-03-15", DATE_ENTITY),
        ("15:30:00Z", TIME_ENTITY),
        ("tomorrow", DATE_ENTITY),
        ("3:30 PM", TIME_ENTITY),
        ("next Friday", DATE_ENTITY),
        ("5pm", TIME_ENTITY),
        ("Paris", "location"),
    ];
    let mut custom_rows: Vec<(&str, &str, f64)> = custom_expected.iter().map(|&(s, k)| (s, k, 0.0)).collect();
    custom_rows.last_mut().unwrap().2 = 0.94;
    assert_eq!(entity_rows(mix, out_ents), custom_rows);
    let out_ev = out_doc.get_key(&Key::<Evidence<Entities>>::DEFAULT).unwrap();
    out_ev.verify(&out_doc).unwrap();
    let got_producers: Vec<&str> =
        (0..out_ents.spans.len()).map(|i| out_ev.producer_of(i).annotator.as_str()).collect();
    assert_eq!(
        got_producers,
        [
            "turbo-numeric:temporal",
            "seed:custom-times",
            "turbo-numeric:temporal",
            "seed:custom-times",
            "seed:custom-times",
            "seed:custom-times",
            "turbo-geo:names",
        ]
    );

    // Adjacent ISO timestamps and dateline + "in 3 days at 5pm" in standalone mode.
    let dateline_text = "Dated 2026-03-15: in 3 days at 5pm, next Friday, and 2026-03-16T09:00:00Z.";
    let (_, dl_done) = run_progressive(
        &mut client,
        pipeline_req("dateline-mix", dateline_text, &["turbo-tokenize:uax29-untyped", RULE_ENTITIES_STEP]),
    )
    .await;
    let dl_doc = import_doc(&dl_done.graph);
    assert_eq!(
        entity_rows(dateline_text, dl_doc.get::<Entities>().unwrap()),
        [
            ("2026-03-15", DATE_ENTITY, 0.0),
            ("in 3 days", DATE_ENTITY, 0.0),
            ("5pm", TIME_ENTITY, 0.0),
            ("next Friday", DATE_ENTITY, 0.0),
            ("2026-03-16", DATE_ENTITY, 0.0),
            ("09:00:00Z", TIME_ENTITY, 0.0),
        ]
    );

    server.stop().await;
}
