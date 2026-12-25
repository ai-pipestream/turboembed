//! Library tests for [`Index::search`], relevance ranking, facet counts,
//! device tiers, task categories, revision collapsing, and paging.

use turbo_zoo::{Component, DeviceTier, FacetCount, Index, LicenceClass, SearchQuery, Sha256, Sha512, ZooTask};

const SAMPLE_BYTES: &[u8] = b"artifact-payload";

struct EntrySpec<'a> {
    id: &'a str,
    kind: &'a str,
    component: Option<&'a str>,
    language: Option<&'a str>,
    format: &'a str,
    device_tier: Option<&'a str>,
    version: &'a str,
    title: Option<&'a str>,
    description: Option<&'a str>,
    license: &'a str,
    class: &'a str,
    file_path: &'a str,
    file_size: u64,
    bundle: Option<(&'a str, &'a str, &'a str)>,
    revisions: &'a [(&'a str, &'a str, &'a str)],
}

impl<'a> EntrySpec<'a> {
    fn model(id: &'a str) -> Self {
        EntrySpec {
            id,
            kind: "KIND_MODEL",
            component: Some("COMPONENT_POS"),
            language: Some("en"),
            format: "FORMAT_SAFETENSORS",
            device_tier: None,
            version: "1",
            title: None,
            description: None,
            license: "Apache-2.0",
            class: "CLASS_PERMISSIVE",
            file_path: "model.safetensors",
            file_size: SAMPLE_BYTES.len() as u64,
            bundle: None,
            revisions: &[],
        }
    }

    fn to_json(&self) -> String {
        let mut fields = Vec::new();
        fields.push(format!(r#""id": "{}""#, self.id));
        if self.bundle.is_some() {
            fields.push(r#""type": "TYPE_ENCODER_BUNDLE""#.to_owned());
        }
        fields.push(format!(r#""kind": "{}""#, self.kind));
        if let Some(c) = self.component {
            fields.push(format!(r#""component": "{c}""#));
        }
        if let Some(l) = self.language {
            fields.push(format!(r#""language": "{l}""#));
        }
        fields.push(format!(r#""format": "{}""#, self.format));
        if let Some(tier) = self.device_tier {
            fields.push(format!(r#""device_tier": "{tier}""#));
        }
        fields.push(format!(r#""version": "{}""#, self.version));
        if let Some(title) = self.title {
            fields.push(format!(r#""title": "{title}""#));
        }
        if let Some(desc) = self.description {
            fields.push(format!(r#""description": "{desc}""#));
        }
        fields.push(format!(r#""license": "{}""#, self.license));
        fields.push(format!(r#""license_terms": "https://example.org/{}/LICENSE""#, self.id));
        fields.push(r#""trained_on": []"#.to_owned());
        fields.push(format!(r#""class": "{}""#, self.class));
        fields.push(format!(r#""attribution": "Attribution for {}.""#, self.id));
        if self.class == "CLASS_LOCAL_ONLY" {
            fields.push(format!(r#""origin": "https://example.org/{}/""#, self.id));
        }
        if let Some((model, rev, task)) = self.bundle {
            fields.push(format!(r#""bundle": {{"model": "{model}", "revision": "{rev}", "task": "{task}"}}"#));
        }
        let sha256 = Sha256::of(SAMPLE_BYTES);
        let sha512 = Sha512::of(SAMPLE_BYTES);
        let mut files = vec![format!(
            r#"{{"path": "{}", "url": "https://example.org/{}/{}", "size": {}, "sha256": "{sha256}", "sha512": "{sha512}"}}"#,
            self.file_path, self.id, self.file_path, self.file_size
        )];
        if self.bundle.is_some() && self.file_path != "manifest.json" {
            files.insert(
                0,
                format!(
                    r#"{{"path": "manifest.json", "url": "https://example.org/{}/manifest.json", "size": {}, "sha256": "{sha256}", "sha512": "{sha512}"}}"#,
                    self.id,
                    SAMPLE_BYTES.len()
                ),
            );
        }
        fields.push(format!(r#""files": [{}]"#, files.join(", ")));
        if !self.revisions.is_empty() {
            let revs: Vec<String> = self
                .revisions
                .iter()
                .map(|(date, reason, rev_path)| {
                    format!(
                        r#"{{"date": "{date}", "reason": "{reason}", "files": [{{"path": "{rev_path}", "url": "https://example.org/{}/{date}/{rev_path}", "size": {}, "sha256": "{sha256}", "sha512": "{sha512}"}}]}}"#,
                        self.id, self.file_size
                    )
                })
                .collect();
            fields.push(format!(r#""revisions": [{}]"#, revs.join(", ")));
        }
        format!("{{{}}}", fields.join(", "))
    }
}

fn build_index(entries: &[EntrySpec<'_>]) -> Index {
    let body: Vec<String> = entries.iter().map(EntrySpec::to_json).collect();
    let json = format!(r#"{{"zoo_version": 1, "artifacts": [{}]}}"#, body.join(", "));
    Index::parse(json.as_bytes()).unwrap()
}

fn ids<'a>(results: &turbo_zoo::SearchResults<'a>) -> Vec<&'a str> {
    results.items.iter().map(|a| a.id.as_str()).collect()
}

#[test]
fn builtin_index_search_covers_all_entries_and_facet_dimensions() {
    let index = Index::builtin();
    let all = index.search(&SearchQuery::default().with_limit(200));
    assert_eq!(all.total, index.list().len());
    assert_eq!(all.items.len(), all.total);

    let sorted_check: Vec<&str> = all.items.iter().map(|a| a.id.as_str()).collect();
    let mut expected_sorted = sorted_check.clone();
    expected_sorted.sort_unstable();
    assert_eq!(sorted_check, expected_sorted, "empty query tie-breaks lexicographically by id");

    let sum = |counts: &[usize]| -> usize { counts.iter().sum() };
    let class_sum = sum(&all.facets.licence_class.iter().map(|f| f.count).collect::<Vec<_>>());
    let lang_sum = sum(&all.facets.language.iter().map(|f| f.count).collect::<Vec<_>>());
    let task_sum = sum(&all.facets.task.iter().map(|f| f.count).collect::<Vec<_>>());
    assert_eq!(class_sum, all.total);
    assert_eq!(lang_sum, all.total);
    assert_eq!(task_sum, all.total);

    let dataset_count = all.facets.task.iter().find(|f| f.value == ZooTask::Dataset).map_or(0, |f| f.count);
    let tier_sum = sum(&all.facets.device_tier.iter().map(|f| f.count).collect::<Vec<_>>());
    assert_eq!(tier_sum + dataset_count, all.total, "every non-dataset builtin entry has a device tier");
}

#[test]
fn free_text_query_matches_id_title_and_description_and_ranks_by_relevance() {
    let entries = [
        EntrySpec {
            title: Some("General Model"),
            description: Some("Unrelated sequence scorer"),
            ..EntrySpec::model("delta-other")
        },
        EntrySpec {
            title: Some("Plain Sequence Model"),
            description: Some("Uses the zephyr attention block on spans"),
            ..EntrySpec::model("gamma-desc")
        },
        EntrySpec {
            title: Some("Zephyr Tagger"),
            description: Some("Standard token tagger"),
            ..EntrySpec::model("beta-title")
        },
        EntrySpec {
            title: Some("Standard Tagger"),
            description: Some("Standard token tagger"),
            ..EntrySpec::model("alpha-zephyr-mid")
        },
        EntrySpec {
            title: Some("Standard Tagger"),
            description: Some("Standard token tagger"),
            ..EntrySpec::model("zephyr-prefix")
        },
        EntrySpec {
            title: Some("Standard Tagger"),
            description: Some("Standard token tagger"),
            ..EntrySpec::model("zephyr")
        },
    ];
    let index = build_index(&entries);

    let res = index.search(&SearchQuery::new("ZEPHYR"));
    assert_eq!(res.total, 5);
    assert_eq!(ids(&res), ["zephyr", "zephyr-prefix", "alpha-zephyr-mid", "beta-title", "gamma-desc"]);

    // Multi-term AND query spanning id and description.
    let multi = index.search(&SearchQuery::new("gamma spans"));
    assert_eq!(ids(&multi), ["gamma-desc"]);
    assert_eq!(index.search(&SearchQuery::new("gamma missing")).total, 0);
}

#[test]
fn unicode_case_folding_and_deterministic_id_tie_breaking_hold() {
    let entries = [
        EntrySpec {
            title: Some("Gro\u{1e9e}e Stra\u{00df}e Analyzer"),
            description: Some("İstanbul Λόγος corpus head"),
            ..EntrySpec::model("unicode-b")
        },
        EntrySpec {
            title: Some("Grosse Strasse Analyzer"),
            description: Some("istanbul λόγοσ corpus head"),
            ..EntrySpec::model("unicode-a")
        },
    ];
    let index = build_index(&entries);

    for q in ["grosse", "GROẞE", "straße", "istanbul", "İSTANBUL", "λόγος", "ΛΌΓΟΣ"] {
        let res = index.search(&SearchQuery::new(q));
        assert_eq!(ids(&res), ["unicode-a", "unicode-b"], "query {q:?}");
    }
}

#[test]
fn each_filter_narrows_results_individually_and_combined() {
    let entries = [
        EntrySpec {
            component: Some("COMPONENT_DENSE_ENCODER"),
            language: Some("en"),
            format: "FORMAT_BUNDLE",
            file_size: 16 * 1024 * 1024,
            bundle: Some(("org/edge-embed", "1", "TASK_EMBED")),
            ..EntrySpec::model("edge-embed-en")
        },
        EntrySpec {
            component: Some("COMPONENT_RERANKER"),
            language: Some("mul"),
            license: "CC-BY-SA-4.0",
            class: "CLASS_SHARE_ALIKE",
            file_size: 200 * 1024 * 1024,
            ..EntrySpec::model("cpu-rerank-mul")
        },
        EntrySpec {
            component: Some("COMPONENT_RELATION_EXTRACTOR"),
            language: Some("en"),
            license: "CC-BY-NC-SA-4.0",
            class: "CLASS_LOCAL_ONLY",
            file_size: 900 * 1024 * 1024,
            ..EntrySpec::model("gpu-rel-en")
        },
        EntrySpec {
            component: Some("COMPONENT_DENSE_ENCODER"),
            language: Some("en"),
            file_path: "openvino/model.xml",
            file_size: 120 * 1024 * 1024,
            ..EntrySpec::model("npu-embed-en")
        },
        EntrySpec {
            component: Some("COMPONENT_ENTITY_EXTRACTOR"),
            language: Some("es"),
            file_path: "hailo/model-hailo10h.hef",
            file_size: 40 * 1024 * 1024,
            ..EntrySpec::model("hailo-ner-es")
        },
        EntrySpec {
            kind: "KIND_DATASET",
            component: None,
            language: Some("es"),
            format: "FORMAT_CONLLU",
            file_path: "train.conllu",
            ..EntrySpec::model("dataset-es")
        },
    ];
    let index = build_index(&entries);

    assert_eq!(
        ids(&index.search(&SearchQuery::default().with_component(Component::DenseEncoder))),
        ["edge-embed-en", "npu-embed-en"]
    );
    assert_eq!(
        ids(&index.search(&SearchQuery::default().with_language("es".parse().unwrap()))),
        ["dataset-es", "hailo-ner-es"]
    );
    assert_eq!(
        ids(&index.search(&SearchQuery::default().with_licence_class(LicenceClass::ShareAlike))),
        ["cpu-rerank-mul"]
    );
    assert_eq!(ids(&index.search(&SearchQuery::default().with_licence_class(LicenceClass::LocalOnly))), ["gpu-rel-en"]);
    assert!(index.search(&SearchQuery::default().with_licence_class(LicenceClass::Refused)).items.is_empty());

    assert_eq!(
        ids(&index.search(&SearchQuery::default().with_task(ZooTask::Embed))),
        ["edge-embed-en", "npu-embed-en"]
    );
    assert_eq!(ids(&index.search(&SearchQuery::default().with_task(ZooTask::Rerank))), ["cpu-rerank-mul"]);
    assert_eq!(
        ids(&index.search(&SearchQuery::default().with_task(ZooTask::Extraction))),
        ["gpu-rel-en", "hailo-ner-es"]
    );
    assert_eq!(ids(&index.search(&SearchQuery::default().with_task(ZooTask::Dataset))), ["dataset-es"]);

    assert_eq!(ids(&index.search(&SearchQuery::default().with_device_tier(DeviceTier::Edge))), ["edge-embed-en"]);
    assert_eq!(ids(&index.search(&SearchQuery::default().with_device_tier(DeviceTier::Cpu))), ["cpu-rerank-mul"]);
    assert_eq!(ids(&index.search(&SearchQuery::default().with_device_tier(DeviceTier::Gpu))), ["gpu-rel-en"]);
    assert_eq!(ids(&index.search(&SearchQuery::default().with_device_tier(DeviceTier::Npu))), ["npu-embed-en"]);
    assert_eq!(ids(&index.search(&SearchQuery::default().with_device_tier(DeviceTier::Hailo))), ["hailo-ner-es"]);

    let combined = SearchQuery::new("embed")
        .with_component(Component::DenseEncoder)
        .with_language("en".parse().unwrap())
        .with_licence_class(LicenceClass::Permissive)
        .with_task(ZooTask::Embed)
        .with_device_tier(DeviceTier::Npu);
    assert_eq!(ids(&index.search(&combined)), ["npu-embed-en"]);
}

#[test]
fn paging_preserves_total_and_unpaged_facets_without_gaps_or_duplicates() {
    let index = Index::builtin();
    let full = index.search(&SearchQuery::default().with_limit(200));
    let expected_ids = ids(&full);

    let page_size = 7;
    let mut collected = Vec::new();
    let mut offset = 0;
    while offset < full.total {
        let page = index.search(&SearchQuery::default().with_offset(offset).with_limit(page_size));
        assert_eq!(page.total, full.total);
        assert_eq!(page.offset, offset);
        assert_eq!(page.limit, page_size);
        assert_eq!(page.facets, full.facets, "page at offset {offset} must carry unpaged facets");
        assert!(page.items.len() <= page_size && !page.items.is_empty());
        collected.extend(ids(&page));
        offset += page_size;
    }
    assert_eq!(collected, expected_ids);

    // Out-of-range offset returns empty items while keeping accurate total and facets.
    let past_end = index.search(&SearchQuery::default().with_offset(full.total + 10).with_limit(5));
    assert!(past_end.items.is_empty());
    assert_eq!(past_end.total, full.total);
    assert_eq!(past_end.facets, full.facets);

    // limit == 0 acts as a count-and-facets-only query in the library API.
    let count_only = index.search(&SearchQuery::default().with_limit(0));
    assert!(count_only.items.is_empty());
    assert_eq!(count_only.total, full.total);
    assert_eq!(count_only.facets, full.facets);
}

#[test]
fn all_revisions_hides_superseded_revisions_by_default_and_keeps_distinct_device_tiers() {
    let entries = [
        EntrySpec {
            component: Some("COMPONENT_DENSE_ENCODER"),
            format: "FORMAT_BUNDLE",
            version: "1",
            bundle: Some(("org/tiny-embed", "1", "TASK_EMBED")),
            ..EntrySpec::model("tiny-embed-r1")
        },
        EntrySpec {
            component: Some("COMPONENT_DENSE_ENCODER"),
            format: "FORMAT_BUNDLE",
            version: "2",
            bundle: Some(("org/tiny-embed", "2", "TASK_EMBED")),
            ..EntrySpec::model("tiny-embed-r2")
        },
        EntrySpec {
            component: Some("COMPONENT_DENSE_ENCODER"),
            format: "FORMAT_BUNDLE",
            version: "1",
            file_path: "hailo/tiny.hef",
            bundle: Some(("org/tiny-embed", "1", "TASK_EMBED")),
            ..EntrySpec::model("tiny-embed-hailo-r1")
        },
        EntrySpec {
            version: "1",
            revisions: &[("2026-12-19", "Re-trained head on corrected token splits.", "model.safetensors")],
            ..EntrySpec::model("turbo-en-pos-head-1")
        },
        EntrySpec { version: "2", ..EntrySpec::model("turbo-en-pos-head-2") },
        EntrySpec {
            kind: "KIND_LEXICON",
            component: None,
            format: "FORMAT_TEXT",
            version: "v1",
            file_path: "words.txt",
            revisions: &[("2026-12-20", "Corrected lexicon frequency counts.", "words-rev.txt")],
            ..EntrySpec::model("en-lexicon")
        },
    ];
    let index = build_index(&entries);

    let latest = index.search(&SearchQuery::default());
    assert_eq!(ids(&latest), ["en-lexicon", "tiny-embed-hailo-r1", "tiny-embed-r2", "turbo-en-pos-head-2"]);
    assert_eq!(latest.items[0].active_revision().map(|r| r.date.as_str()), Some("2026-12-20"));
    assert_eq!(
        latest.facets.component,
        [FacetCount { value: Component::DenseEncoder, count: 2 }, FacetCount { value: Component::Pos, count: 1 },]
    );

    let all = index.search(&SearchQuery::default().with_all_revisions(true));
    assert_eq!(all.total, 8);
    assert_eq!(
        all.facets.component,
        [FacetCount { value: Component::DenseEncoder, count: 3 }, FacetCount { value: Component::Pos, count: 3 },]
    );
    assert_eq!(ids(&index.search(&SearchQuery::new("frequency counts"))), ["en-lexicon"]);
}

#[test]
fn explicit_optional_metadata_validates_and_round_trips_canonically() {
    let spec = EntrySpec {
        device_tier: Some("TIER_NPU"),
        title: Some("Custom NPU Tagger"),
        description: Some("Compiled sequence tagger for Intel NPU"),
        ..EntrySpec::model("custom-npu-tagger")
    };
    let index = build_index(&[spec]);
    let written = Index::to_canonical_json(index.list());
    assert_eq!(Index::parse(written.as_bytes()).unwrap(), index);
    let a = index.get("custom-npu-tagger").unwrap();
    assert_eq!(a.effective_title(), "Custom NPU Tagger");
    assert_eq!(a.effective_description(), "Compiled sequence tagger for Intel NPU");
    assert_eq!(a.effective_device_tier(), Some(DeviceTier::Npu));

    for (bad_field, bad_val, expected_err) in [
        ("title", "", "title"),
        ("title", " padded", "title"),
        ("title", "bad\\ntitle", "title"),
        ("description", "", "description"),
        ("description", "trailing ", "description"),
        ("description", "bad\\u007fdesc", "description"),
        ("device_tier", "TIER_QUANTUM", "is not a device tier"),
    ] {
        let mut s = EntrySpec::model("bad-meta");
        match bad_field {
            "title" => s.title = Some(bad_val),
            "description" => s.description = Some(bad_val),
            "device_tier" => s.device_tier = Some(bad_val),
            _ => unreachable!(),
        }
        let raw = format!(r#"{{"zoo_version": 1, "artifacts": [{}]}}"#, s.to_json());
        let err = Index::parse(raw.as_bytes()).unwrap_err().to_string();
        assert!(err.contains(expected_err), "{bad_field}={bad_val:?}: {err}");
    }
}
