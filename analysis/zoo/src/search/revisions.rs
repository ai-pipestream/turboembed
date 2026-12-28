//! Revision-series collapsing for [`Index::search`](crate::Index::search)
//! when `all_revisions` is `false`.

use std::collections::BTreeMap;

use crate::index::{Artifact, Component, DeviceTier, Format, Kind, Task};

/// Keeps every artifact when `all_revisions` is `true`, or only the latest
/// revision of each logical artifact series when `all_revisions` is `false`.
pub(super) fn select_revisions(artifacts: &[Artifact], all_revisions: bool) -> Vec<&Artifact> {
    if all_revisions {
        return artifacts.iter().collect();
    }
    let mut latest: BTreeMap<SeriesKey<'_>, (SeriesRank<'_>, usize, &Artifact)> = BTreeMap::new();
    for (pos, artifact) in artifacts.iter().enumerate() {
        let (key, rank) = series_of(artifact, pos);
        match latest.get(&key) {
            Some((best_rank, _, _)) if *best_rank >= rank => {}
            _ => {
                latest.insert(key, (rank, pos, artifact));
            }
        }
    }
    let mut kept: Vec<(usize, &Artifact)> = latest.into_values().map(|(_, pos, a)| (pos, a)).collect();
    kept.sort_by_key(|(pos, _)| *pos);
    kept.into_iter().map(|(_, a)| a).collect()
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum SeriesKey<'a> {
    Bundle {
        model: &'a str,
        task: Task,
        component: Option<Component>,
        language: Option<&'a str>,
        device_tier: Option<DeviceTier>,
    },
    Stem {
        stem: &'a str,
        kind: Kind,
        component: Option<Component>,
        language: Option<&'a str>,
        format: Format,
        device_tier: Option<DeviceTier>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum BaseVersion<'a> {
    Unnumbered,
    Numeric(u64),
    Lexical(&'a str),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct SeriesRank<'a> {
    base: BaseVersion<'a>,
    revision_stamp: Option<&'a str>,
    artifact_version: BaseVersion<'a>,
    index_pos: usize,
}

fn series_of(a: &Artifact, pos: usize) -> (SeriesKey<'_>, SeriesRank<'_>) {
    let language = a.language.as_ref().map(|l| l.as_str());
    let device_tier = a.effective_device_tier();
    let active_stamp = a.active_revision().map(|r| r.date.as_str());
    let (ver_base_str, ver_stamp) = split_revision_suffix(a.version.as_str());
    let (_, id_stamp) = split_revision_suffix(a.id.as_str());

    if let Some(bundle) = &a.bundle {
        let (rev_base_str, rev_stamp) = split_revision_suffix(bundle.revision.as_str());
        let key = SeriesKey::Bundle {
            model: bundle.model.as_str(),
            task: bundle.task,
            component: a.component,
            language,
            device_tier,
        };
        let rank = SeriesRank {
            base: parse_base_version(rev_base_str),
            revision_stamp: active_stamp.or(rev_stamp).or(ver_stamp).or(id_stamp),
            artifact_version: parse_base_version(ver_base_str),
            index_pos: pos,
        };
        return (key, rank);
    }

    let (id_without_rev, _) = split_revision_suffix(a.id.as_str());
    let stamp = active_stamp.or(ver_stamp).or(id_stamp);
    if is_digits(ver_base_str)
        && let Some(stem) = id_without_rev.strip_suffix(ver_base_str).and_then(|p| p.strip_suffix('-'))
        && !stem.is_empty()
    {
        let num = ver_base_str.parse::<u64>().unwrap_or(0);
        let key =
            SeriesKey::Stem { stem, kind: a.kind, component: a.component, language, format: a.format, device_tier };
        let rank = SeriesRank {
            base: BaseVersion::Numeric(num),
            revision_stamp: stamp,
            artifact_version: BaseVersion::Numeric(num),
            index_pos: pos,
        };
        return (key, rank);
    }

    let key = SeriesKey::Stem {
        stem: id_without_rev,
        kind: a.kind,
        component: a.component,
        language,
        format: a.format,
        device_tier,
    };
    let rank = SeriesRank {
        base: BaseVersion::Unnumbered,
        revision_stamp: stamp,
        artifact_version: if stamp.is_some() { parse_base_version(ver_base_str) } else { BaseVersion::Unnumbered },
        index_pos: pos,
    };
    (key, rank)
}

fn split_revision_suffix(text: &str) -> (&str, Option<&str>) {
    if let Some((base, stamp)) = text.rsplit_once("-revision-")
        && !base.is_empty()
        && is_revision_stamp(stamp)
    {
        return (base, Some(stamp));
    }
    if let Some(base) = text.strip_suffix("-no-revision")
        && !base.is_empty()
    {
        return (base, None);
    }
    (text, None)
}

fn is_revision_stamp(stamp: &str) -> bool {
    !stamp.is_empty()
        && stamp.bytes().next().is_some_and(|b| b.is_ascii_digit())
        && stamp.bytes().all(|b| b.is_ascii_digit() || b == b'-')
}

fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn parse_base_version(s: &str) -> BaseVersion<'_> {
    if is_digits(s)
        && let Ok(num) = s.parse::<u64>()
    {
        BaseVersion::Numeric(num)
    } else {
        BaseVersion::Lexical(s)
    }
}
