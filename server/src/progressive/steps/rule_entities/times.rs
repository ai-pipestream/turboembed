//! Cased-view [`TimeAnnotator`] adapter and composite `DateTime` clock-time
//! splitter for `"turbo-namefind:rule-entities"`.

use std::any::{Any, TypeId};
use std::ops::Range;

use turbo_analysis::annotate::{AnchorUse, Step};
use turbo_analysis::{Annotator, Document, Error, Ix, Key, KeyId, Span, View, ViewId};
use turbo_analysis_layers::{DateTime, DocumentDate, Temporals, TimeKind, Times, Tokens};
use turbo_grammar::TimeAnnotator;
use turbo_namefind::span_token_range;

use super::super::super::normalize::{check_required_inputs, store_single};

/// Runs [`TimeAnnotator`] on `norm_view` with optional [`DocumentDate`] and
/// projects [`Times`] back to [`ViewId::SOURCE`].
pub(super) struct NormalizedTimesStep {
    pub(super) annotator: TimeAnnotator,
    pub(super) norm_view: &'static str,
}

impl Step for NormalizedTimesStep {
    fn id(&self) -> &'static str {
        TimeAnnotator::ID
    }

    fn version(&self) -> &'static str {
        TimeAnnotator::VERSION
    }

    fn reads(&self) -> Vec<KeyId> {
        vec![Key::<View>::named(self.norm_view).id(), Key::<DocumentDate>::DEFAULT.id()]
    }

    fn required(&self) -> Vec<bool> {
        vec![true, false]
    }

    fn writes(&self) -> Vec<KeyId> {
        vec![Key::<Times>::DEFAULT.id()]
    }

    fn anchors(&self) -> Vec<AnchorUse> {
        vec![AnchorUse::None]
    }

    fn config_hash(&self) -> u64 {
        self.annotator.config_hash()
    }

    fn compute(&self, docs: &[Document]) -> Box<dyn Any + Send> {
        let view_key = Key::<View>::named(self.norm_view);
        let req = [view_key.id()];
        let out: Vec<Option<Result<Times, Error>>> = docs
            .iter()
            .map(|doc| {
                if let Some(why) = check_required_inputs(doc, &req) {
                    return Some(Err(Error::Skipped(why)));
                }
                Some((|| {
                    let view = doc.require(&view_key)?;
                    let (times,) = self.annotator.annotate((view, doc.get::<DocumentDate>()))?;
                    doc.project_layer(&times, ViewId::SOURCE)
                })())
            })
            .collect();
        Box::new(out)
    }

    fn store(&self, out: Box<dyn Any + Send>, docs: &mut [Document], status: &mut [Result<(), Error>]) {
        let view_id = Key::<View>::named(self.norm_view).id();
        let date_id = Key::<DocumentDate>::DEFAULT.id();
        store_single(
            out,
            Key::<Times>::DEFAULT,
            &self.annotator,
            |doc| {
                let mut reads = vec![view_id];
                if doc.present(date_id) {
                    reads.push(date_id);
                }
                reads
            },
            docs,
            status,
        );
    }
}

pub(super) enum ClockTimes<'a> {
    Borrowed(&'a Times),
    Owned(Box<Times>),
}

impl ClockTimes<'_> {
    pub(super) fn as_times(&self) -> &Times {
        match self {
            ClockTimes::Borrowed(t) => t,
            ClockTimes::Owned(t) => t,
        }
    }
}

fn time_extraction_view(doc: &Document) -> Result<&View, Error> {
    if let Some(prov) = doc.provenance(Key::<Times>::DEFAULT.id())
        && let Some(view_key) = prov.reads.iter().find(|k| k.ty == TypeId::of::<View>())
        && let Some(view) = doc.get_key(&Key::<View>::named(view_key.name))
    {
        return Ok(view);
    }
    doc.require(&Key::<View>::DEFAULT)
}

fn map_between(doc: &Document, from: ViewId, to: ViewId, span: Span) -> Result<Span, Error> {
    if from == to { Ok(span) } else { doc.map_span(from, to, span) }
}

/// Binary-searches the sorted `Temporals` spans for the contiguous index range
/// overlapping `span` in `O(log M)` time with zero allocations.
#[inline]
fn overlapping_temporals(temp: &Temporals, span: Span) -> Range<usize> {
    if span.start >= span.end {
        return 0..0;
    }
    let ts = temp.spans.text_spans();
    let first = ts.end.partition_point(|&e| e <= span.start);
    let end = ts.start.partition_point(|&s| s < span.end);
    first..end.max(first)
}

/// Extracts pure clock-time mentions from `times`, splitting composite
/// `DateTime` / `DateTimeRange` grammar mentions (such as
/// `"March 15, 2026 at 3:30 PM"`) around overlapping `temporals` date spans so
/// both `"date"` and `"time"` entities survive without duplicate `"date"` spans.
pub(super) fn resolved_clock_times<'a>(
    doc: &Document,
    tokens: &Tokens,
    temporals: Option<&Temporals>,
    times: &'a Times,
) -> Result<ClockTimes<'a>, Error> {
    let Some(temp) = temporals.filter(|t| !t.spans.is_empty()) else {
        return Ok(ClockTimes::Borrowed(times));
    };
    let needs_split = times.spans.iter().any(|(ix, span)| {
        matches!(times.kind[ix.get()], TimeKind::DateTime | TimeKind::DateTimeRange)
            && !overlapping_temporals(temp, span).is_empty()
    });
    if !needs_split {
        return Ok(ClockTimes::Borrowed(times));
    }

    let time_view = time_extraction_view(doc)?;
    let vid = time_view.id();
    let src = tokens.spans.view();
    let tok_ts = tokens.spans.text_spans();
    let reference = doc.get::<DocumentDate>().and_then(|d| d.date).map(DateTime::midnight);
    let annotator = TimeAnnotator::english();

    let mut out = Times::new(src);
    let mut gaps: Vec<(u32, u32)> = Vec::with_capacity(4);
    let mut last_end = 0u32;
    for (ix, span) in times.spans.iter() {
        let m = times.get(ix);
        if matches!(m.kind, TimeKind::Time | TimeKind::TimeRange) {
            if span.start >= last_end {
                last_end = span.end;
                out.push(m);
            }
            continue;
        }
        if !matches!(m.kind, TimeKind::DateTime | TimeKind::DateTimeRange) {
            continue;
        }
        let ov = overlapping_temporals(temp, span);
        if ov.is_empty() {
            continue;
        }
        let m_v = map_between(doc, src, vid, span)?;
        gaps.clear();
        let mut cur = m_v.start;
        for d_idx in ov.clone() {
            let d = temp.spans.get(Ix::new(d_idx as u32));
            let d_v = map_between(doc, src, vid, d)?;
            if cur < d_v.start {
                gaps.push((cur, d_v.start.min(m_v.end)));
            }
            cur = cur.max(d_v.end.min(m_v.end));
        }
        if cur < m_v.end {
            gaps.push((cur, m_v.end));
        }
        for &(g_start, g_end) in &gaps {
            let Some(sub_text) = time_view.text().get(g_start as usize..g_end as usize) else { continue };
            let sub_times = annotator.find(sub_text, vid, reference);
            for (sub_ix, rel) in sub_times.spans.iter() {
                let mut sub_m = sub_times.get(sub_ix);
                if !matches!(sub_m.kind, TimeKind::Time | TimeKind::TimeRange) {
                    continue;
                }
                let src_span = map_between(doc, vid, src, Span::new(g_start + rel.start, g_start + rel.end))?;
                if !overlapping_temporals(temp, src_span).is_empty() {
                    continue;
                }
                let Some(tok_range) = span_token_range(tokens, src_span) else { continue };
                let tok_envelope = Span::new(tok_ts.start[tok_range.start.get()], tok_ts.end[tok_range.end.get() - 1]);
                let tok_clash = overlapping_temporals(temp, tok_envelope).any(|d_idx| {
                    span_token_range(tokens, temp.spans.get(Ix::new(d_idx as u32)))
                        .is_some_and(|r| tok_range.start < r.end && r.start < tok_range.end)
                });
                if !tok_clash && src_span.start >= last_end {
                    last_end = src_span.end;
                    sub_m.span = src_span;
                    out.push(sub_m);
                }
            }
        }
    }
    Ok(ClockTimes::Owned(Box::new(out)))
}
