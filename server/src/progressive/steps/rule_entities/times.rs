//! Cased-view [`TimeAnnotator`] adapter and temporal overlap / composite
//! `DateTime` resolution for `"turbo-namefind:rule-entities"`.

use std::any::{Any, TypeId};
use std::ops::Range;

use turbo_analysis::annotate::{AnchorUse, Step};
use turbo_analysis::{Annotator, Document, Error, Ix, Key, KeyId, Span, View, ViewId};
use turbo_analysis_layers::{DateTime, DocumentDate, Temporals, Times};
use turbo_grammar::TimeAnnotator;

use super::super::super::normalize::{check_required_inputs, store_single};
use super::split::{
    OwnedMention, Probe, is_clock_kind, is_date_kind, is_datetime_kind, parse_iso_clock_after_t,
    split_unpaired_datetime,
};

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

pub(super) enum ResolvedTimes<'a> {
    Borrowed(&'a Times),
    Owned(Box<Times>),
}

impl ResolvedTimes<'_> {
    pub(super) fn as_times(&self) -> &Times {
        match self {
            ResolvedTimes::Borrowed(t) => t,
            ResolvedTimes::Owned(t) => t,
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

/// Binary-searches sorted `Temporals` spans for the contiguous index range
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

#[inline]
fn has_temporal_overlap(temporals: Option<&Temporals>, span: Span) -> bool {
    temporals.is_some_and(|t| !overlapping_temporals(t, span).is_empty())
}

struct EmitCtx<'a> {
    doc: &'a Document,
    probe: Probe<'a>,
    time_view: &'a View,
    temporals: Option<&'a Temporals>,
    src: ViewId,
    last_end: u32,
    out: Times,
}

impl EmitCtx<'_> {
    fn push_part(&mut self, part: OwnedMention) -> Result<(), Error> {
        let src_span = map_between(self.doc, self.probe.vid, self.src, part.span)?;
        if src_span.is_empty() || src_span.start < self.last_end || has_temporal_overlap(self.temporals, src_span) {
            return Ok(());
        }
        self.last_end = src_span.end;
        let mut m = part;
        m.span = src_span;
        self.out.push(m.as_ref());
        Ok(())
    }

    fn emit_gap(&mut self, g_start: u32, g_end: u32) -> Result<(), Error> {
        let Some(sub_text) = self.time_view.text().get(g_start as usize..g_end as usize) else {
            return Ok(());
        };
        let mut tail_offset = 0usize;
        if let Some(tail) = sub_text.strip_prefix('T')
            && let Some((clock_len, mut clock)) = parse_iso_clock_after_t(tail)
        {
            clock.span = Span::new(g_start + 1, g_start + 1 + clock_len as u32);
            self.push_part(clock)?;
            tail_offset = 1 + clock_len;
        }
        let rem = &sub_text[tail_offset..];
        if rem.is_empty() {
            return Ok(());
        }
        let base = g_start + tail_offset as u32;
        let sub_times = self.probe.annotator.find(rem, self.probe.vid, self.probe.reference);
        for (sub_ix, rel) in sub_times.spans.iter() {
            let sub_m = sub_times.get(sub_ix);
            if is_date_kind(sub_m.kind) || is_clock_kind(sub_m.kind) {
                self.push_part(OwnedMention::from_ref(sub_m, Span::new(base + rel.start, base + rel.end)))?;
            } else if is_datetime_kind(sub_m.kind)
                && let Some(slice) = rem.get(rel.start as usize..rel.end as usize)
            {
                let fallback = OwnedMention::from_ref(sub_m, rel);
                for part in split_unpaired_datetime(self.probe, slice, fallback, base + rel.start, 0) {
                    self.push_part(part)?;
                }
            }
        }
        Ok(())
    }
}

/// Resolves `times` for rule entity projection:
/// - Keeps pure clock times and non-overlapping grammar dates (`"tomorrow"`,
///   `"next Friday"`, `"in 3 days"`).
/// - Splits composite `DateTime` / `DateTimeRange` mentions around overlapping
///   `temporals` (including ISO `T`-joined timestamps like `"2026-03-15T15:30:00Z"`)
///   so both `"date"` and `"time"` entities project cleanly.
/// - Splits unpaired composite `DateTime` / `DateTimeRange` mentions (such as
///   `"tomorrow at 3:30 PM"`, `"next Friday at 3pm"`) into separate `"date"` and
///   `"time"` spans when possible.
pub(super) fn resolved_rule_times<'a>(
    doc: &Document,
    src: ViewId,
    temporals: Option<&Temporals>,
    times: &'a Times,
) -> Result<ResolvedTimes<'a>, Error> {
    let has_temp = temporals.is_some_and(|t| !t.spans.is_empty());
    let needs_rewrite = times.spans.iter().any(|(ix, span)| {
        let kind = times.kind[ix.get()];
        is_datetime_kind(kind)
            || (has_temp && (is_date_kind(kind) || is_clock_kind(kind)) && has_temporal_overlap(temporals, span))
    });
    if !needs_rewrite {
        return Ok(ResolvedTimes::Borrowed(times));
    }

    let time_view = time_extraction_view(doc)?;
    let vid = time_view.id();
    let reference = doc.get::<DocumentDate>().and_then(|d| d.date).map(DateTime::midnight);
    let annotator = TimeAnnotator::english();
    let mut ctx = EmitCtx {
        doc,
        probe: Probe { annotator: &annotator, vid, reference },
        time_view,
        temporals,
        src,
        last_end: 0,
        out: Times::new(src),
    };
    let mut gaps: Vec<(u32, u32)> = Vec::with_capacity(4);
    for (ix, span) in times.spans.iter() {
        let m = times.get(ix);
        if is_clock_kind(m.kind) || is_date_kind(m.kind) {
            if span.start >= ctx.last_end && !has_temporal_overlap(temporals, span) {
                ctx.last_end = span.end;
                ctx.out.push(m);
            }
            continue;
        }
        if !is_datetime_kind(m.kind) {
            continue;
        }
        let m_v = map_between(doc, src, vid, span)?;
        let ov = temporals.map_or(0..0, |t| overlapping_temporals(t, span));
        if ov.is_empty() {
            let Some(sub_text) = time_view.text().get(m_v.start as usize..m_v.end as usize) else { continue };
            let fallback = OwnedMention::from_ref(m, Span::new(0, m_v.end - m_v.start));
            for part in split_unpaired_datetime(ctx.probe, sub_text, fallback, m_v.start, 0) {
                ctx.push_part(part)?;
            }
            continue;
        }

        let temp = temporals.expect("non-empty overlap implies Some");
        gaps.clear();
        let mut cur = m_v.start;
        for d_idx in ov {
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
            ctx.emit_gap(g_start, g_end)?;
        }
    }
    Ok(ResolvedTimes::Owned(Box::new(ctx.out)))
}
