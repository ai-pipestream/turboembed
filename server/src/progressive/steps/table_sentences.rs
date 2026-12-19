//! Rule sentences on a normalized view that end at seeded table rows.
//!
//! A normalizer folds a blank line into one line break, so on its view the
//! rule splitter cannot tell where one table row ends and the next starts,
//! and the chunker refuses a sentence that crosses a row. Ending every
//! sentence at each line break would fix the rows but also split prose
//! wrapped across lines anywhere in the document. This step instead runs the
//! splitter as configured and then ends a sentence only where a `Tables`
//! table or row starts or a table ends, so text outside tables keeps its
//! sentences.

use std::any::Any;

use turbo_analysis::annotate::{AnchorUse, Step};
use turbo_analysis::{Annotator, Document, Error, Key, KeyId, Span, Spans, View, ViewId};
use turbo_analysis_layers::{Sentences, Tables};
use turbo_sentdetect::RuleSentenceDetector;

use super::super::normalize::{check_required_inputs, store_single};

/// Mixed into the detector's config hash: this step also reads `Tables`.
const TABLE_ROW_CUTS: u64 = 0x7462_6c72_6f77_6375;

/// Runs `detector` on `norm_view`, projects its sentences to the source
/// view, and ends them at the source's table and row bounds.
pub(super) struct TableRowSentencesStep {
    pub(super) detector: RuleSentenceDetector,
    pub(super) norm_view: &'static str,
}

impl Step for TableRowSentencesStep {
    fn id(&self) -> &'static str {
        RuleSentenceDetector::ID
    }

    fn reads(&self) -> Vec<KeyId> {
        vec![Key::<View>::named(self.norm_view).id(), Key::<Tables>::DEFAULT.id()]
    }

    fn required(&self) -> Vec<bool> {
        vec![true, false]
    }

    fn writes(&self) -> Vec<KeyId> {
        vec![Key::<Sentences>::DEFAULT.id()]
    }

    fn anchors(&self) -> Vec<AnchorUse> {
        vec![AnchorUse::None]
    }

    fn config_hash(&self) -> u64 {
        self.detector.config_hash() ^ TABLE_ROW_CUTS
    }

    fn compute(&self, docs: &[Document]) -> Box<dyn Any + Send> {
        let view_key = Key::<View>::named(self.norm_view);
        let req_keys = [view_key.id()];
        let out: Vec<Option<Result<Sentences, Error>>> = docs
            .iter()
            .map(|doc| {
                if let Some(why) = check_required_inputs(doc, &req_keys) {
                    return Some(Err(Error::Skipped(why)));
                }
                let res = (|| {
                    let view = doc.require(&view_key)?;
                    let (sentences,) = self.detector.annotate((view,))?;
                    let sentences = doc.project_layer(&sentences, ViewId::SOURCE)?;
                    Ok(match doc.get::<Tables>() {
                        Some(tables) => end_at_table_rows(doc.source(), &sentences, tables),
                        None => sentences,
                    })
                })();
                Some(res)
            })
            .collect();
        Box::new(out)
    }

    fn store(&self, out: Box<dyn Any + Send>, docs: &mut [Document], status: &mut [Result<(), Error>]) {
        let view_id = Key::<View>::named(self.norm_view).id();
        let tables_id = Key::<Tables>::DEFAULT.id();
        let reads = |doc: &Document| {
            let mut r = vec![view_id];
            if doc.present(tables_id) {
                r.push(tables_id);
            }
            r
        };
        store_single(out, Key::<Sentences>::DEFAULT, &self.detector, reads, docs, status);
    }
}

/// Splits each source sentence at every table start, row start and table
/// end strictly inside it, trimming each piece of white space and dropping
/// empty ones, as the detector itself does.
fn end_at_table_rows(source: &str, sentences: &Sentences, tables: &Tables) -> Sentences {
    let bounds = tables.table_bounds.iter().flat_map(|(_, s)| [s.start, s.end]);
    let mut cuts: Vec<u32> = bounds.chain(tables.rows.iter().map(|(_, s)| s.start)).collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut spans = Spans::with_capacity(sentences.spans.view(), sentences.spans.len());
    for (_, s) in sentences.spans.iter() {
        let first = cuts.partition_point(|&c| c <= s.start);
        let mut start = s.start;
        for &cut in cuts[first..].iter().take_while(|&&c| c < s.end) {
            push_trimmed(source, &mut spans, Span::new(start, cut));
            start = cut;
        }
        push_trimmed(source, &mut spans, Span::new(start, s.end));
    }
    Sentences { spans }
}

fn push_trimmed(source: &str, spans: &mut Spans<Sentences>, span: Span) {
    let Some(piece) = source.get(span.range()) else {
        spans.push(span);
        return;
    };
    let trimmed = piece.trim();
    if !trimmed.is_empty() {
        let start = span.start + (piece.len() - piece.trim_start().len()) as u32;
        spans.push(Span::new(start, start + trimmed.len() as u32));
    }
}
