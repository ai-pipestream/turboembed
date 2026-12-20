//! One evidence record per result, whatever made it: a model-backed
//! entity, a rule-backed match, a document category. `Evidence<L>` is
//! aligned to the layer `L` of results, item for item, and points at the
//! layers that hold the result and its support rather than copying them,
//! so the result layers keep their own encoding.
//!
//! A record says:
//!
//! - which component produced the result and, when a model did, the
//!   model's identity (`ModelRef`), from a small table of producers;
//! - the result's spans in the source text (view 0), mapped back through
//!   the views from wherever the result was found;
//! - its raw score, and its calibrated score and abstention reason when
//!   the component gives them. A field a component does not produce is
//!   `None`, never zero;
//! - the units of other layers that support it (the tokens an entity
//!   covers, say), each as a layer instance and a range of its items.
//!
//! [`Evidence::verify`] checks a layer against its document: every model
//! a producer names ran on the document, every span lies inside the source
//! on character boundaries, and every support range lies inside a layer
//! the document holds. [`EvidenceStep`] builds the layer for any result
//! layer that implements [`Evidenced`].

mod codec;
mod step;
#[cfg(test)]
mod tests;

pub use step::{EvidenceStep, Evidenced, read_of};

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use crate::doc::Document;
use crate::export::LayerRef;
use crate::layer::{Anchor, Layer, LayerName, ModelRef};
use crate::span::Span;

/// A component that produced results: the annotator's id and, when it
/// ran a model, the model's identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Producer {
    pub annotator: String,
    pub model: Option<ModelRef>,
}

/// The units of one layer instance that support a result: items
/// `start..end` of `layer`, an index into `Evidence::layers`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Support {
    pub layer: u32,
    pub start: u32,
    pub end: u32,
}

/// The evidence for each item of `L`, by column. Record i's spans are
/// `spans[span_row[i]..span_row[i + 1]]` and its support
/// `support[support_row[i]..support_row[i + 1]]`. Three columns have a
/// short form for the common case, so that case costs no column at all:
/// an empty `span_row` is one span per record, an empty `support_row` one
/// support range per record, and an empty `producer` producer 0 for every
/// record. The record count is the span rows', or with no span rows the
/// spans'. The scores and the
/// abstentions are sparse, `(record, value)` in record order, so a record
/// whose producer gave none has none, and a producer that gives none at
/// all costs nothing.
pub struct Evidence<L> {
    /// Shared: the documents of a batch that one step ran on hold one
    /// table.
    pub producers: Arc<Vec<Producer>>,
    /// Each record's producer: an index into `producers`; empty when
    /// every record's is 0.
    pub producer: Vec<u32>,
    pub span_row: Vec<u32>,
    /// Byte spans of the source text (view 0).
    pub spans: Vec<Span>,
    /// Scores as their producers gave them.
    pub raw: Vec<(u32, f64)>,
    /// Scores in [0, 1] calibrated to the result being right.
    pub calibrated: Vec<(u32, f64)>,
    /// Why a component declined to commit to a result.
    pub abstention: Vec<(u32, String)>,
    /// Optional absolute concept IRIs (RFC 3987), sparse `(record, iri)`.
    pub iri: Vec<(u32, String)>,
    /// Optional concept-scheme identifiers, sparse `(record, scheme)`.
    pub scheme: Vec<(u32, String)>,
    /// The layer instances support ranges point into, shared as the
    /// producers are.
    pub layers: Arc<Vec<LayerRef>>,
    pub support_row: Vec<u32>,
    pub support: Vec<Support>,
    pub _of: PhantomData<fn() -> L>,
    /// Set by `EvidenceStep` on a layer it built from a layer the
    /// document checked, as it hands it to the document, so the layer
    /// check does not scan the columns a second time. A clone, a decode
    /// or any other construction starts without it.
    pub(crate) built: bool,
}

impl<L> Clone for Evidence<L> {
    fn clone(&self) -> Self {
        Evidence {
            producers: self.producers.clone(),
            producer: self.producer.clone(),
            span_row: self.span_row.clone(),
            spans: self.spans.clone(),
            raw: self.raw.clone(),
            calibrated: self.calibrated.clone(),
            abstention: self.abstention.clone(),
            iri: self.iri.clone(),
            scheme: self.scheme.clone(),
            layers: self.layers.clone(),
            support_row: self.support_row.clone(),
            support: self.support.clone(),
            _of: PhantomData,
            built: false,
        }
    }
}

impl<L> Default for Evidence<L> {
    fn default() -> Self {
        Evidence {
            producers: Arc::default(),
            producer: Vec::new(),
            span_row: vec![0],
            spans: Vec::new(),
            raw: Vec::new(),
            calibrated: Vec::new(),
            abstention: Vec::new(),
            iri: Vec::new(),
            scheme: Vec::new(),
            layers: Arc::default(),
            support_row: vec![0],
            support: Vec::new(),
            _of: PhantomData,
            built: false,
        }
    }
}

/// Record i's entry of a sparse column: a binary search.
fn sparse<T>(column: &[(u32, T)], i: usize) -> Option<&T> {
    let i = u32::try_from(i).ok()?;
    column.binary_search_by_key(&i, |e| e.0).ok().map(|k| &column[k].1)
}

impl<L> Evidence<L> {
    /// How many records.
    pub fn records(&self) -> usize {
        if self.span_row.is_empty() { self.spans.len() } else { self.span_row.len() - 1 }
    }

    /// Record i's producer.
    pub fn producer_of(&self, i: usize) -> &Producer {
        &self.producers[self.producer.get(i).map_or(0, |&p| p as usize)]
    }

    /// Record i's source spans.
    pub fn spans_of(&self, i: usize) -> &[Span] {
        match self.span_row.is_empty() {
            true => std::slice::from_ref(&self.spans[i]),
            false => self.spans.get(self.span_row[i] as usize..self.span_row[i + 1] as usize).unwrap_or(&[]),
        }
    }

    /// Record i's support.
    pub fn support_of(&self, i: usize) -> &[Support] {
        match self.support_row.is_empty() {
            true => std::slice::from_ref(&self.support[i]),
            false => self.support.get(self.support_row[i] as usize..self.support_row[i + 1] as usize).unwrap_or(&[]),
        }
    }

    /// Record i's raw score, if its producer gave one.
    pub fn raw_of(&self, i: usize) -> Option<f64> {
        sparse(&self.raw, i).copied()
    }

    /// Record i's calibrated score, if its producer gave one.
    pub fn calibrated_of(&self, i: usize) -> Option<f64> {
        sparse(&self.calibrated, i).copied()
    }

    /// Why record i's producer abstained, if it did.
    pub fn abstention_of(&self, i: usize) -> Option<&str> {
        sparse(&self.abstention, i).map(String::as_str)
    }

    /// Record i's concept IRI, if its label carried one.
    pub fn iri_of(&self, i: usize) -> Option<&str> {
        sparse(&self.iri, i).map(String::as_str)
    }

    /// Record i's concept-scheme identifier, if its label carried one.
    pub fn scheme_of(&self, i: usize) -> Option<&str> {
        sparse(&self.scheme, i).map(String::as_str)
    }

    /// The columns hold together: one row start per record and one past
    /// the last span and support, rows in order, every producer and
    /// support layer inside its table, support ranges forward, the sparse
    /// columns in record order with each record once, raw scores finite
    /// and calibrated scores in [0, 1].
    pub fn validate(&self) -> Result<(), String> {
        let n = self.records();
        rows(&self.span_row, n, self.spans.len(), "span")?;
        rows(&self.support_row, n, self.support.len(), "support")?;
        if self.producer.is_empty() {
            if n > 0 && self.producers.is_empty() {
                return Err(format!("{n} records and no producer"));
            }
        } else if self.producer.len() != n {
            return Err(format!("{} producers for {n} records", self.producer.len()));
        } else if let Some(p) = self.producer.iter().find(|&&p| p as usize >= self.producers.len()) {
            return Err(format!("producer {p} of {}", self.producers.len()));
        }
        if let Some(s) = self.support.iter().find(|s| s.layer as usize >= self.layers.len() || s.start > s.end) {
            return Err(format!("support {s:?} with {} layers", self.layers.len()));
        }
        self.check_scores(n)
    }

    /// The check of a layer `EvidenceStep` built: the row columns' lengths
    /// and ends in O(1), and the score and abstention columns in full,
    /// since scores come from the result layer as its producer wrote
    /// them. The spans, the producers and the support come from a layer
    /// the document already checked, and are not scanned again.
    fn check_built(&self) -> Result<(), String> {
        let n = self.records();
        ends(&self.span_row, n, self.spans.len(), "span")?;
        ends(&self.support_row, n, self.support.len(), "support")?;
        if !self.producer.is_empty() && self.producer.len() != n {
            return Err(format!("{} producers for {n} records", self.producer.len()));
        }
        if n > 0 && self.producers.is_empty() {
            return Err(format!("{n} records and no producer"));
        }
        self.check_scores(n)
    }

    /// The sparse columns in record order, raw scores finite, calibrated
    /// scores in [0, 1].
    fn check_scores(&self, n: usize) -> Result<(), String> {
        sparse_rows(self.raw.iter().map(|e| e.0), n, "raw score")?;
        sparse_rows(self.calibrated.iter().map(|e| e.0), n, "calibrated score")?;
        sparse_rows(self.abstention.iter().map(|e| e.0), n, "abstention")?;
        sparse_rows(self.iri.iter().map(|e| e.0), n, "concept IRI")?;
        sparse_rows(self.scheme.iter().map(|e| e.0), n, "concept scheme")?;
        if let Some(r) = self.raw.iter().find(|r| !r.1.is_finite()) {
            return Err(format!("a raw score that is not finite: {}", r.1));
        }
        if let Some(c) = self.calibrated.iter().find(|c| !(0.0..=1.0).contains(&c.1)) {
            return Err(format!("a calibrated score outside [0, 1]: {}", c.1));
        }
        for (_, iri) in &self.iri {
            crate::iri::check_absolute_iri(iri)?;
        }
        for (_, scheme) in &self.scheme {
            crate::iri::check_scheme_id(scheme)?;
        }
        Ok(())
    }

    /// Checks the records against `doc`, the document they describe.
    pub fn verify(&self, doc: &Document) -> Result<(), EvidenceError> {
        self.validate().map_err(EvidenceError::Invalid)?;
        let ran: Vec<&ModelRef> =
            doc.layers().filter_map(|k| doc.provenance(k)).filter_map(|p| p.model.as_ref()).collect();
        for (p, producer) in self.producers.iter().enumerate() {
            if let Some(m) = &producer.model
                && !ran.contains(&m)
            {
                let record = match self.producer.is_empty() {
                    true => (self.records() > 0 && p == 0).then_some(0),
                    false => self.producer.iter().position(|&q| q as usize == p),
                };
                return Err(EvidenceError::UnknownModel { record, model: m.clone() });
            }
        }
        let source = doc.source();
        for i in 0..self.records() {
            for &span in self.spans_of(i) {
                let (a, b) = (span.start as usize, span.end as usize);
                if b > source.len() || a > b {
                    return Err(EvidenceError::SpanOutsideSource { record: i, span, len: source.len() });
                }
                if !source.is_char_boundary(a) || !source.is_char_boundary(b) {
                    return Err(EvidenceError::SpanOffCharBoundary { record: i, span });
                }
            }
        }
        let lens: Vec<Option<usize>> =
            self.layers.iter().map(|l| doc.layer_len_by_name(&l.layer, &l.instance)).collect();
        for i in 0..self.records() {
            for s in self.support_of(i) {
                let layer = &self.layers[s.layer as usize];
                match lens[s.layer as usize] {
                    None => return Err(EvidenceError::UnknownSupport { record: i, layer: layer.clone() }),
                    Some(len) if s.end as usize > len => {
                        return Err(EvidenceError::SupportOutOfRange {
                            record: i,
                            layer: layer.clone(),
                            end: s.end,
                            len,
                        });
                    }
                    Some(_) => {}
                }
            }
        }
        Ok(())
    }
}

/// Record indexes of a sparse column: strictly increasing, each below `n`.
fn sparse_rows(records: impl Iterator<Item = u32>, n: usize, what: &str) -> Result<(), String> {
    let mut next = 0u64;
    for r in records {
        if u64::from(r) < next || r as usize >= n {
            return Err(format!("{what}s in record order, each once, for {n} records"));
        }
        next = u64::from(r) + 1;
    }
    Ok(())
}

/// A row column's length and ends, or its short form (empty: one item
/// per record): O(1).
fn ends(row: &[u32], n: usize, items: usize, what: &str) -> Result<(), String> {
    if row.is_empty() {
        if items != n {
            return Err(format!("{items} {what}s for {n} records, one each"));
        }
        return Ok(());
    }
    if row.len() != n + 1 || row[0] != 0 || row[n] as usize != items {
        return Err(format!("one {what} row start per record and one past the last {what}"));
    }
    Ok(())
}

/// A row column, or its short form: its ends, and every row in order.
fn rows(row: &[u32], n: usize, items: usize, what: &str) -> Result<(), String> {
    ends(row, n, items, what)?;
    if !row.windows(2).all(|w| w[0] <= w[1]) {
        return Err(format!("{what} rows in record order"));
    }
    Ok(())
}

/// Why evidence does not describe its document.
#[derive(Clone, Debug, PartialEq)]
pub enum EvidenceError {
    /// The columns do not hold together (`Evidence::validate`).
    Invalid(String),
    /// A producer names a model no layer of the document was made with;
    /// `record` is the first record it produced, if any.
    UnknownModel { record: Option<usize>, model: ModelRef },
    /// A span past the end of the source text.
    SpanOutsideSource { record: usize, span: Span, len: usize },
    /// A span that cuts a character of the source text.
    SpanOffCharBoundary { record: usize, span: Span },
    /// Support in a layer instance the document does not hold.
    UnknownSupport { record: usize, layer: LayerRef },
    /// Support past the end of its layer.
    SupportOutOfRange { record: usize, layer: LayerRef, end: u32, len: usize },
}

impl fmt::Display for EvidenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use EvidenceError::*;
        match self {
            Invalid(detail) => write!(f, "evidence columns: {detail}"),
            UnknownModel { record, model } => {
                write!(f, "record {record:?} names model {} {} that did not run here", model.id, model.revision)
            }
            SpanOutsideSource { record, span, len } => {
                write!(f, "record {record}: span {}..{} outside a source of {len} bytes", span.start, span.end)
            }
            SpanOffCharBoundary { record, span } => {
                write!(f, "record {record}: span {}..{} cuts a character", span.start, span.end)
            }
            UnknownSupport { record, layer } => write!(f, "record {record}: no layer {layer} to support it"),
            SupportOutOfRange { record, layer, end, len } => {
                write!(f, "record {record}: support up to {end} in {layer} of {len} items")
            }
        }
    }
}

impl std::error::Error for EvidenceError {}

impl<L: Layer> Layer for Evidence<L> {
    const ID: &'static str = "turbo:evidence";
    const OF: Option<&'static LayerName> = Some(L::NAME);
    fn anchor() -> Anchor {
        Anchor::aligned::<L>()
    }
    fn len(&self) -> usize {
        self.records()
    }
    fn content_hash(&self) -> Option<u64> {
        let mut h = crate::hash::Fnv1a::new();
        h.usize(self.producers.len());
        for p in self.producers.iter() {
            h.str(&p.annotator);
            match &p.model {
                None => {
                    h.u8(0);
                }
                Some(m) => {
                    h.u8(1).str(&m.id).str(&m.revision).str(&m.sha256);
                }
            }
        }
        h.usize(self.producer.len());
        for &p in &self.producer {
            h.u32(p);
        }
        h.usize(self.span_row.len());
        for &r in &self.span_row {
            h.u32(r);
        }
        h.usize(self.spans.len());
        for s in &self.spans {
            h.u32(s.start).u32(s.end);
        }
        h.usize(self.raw.len());
        for &(r, v) in &self.raw {
            h.u32(r).f64(v);
        }
        h.usize(self.calibrated.len());
        for &(r, v) in &self.calibrated {
            h.u32(r).f64(v);
        }
        h.usize(self.abstention.len());
        for (r, s) in &self.abstention {
            h.u32(*r).str(s);
        }
        h.usize(self.layers.len());
        for l in self.layers.iter() {
            h.str(&l.layer).str(&l.instance);
        }
        h.usize(self.support_row.len());
        for &r in &self.support_row {
            h.u32(r);
        }
        h.usize(self.support.len());
        for s in &self.support {
            h.u32(s.layer).u32(s.start).u32(s.end);
        }
        if !self.iri.is_empty() || !self.scheme.is_empty() {
            h.usize(self.iri.len());
            for (r, s) in &self.iri {
                h.u32(*r).str(s);
            }
            h.usize(self.scheme.len());
            for (r, s) in &self.scheme {
                h.u32(*r).str(s);
            }
        }
        Some(h.finish())
    }
    fn check(&self) -> Result<(), String> {
        if self.built {
            return self.check_built();
        }
        self.validate()
    }
}
