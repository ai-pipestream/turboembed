//! The items of a seeded source document, by the reference the source gave
//! each (`turbo:source-items`): which stretch of the text came from which
//! item, so a chunk, an entity or any other span can be traced back to the
//! items it covers.

use turbo_analysis::{Ix, IxRange, Layer, Overlap, Span, Spans, ViewId};

use crate::Strs;

/// One source item anchored to the text [`Span`] it was laid out in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceItem<'a> {
    pub span: Span,
    /// The source's own reference for the item (`#/texts/0`, `#/tables/0`, ...).
    pub self_ref: &'a str,
    /// The enclosing item's reference when `self_ref` names a finer child
    /// (a table cell with content of its own, a key or a value).
    pub container_ref: Option<&'a str>,
    /// The source's classification of the item (`title`, `section_header`, `table`, ...).
    pub label: &'a str,
    /// True for page furniture (running headers and footers).
    pub furniture: bool,
}

/// Source items in text order (`turbo:source-items`).
///
/// Spans are non-empty, ordered in text order, and non-overlapping
/// ([`Overlap::None`]). Every `self_ref` and `label` is non-empty; an empty
/// `container_ref` means the item has no enclosing item. One reference may
/// recur: each cell of a table without cell references carries the table's.
#[derive(Clone, Debug)]
pub struct SourceItems {
    pub spans: Spans<SourceItems>,
    pub self_ref: Strs,
    pub container_ref: Strs,
    pub label: Strs,
    pub furniture: Vec<bool>,
}

impl SourceItems {
    /// Creates an empty `SourceItems` layer on `view`.
    pub fn new(view: ViewId) -> Self {
        Self {
            spans: Spans::new(view),
            self_ref: Strs::default(),
            container_ref: Strs::default(),
            label: Strs::default(),
            furniture: Vec::new(),
        }
    }

    /// Appends one item to the layer and returns its index.
    pub fn push(&mut self, item: SourceItem<'_>) -> Ix<SourceItems> {
        self.self_ref.push(item.self_ref);
        self.container_ref.push(item.container_ref.unwrap_or(""));
        self.label.push(item.label);
        self.furniture.push(item.furniture);
        self.spans.push(item.span)
    }

    /// Returns the [`SourceItem`] at `i`.
    pub fn get(&self, i: Ix<SourceItems>) -> SourceItem<'_> {
        let idx = i.get();
        let container = self.container_ref.get(idx);
        SourceItem {
            span: self.spans.get(i),
            self_ref: self.self_ref.get(idx),
            container_ref: (!container.is_empty()).then_some(container),
            label: self.label.get(idx),
            furniture: self.furniture[idx],
        }
    }

    /// Iterates over all [`SourceItem`]s in text order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = SourceItem<'_>> + '_ {
        (0..self.spans.len() as u32).map(|i| self.get(Ix::new(i)))
    }

    /// Binary-searches for the contiguous index range of items whose spans
    /// overlap `span`. Returns an empty range when `span` is empty or no item
    /// overlaps it.
    pub fn overlapping_range(&self, span: Span) -> IxRange<SourceItems> {
        crate::overlapping_in_order(&self.spans, span)
    }

    /// Iterates over all [`SourceItem`]s whose spans overlap `span`.
    pub fn overlapping(&self, span: Span) -> impl ExactSizeIterator<Item = SourceItem<'_>> + '_ {
        self.overlapping_range(span).iter().map(|ix| self.get(ix))
    }
}

impl Layer for SourceItems {
    const ID: &'static str = "turbo:source-items";
    const OVERLAP: Overlap = Overlap::None;
    positional!(SourceItems);

    fn check(&self) -> Result<(), String> {
        let n = self.spans.len();
        if self.self_ref.len() != n
            || self.container_ref.len() != n
            || self.label.len() != n
            || self.furniture.len() != n
        {
            return Err("a reference, a container, a label and a furniture flag for every source item".into());
        }
        self.spans.check(Self::OVERLAP)?;
        if self.spans.iter().any(|(_, s)| s.is_empty()) {
            return Err("no empty source item span".into());
        }
        for i in 0..n {
            if self.self_ref.get(i).is_empty() {
                return Err(format!("source item {i} has no reference"));
            }
            if self.label.get(i).is_empty() {
                return Err(format!("source item {i} has no label"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(start: u32, end: u32, self_ref: &'static str, container_ref: Option<&'static str>) -> SourceItem<'static> {
        SourceItem { span: Span::new(start, end), self_ref, container_ref, label: "text", furniture: false }
    }

    #[test]
    fn items_come_back_as_pushed_and_by_overlap() {
        let mut items = SourceItems::new(ViewId::SOURCE);
        items.push(SourceItem { label: "title", ..item(0, 10, "#/texts/0", None) });
        items.push(item(12, 20, "#/tables/0", None));
        items.push(item(21, 30, "#/texts/7", Some("#/tables/0")));
        items.push(SourceItem { label: "page_footer", furniture: true, ..item(32, 40, "#/texts/9", None) });
        assert_eq!(items.check(), Ok(()));

        let all: Vec<_> = items.iter().collect();
        assert_eq!(all[0].label, "title");
        assert_eq!(all[1].container_ref, None);
        assert_eq!(all[2], item(21, 30, "#/texts/7", Some("#/tables/0")));
        assert!(all[3].furniture);

        let refs = |span| items.overlapping(span).map(|i| i.self_ref).collect::<Vec<_>>();
        assert_eq!(refs(Span::new(5, 25)), ["#/texts/0", "#/tables/0", "#/texts/7"]);
        assert_eq!(refs(Span::new(10, 12)), [] as [&str; 0], "the gap between two items");
        assert_eq!(refs(Span::new(15, 15)), [] as [&str; 0], "an empty span");
        assert_eq!(refs(Span::new(39, 100)), ["#/texts/9"]);
    }

    #[test]
    fn check_names_what_is_wrong() {
        let mut empty = SourceItems::new(ViewId::SOURCE);
        empty.push(item(3, 3, "#/texts/0", None));
        assert_eq!(empty.check(), Err("no empty source item span".into()));

        let mut unnamed = SourceItems::new(ViewId::SOURCE);
        unnamed.push(item(0, 3, "", None));
        assert_eq!(unnamed.check(), Err("source item 0 has no reference".into()));

        let mut unlabeled = SourceItems::new(ViewId::SOURCE);
        unlabeled.push(SourceItem { label: "", ..item(0, 3, "#/texts/0", None) });
        assert_eq!(unlabeled.check(), Err("source item 0 has no label".into()));

        let mut crossing = SourceItems::new(ViewId::SOURCE);
        crossing.push(item(0, 8, "#/texts/0", None));
        crossing.push(item(5, 9, "#/texts/1", None));
        assert!(crossing.check().is_err(), "two items share text");

        let mut ragged = SourceItems::new(ViewId::SOURCE);
        ragged.push(item(0, 3, "#/texts/0", None));
        ragged.furniture.clear();
        assert!(ragged.check().unwrap_err().starts_with("a reference, a container"));
    }
}
