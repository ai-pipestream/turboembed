//! The page a table cell bbox sits on.
//!
//! A cell bbox is drawn in one page's frame. The cell's row, the item it
//! references and its table may each declare pages. The row's page is the
//! most specific, then the referenced item's first page, then the table's
//! first page. Every level that declares pages must declare the chosen one,
//! so two levels that disagree are refused by name rather than settled by
//! that order. Validation and conversion share this one rule.

use std::collections::BTreeSet;

use super::PipestreamError;
use super::types::{ProvenanceItem, RawDocument, TableData};
use super::validate::{RefTarget, bad, resolve_item_ref};

/// Where a table cell's bbox may take its page from.
#[derive(Copy, Clone)]
pub(super) struct CellPageSources<'a> {
    /// The cell's row index, for grid cells; unplaced cells have none.
    pub(super) row: Option<usize>,
    pub(super) data: &'a TableData,
    pub(super) table_prov: &'a [ProvenanceItem],
    /// The referenced item and the `$ref` that names it.
    pub(super) target: Option<(RefTarget, &'a str)>,
}

/// The page `row` declares in `TableData.row_prov`, if any.
fn row_page(data: &TableData, row: usize) -> Option<i32> {
    data.row_prov.get(row).and_then(|p| (p.has_page_no && p.page_no >= 1).then_some(p.page_no))
}

fn push_declared_pages(prov: &[ProvenanceItem], out: &mut Vec<i32>) {
    for p in prov.iter().filter(|p| p.has_page_no && p.page_no >= 1) {
        if !out.contains(&p.page_no) {
            out.push(p.page_no);
        }
    }
}

/// The pages `target` declares, in order: a text's own pages, or else those
/// of its children; a group's children's pages.
fn collect_target_pages(doc: &RawDocument, target: RefTarget, active: &mut BTreeSet<RefTarget>, out: &mut Vec<i32>) {
    if active.len() >= 128 || !active.insert(target) {
        return;
    }
    let (self_ref, children) = match target {
        RefTarget::Text(i) => match &doc.texts[i].variant {
            Some(v) if v.base().prov.iter().any(|p| p.has_page_no && p.page_no >= 1) => {
                push_declared_pages(&v.base().prov, out);
                (None, None)
            }
            Some(v) => (Some(v.base().self_ref.as_str()), Some(v.base().children.as_slice())),
            None => (None, None),
        },
        RefTarget::Group(i) => (Some(doc.groups[i].self_ref.as_str()), Some(doc.groups[i].children.as_slice())),
        _ => (None, None),
    };
    if let (Some(self_ref), Some(children)) = (self_ref, children) {
        for c in children {
            if let Ok(ct) = resolve_item_ref(doc, self_ref, c) {
                collect_target_pages(doc, ct, active, out);
            }
        }
    }
    active.remove(&target);
}

fn page_list(pages: &[i32]) -> String {
    let words: Vec<String> = pages.iter().map(i32::to_string).collect();
    let noun = if pages.len() == 1 { "page" } else { "pages" };
    format!("{noun} {}", words.join(", "))
}

/// The page a cell bbox sits on, refused by name when no level declares a
/// page or when two levels declare different pages.
pub(super) fn cell_bbox_page(
    doc: &RawDocument,
    self_ref: &str,
    src: CellPageSources<'_>,
) -> Result<i32, PipestreamError> {
    let row = src.row.and_then(|r| row_page(src.data, r).map(|p| (r, p)));
    let mut item_pages = Vec::new();
    if let Some((rt, _)) = src.target {
        collect_target_pages(doc, rt, &mut BTreeSet::new(), &mut item_pages);
    }
    let mut table_pages = Vec::new();
    push_declared_pages(src.table_prov, &mut table_pages);

    let item_name = src.target.map_or("", |(_, r)| r);
    let (page, chosen_by) = match (row, item_pages.first(), table_pages.first()) {
        (Some((r, p)), ..) => (p, format!("row {r}")),
        (None, Some(&p), _) => (p, format!("referenced item {item_name}")),
        (None, None, Some(&p)) => (p, "the table".to_owned()),
        (None, None, None) => {
            return Err(bad(
                self_ref,
                "table cell bbox has no page: declare page_no on the table, its row or the referenced item",
            ));
        }
    };
    if !item_pages.is_empty() && !item_pages.contains(&page) {
        return Err(bad(
            self_ref,
            format!(
                "table cell bbox pages conflict: {chosen_by} declares page {page}, but referenced item {item_name} declares {}",
                page_list(&item_pages)
            ),
        ));
    }
    if !table_pages.is_empty() && !table_pages.contains(&page) {
        return Err(bad(
            self_ref,
            format!(
                "table cell bbox pages conflict: {chosen_by} declares page {page}, but the table declares {}",
                page_list(&table_pages)
            ),
        ));
    }
    Ok(page)
}
