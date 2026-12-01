//! Source coverage for spans whose bounding projection can cross inserted or deleted text.

use crate::{Document, Error, Key, Span, View, ViewId};

use super::super::check_spans;

impl Document {
    /// Whether a nonempty byte span in a view has any source-backed text.
    /// Insertions have no parent bytes, deletions contribute no child bytes,
    /// and a touched replacement carries the entire replaced parent span.
    pub fn has_source_text(&self, view: ViewId, span: Span) -> Result<bool, Error> {
        Ok(self.source_span_with_coverage(view, span)?.1)
    }

    /// The bounding source span and whether any of its bytes contributed to
    /// the input. An empty input has no contributing bytes but still maps
    /// to the same source coordinates as [`Document::map_span`].
    pub fn source_span_with_coverage(&self, view: ViewId, mut span: Span) -> Result<(Span, bool), Error> {
        let layer = Key::<View>::DEFAULT.id();
        let mut current = self.view_checked(view, layer)?;
        check_spans(&current.text, &[span.start], &[span.end]).map_err(|detail| Error::Bounds {
            layer,
            view,
            detail,
        })?;
        while let Some(parent) = current.parent {
            if span.is_empty() {
                // An insertion's anchor can widen through an earlier replacement.
                return Ok((self.to_source(current.id(), span), false));
            }
            let edits = current.alignment.edits();
            let first = edits.partition_point(|e| e.child.end <= span.start);
            if let Some(edit) = edits.get(first).filter(|e| e.child.start < span.end) {
                if edit.child.start > span.start || span.end > edit.child.end {
                    // The bound can bridge deleted bytes. Only contributing
                    // fragments can establish coverage across the remaining views.
                    return Ok((self.to_source(current.id(), span), self.fragment_coverage(current, span)?));
                }
                // Wholly inside one edit: exactly its parent bytes contribute.
                span = edit.parent;
            } else if first > 0 {
                let prev = &edits[first - 1];
                span = Span::new(
                    prev.parent.end + (span.start - prev.child.end),
                    prev.parent.end + (span.end - prev.child.end),
                );
            }
            current = self.view_checked(parent, layer)?;
        }
        Ok((span, !span.is_empty()))
    }

    /// The general walk, from the first level where `span` touches an edit.
    fn fragment_coverage<'a>(&'a self, mut current: &'a View, span: Span) -> Result<bool, Error> {
        let layer = Key::<View>::DEFAULT.id();
        let mut fragments = vec![span];
        let mut mapped = Vec::new();
        while let Some(parent) = current.parent {
            let edits = current.alignment.edits();
            for fragment in fragments.drain(..) {
                let mut start = fragment.start;
                let first = edits.partition_point(|e| e.child.end <= start);
                let (mut child_end, mut parent_end) =
                    first.checked_sub(1).map_or((0, 0), |i| (edits[i].child.end, edits[i].parent.end));
                for edit in &edits[first..] {
                    if edit.child.start >= fragment.end {
                        break;
                    }
                    if start < edit.child.start {
                        append(
                            &mut mapped,
                            Span::new(parent_end + (start - child_end), parent_end + (edit.child.start - child_end)),
                        );
                    }
                    // Mapping the bounding span across a deletion would bring
                    // back bytes that never contributed to the child text.
                    if !edit.child.is_empty() && !edit.parent.is_empty() {
                        append(&mut mapped, edit.parent);
                    }
                    child_end = edit.child.end;
                    parent_end = edit.parent.end;
                    start = child_end;
                }
                if start < fragment.end {
                    append(
                        &mut mapped,
                        Span::new(parent_end + (start - child_end), parent_end + (fragment.end - child_end)),
                    );
                }
            }
            if mapped.is_empty() {
                return Ok(false);
            }
            std::mem::swap(&mut fragments, &mut mapped);
            current = self.view_checked(parent, layer)?;
        }
        Ok(true)
    }
}

fn append(fragments: &mut Vec<Span>, span: Span) {
    if let Some(last) = fragments.last_mut()
        && span.start <= last.end
    {
        last.end = last.end.max(span.end);
    } else {
        fragments.push(span);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Provenance, ViewBuilder};

    #[test]
    fn coverage_excludes_source_bytes_between_inserted_fragments() {
        let mut doc = Document::new("xabz");
        let mut builder = ViewBuilder::new(doc.source());
        builder.keep(1);
        builder.replace(1, "-");
        builder.replace(3, "");
        builder.replace(3, "-");
        let (text, alignment) = builder.finish();
        let key = Key::<View>::named("edited");
        doc.add(&key, View::derived(doc.get::<View>().unwrap(), text, alignment), Provenance::by("test")).unwrap();
        let view = doc.get_key(&key).unwrap().id();

        assert!(!doc.has_source_text(view, Span::new(1, 3)).unwrap());
        assert!(doc.has_source_text(view, Span::new(0, 3)).unwrap());
        assert!(doc.has_source_text(view, Span::new(1, 4)).unwrap());
        assert!(!doc.has_source_text(view, Span::new(3, 3)).unwrap());
        assert!(doc.has_source_text(view, Span::new(3, 5)).is_err());
    }

    /// The shift-only walk agrees with the general walk on every span of a
    /// two-level view with kept text, replacements, insertions and deletions.
    #[test]
    fn the_shift_only_walk_agrees_with_the_fragment_walk() {
        let mut doc = Document::new("abcdefghij");
        let mut builder = ViewBuilder::new(doc.source());
        builder.keep(2);
        builder.replace(4, "XYZ");
        builder.keep(5);
        builder.replace(5, "++");
        builder.replace(7, "");
        builder.keep(10);
        let (text, alignment) = builder.finish();
        let mid = Key::<View>::named("mid");
        doc.add(&mid, View::derived(doc.get::<View>().unwrap(), text, alignment), Provenance::by("test")).unwrap();
        let mid = doc.get_key(&mid).unwrap();
        let mut builder = ViewBuilder::new(mid.text());
        builder.keep(1);
        builder.replace(1, "!");
        builder.replace(6, "Q");
        builder.keep(mid.text().len());
        let (text, alignment) = builder.finish();
        let leaf = Key::<View>::named("leaf");
        doc.add(&leaf, View::derived(mid, text, alignment), Provenance::by("test")).unwrap();
        let leaf = doc.get_key(&leaf).unwrap();
        let (id, len) = (leaf.id(), leaf.text().len() as u32);
        let (mut covered, mut uncovered) = (0, 0);
        for start in 0..len {
            for end in start..=len {
                let span = Span::new(start, end);
                let general = !span.is_empty() && doc.fragment_coverage(leaf, span).unwrap();
                let bound = doc.map_span(id, ViewId::SOURCE, span).unwrap();
                assert_eq!(doc.source_span_with_coverage(id, span).unwrap(), (bound, general), "{span:?}");
                assert_eq!(doc.has_source_text(id, span).unwrap(), general, "{span:?}");
                if general { covered += 1 } else { uncovered += 1 }
            }
        }
        assert!(covered > 0 && uncovered > 0, "{covered} covered, {uncovered} not");
    }
}
