use super::*;

/// Writes a span layer's columns: its view's instance name, then per
/// item its fragments (one for a continuous span), so discontinuous
/// items round-trip exactly.
pub fn put_spans<L>(w: &mut Writer, spans: &Spans<L>, cx: &ExportCx) -> Result<(), ExportError> {
    w.str(cx.view_instance(spans.view())?)?;
    w.usize(spans.len())?;
    for (i, _) in spans.iter() {
        let fragments: Vec<Span> = spans.fragments(i).collect();
        w.usize(fragments.len())?;
        for fragment in fragments {
            w.span(fragment);
        }
    }
    Ok(())
}

/// Reads what [`put_spans`] wrote.
pub fn get_spans<L>(r: &mut Reader<'_>, cx: &mut ImportCx) -> Result<Spans<L>, ExportError> {
    let instance = r.string()?;
    let mut spans = Spans::new(cx.view(&instance)?);
    for _ in 0..r.usize()? {
        let mut fragments = Vec::new();
        for _ in 0..r.usize()? {
            fragments.push(r.span()?);
        }
        match &fragments[..] {
            [] => return Err(malformed("a span item with no fragments")),
            [one] => {
                spans.push(*one);
            }
            many => {
                spans
                    .try_push_fragments(many)
                    .map_err(|e| ExportError::InvalidLayer { layer: cx.layer.clone(), detail: e.to_string() })?;
            }
        }
    }
    Ok(spans)
}

/// Slices a [`put_spans`] payload to its view's kept range (see
/// [`SliceCx::view_range`]), for span-only codecs to implement
/// [`LayerCodec::slice_body`] with: the same format back out, with
/// clipped and rebased fragments, plus the old-to-new item remap.
/// A payload with trailing fields after the span column is refused
/// by the caller's own length checks, not read here.
/// Reads the raw fragment table of a [`put_spans`] column at the
/// reader's position, without resolving its view: the view
/// instance and every item's fragments. For payload surgery
/// (slicing) that must not allocate a document context.
pub fn get_spans_raw(r: &mut Reader<'_>) -> Result<(String, Vec<Vec<Span>>), ExportError> {
    let instance = r.str()?.to_owned();
    let mut items: Vec<Vec<Span>> = Vec::new();
    for _ in 0..r.usize()? {
        let mut fragments = Vec::new();
        for _ in 0..r.usize()? {
            fragments.push(r.span()?);
        }
        if fragments.is_empty() {
            return Err(malformed("a span item with no fragments"));
        }
        items.push(fragments);
    }
    Ok((instance, items))
}

/// Writes a raw fragment table in the [`put_spans`] format.
pub fn put_spans_raw(w: &mut Writer, instance: &str, items: &[Vec<Span>]) -> Result<(), ExportError> {
    w.str(instance)?;
    w.usize(items.len())?;
    for fragments in items {
        w.usize(fragments.len())?;
        for fragment in fragments {
            w.span(*fragment);
        }
    }
    Ok(())
}

pub fn slice_spans_payload(data: &[u8], cx: &SliceCx) -> Result<(Vec<u8>, Vec<Option<u32>>), ExportError> {
    let mut r = Reader::new(data);
    let (instance, items) = get_spans_raw(&mut r)?;
    let range = cx.view_range(&instance)?;
    if !r.is_done() {
        return Err(malformed("trailing bytes in a spans payload being sliced"));
    }
    let (clipped, remap) = crate::span::slice::clip_items(&items, range);
    let mut w = Writer::new();
    put_spans_raw(&mut w, &instance, &clipped)?;
    Ok((w.finish(), remap))
}

/// Writes a tag set: its name and its labels in tag order.
pub fn put_tagset(w: &mut Writer, kinds: &TagSet) -> Result<(), ExportError> {
    w.str(&kinds.name)?;
    w.usize(kinds.len())?;
    for i in 0..kinds.len() {
        w.str(kinds.label(Tag(u16::try_from(i).map_err(|_| malformed("a tag set longer than a u16 can index"))?)))?;
    }
    Ok(())
}

/// Reads what [`put_tagset`] wrote. A tag is a `u16`, so a set of more
/// than 65,536 labels cannot be indexed and is refused instead of
/// wrapping an index onto another label.
pub fn get_tagset(r: &mut Reader<'_>) -> Result<Arc<TagSet>, ExportError> {
    let name = r.string()?;
    let count = r.usize()?;
    if count > usize::from(u16::MAX) + 1 {
        return Err(malformed("a tag set longer than a u16 can index"));
    }
    let mut labels = Vec::new();
    for _ in 0..count {
        labels.push(r.string()?);
    }
    let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
    Ok(TagSet::new(&name, &labels))
}

/// Appends the optional per-label `(iri, scheme)` table of `kinds` when at
/// least one label carries a concept IRI or scheme identifier; writes zero
/// bytes otherwise so concept-free layers keep their canonical byte layout.
pub fn put_tagset_concepts(w: &mut Writer, kinds: &TagSet) -> Result<(), ExportError> {
    if !kinds.has_concepts() {
        return Ok(());
    }
    for i in 0..kinds.len() {
        let t = Tag(u16::try_from(i).map_err(|_| malformed("a tag set longer than a u16 can index"))?);
        match kinds.iri(t) {
            None => w.u8(0),
            Some(iri) => {
                w.u8(1);
                w.str(iri)?;
            }
        }
        match kinds.scheme(t) {
            None => w.u8(0),
            Some(scheme) => {
                w.u8(1);
                w.str(scheme)?;
            }
        }
    }
    Ok(())
}

/// Reads an optional trailing per-label `(iri, scheme)` table written by
/// [`put_tagset_concepts`], validating every IRI against RFC 3987 and
/// refusing an all-empty non-canonical trailing table.
pub fn get_tagset_concepts(r: &mut Reader<'_>, kinds: Arc<TagSet>) -> Result<Arc<TagSet>, ExportError> {
    if r.is_done() || kinds.is_empty() {
        return Ok(kinds);
    }
    let read_opt = |r: &mut Reader<'_>, what: &str| -> Result<Option<Box<str>>, ExportError> {
        match r.u8()? {
            0 => Ok(None),
            1 => Ok(Some(r.string()?.into_boxed_str())),
            b => Err(malformed(format!("a {what} flag of {b}"))),
        }
    };
    let mut concepts = Vec::with_capacity(kinds.len());
    for _ in 0..kinds.len() {
        let iri = read_opt(r, "concept IRI")?;
        let scheme = read_opt(r, "concept scheme")?;
        concepts.push(TagConcept { iri, scheme });
    }
    if concepts.iter().all(TagConcept::is_empty) {
        return Err(malformed("an empty trailing concept table in a tag set payload"));
    }
    let labels: Vec<&str> = kinds.labels().iter().map(Box::as_ref).collect();
    TagSet::try_with_concepts(&kinds.name, &labels, concepts).map_err(malformed)
}

/// A column of `u32`s: its length, then each value.
pub fn put_u32s(w: &mut Writer, values: &[u32]) -> Result<(), ExportError> {
    w.usize(values.len())?;
    for &v in values {
        w.u32(v);
    }
    Ok(())
}

/// The column [`put_u32s`] wrote. Nothing is reserved from the length
/// read: a forged one runs out of bytes, not out of memory.
pub fn get_u32s(r: &mut Reader<'_>) -> Result<Vec<u32>, ExportError> {
    let mut values = Vec::new();
    for _ in 0..r.usize()? {
        values.push(r.u32()?);
    }
    Ok(values)
}

/// A column of `f64`s: its length, then each value.
pub fn put_f64s(w: &mut Writer, values: &[f64]) -> Result<(), ExportError> {
    w.usize(values.len())?;
    for &v in values {
        w.f64(v);
    }
    Ok(())
}

/// The column [`put_f64s`] wrote, read as [`get_u32s`] reads its own.
pub fn get_f64s(r: &mut Reader<'_>) -> Result<Vec<f64>, ExportError> {
    let mut values = Vec::new();
    for _ in 0..r.usize()? {
        values.push(r.f64()?);
    }
    Ok(values)
}

/// A variant as one byte, its position in `table`: the wire order of
/// the variants is the order of the table. A value the table does not
/// hold is refused, naming `what`, and so is one at a position above
/// 255, which a byte cannot hold: the first 256 variants of a longer
/// table are still written.
pub fn put_variant<E: Copy + PartialEq>(w: &mut Writer, table: &[E], value: E, what: &str) -> Result<(), ExportError> {
    let at = table
        .iter()
        .position(|v| *v == value)
        .ok_or_else(|| malformed(format!("{what}: a variant outside its table")))?;
    w.u8(u8::try_from(at).map_err(|_| malformed(format!("{what}: a table longer than a u8 can index")))?);
    Ok(())
}

/// The variant [`put_variant`] wrote: a position outside the table is
/// refused, naming `what`, and never read as some other variant.
pub fn get_variant<E: Copy>(r: &mut Reader<'_>, table: &[E], what: &str) -> Result<E, ExportError> {
    let at = r.u8()? as usize;
    table.get(at).copied().ok_or_else(|| malformed(format!("{what}: no variant at position {at}")))
}

/// A column of variants: its length, then each as [`put_variant`]
/// writes it.
pub fn put_variants<E: Copy + PartialEq>(
    w: &mut Writer,
    table: &[E],
    values: &[E],
    what: &str,
) -> Result<(), ExportError> {
    w.usize(values.len())?;
    for &v in values {
        put_variant(w, table, v, what)?;
    }
    Ok(())
}

/// The column [`put_variants`] wrote, read as [`get_u32s`] reads its own.
pub fn get_variants<E: Copy>(r: &mut Reader<'_>, table: &[E], what: &str) -> Result<Vec<E>, ExportError> {
    let mut values = Vec::new();
    for _ in 0..r.usize()? {
        values.push(get_variant(r, table, what)?);
    }
    Ok(values)
}

/// The item count of the already restored `Target` instance an
/// aligned layer on this record is aligned to: the instance the
/// record's provenance resolves `Target` to, else the default.
pub fn aligned_len<Target: Layer>(cx: &ImportCx) -> Result<usize, ExportError> {
    let name = Target::NAME.to_string();
    let instance = cx.resolved_instance(&name).to_owned();
    cx.layer_len(&LayerRef { layer: name, instance })
}

pub(super) fn put_layer_ref(w: &mut Writer, layer: &LayerRef) -> Result<(), ExportError> {
    w.str(&layer.layer)?;
    w.str(&layer.instance)
}

pub(super) fn get_layer_ref(r: &mut Reader<'_>) -> Result<LayerRef, ExportError> {
    r.layer_ref()
}
