//! Binary protobuf decoders for `TableItem`, `PictureItem`, `KeyValueItem`,
//! `FormItem`, `FieldRegionItem`, `FieldItem`, and `TrackItem`.

use super::PipestreamError;
use super::decode::{
    decode_alignment, decode_bbox_into, decode_prov, decode_prov_into, decode_ref, decode_ref_into, decode_source_into,
};
use super::types::{
    Alignment, ContentLayer, DocItemLabel, FieldItem, FieldRegionItem, GraphCell, GraphCellLabel, GraphData, GraphLink,
    GraphLinkLabel, KeyValueItem, MediaRef, PictureItem, RawTableCell, TableData, TableItem, TabularChartMeta,
    TrackItem,
};
use super::wire::WireReader;

#[derive(Default)]
struct FloatingMetaText {
    summary: Option<String>,
    description: Option<String>,
}

impl FloatingMetaText {
    fn resolve(self, fallback: Option<String>) -> Option<String> {
        self.description.or(self.summary).or(fallback)
    }
}

fn decode_meta_text_into(
    out: &mut Option<String>,
    r: &mut WireReader<'_>,
    text_tag: u32,
) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        if field == text_tag {
            let s = r.read_string(wt, field)?;
            if !s.is_empty() {
                *out = Some(s);
            }
        } else {
            r.skip_field(wt, field)?;
        }
    }
    Ok(())
}

fn decode_floating_meta_into(out: &mut FloatingMetaText, r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => decode_meta_text_into(&mut out.summary, &mut r.read_nested(wt, field)?, 3)?,
            2 => decode_meta_text_into(&mut out.description, &mut r.read_nested(wt, field)?, 3)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

fn decode_column_schema_align(r: &mut WireReader<'_>) -> Result<Alignment, PipestreamError> {
    let mut align = Alignment::Unspecified;
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            11 => align = decode_alignment(r.read_int32(wt, field)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(align)
}

pub(super) fn decode_table_cell(r: &mut WireReader<'_>) -> Result<RawTableCell, PipestreamError> {
    let mut out = RawTableCell::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => decode_bbox_into(out.bbox.get_or_insert_with(Default::default), &mut r.read_nested(wt, field)?)?,
            2 => {
                out.row_span = r.read_int32(wt, field)?;
                out.has_row_span = true;
            }
            3 => {
                out.col_span = r.read_int32(wt, field)?;
                out.has_col_span = true;
            }
            4 => out.start_row_offset_idx = r.read_int32(wt, field)?,
            5 => {
                out.end_row_offset_idx = r.read_int32(wt, field)?;
                out.has_end_row = true;
            }
            6 => out.start_col_offset_idx = r.read_int32(wt, field)?,
            7 => {
                out.end_col_offset_idx = r.read_int32(wt, field)?;
                out.has_end_col = true;
            }
            8 => out.text = r.read_string(wt, field)?,
            9 => out.column_header = r.read_bool(wt, field)?,
            10 => out.row_header = r.read_bool(wt, field)?,
            13 => decode_ref_into(out.ref_item.get_or_insert_with(String::new), &mut r.read_nested(wt, field)?)?,
            16 => out.align = decode_alignment(r.read_int32(wt, field)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

fn decode_table_row(r: &mut WireReader<'_>) -> Result<Vec<RawTableCell>, PipestreamError> {
    let mut cells = Vec::new();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => cells.push(decode_table_cell(&mut r.read_nested(wt, field)?)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(cells)
}

pub(super) fn decode_table_data_into(out: &mut TableData, r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.table_cells.push(decode_table_cell(&mut r.read_nested(wt, field)?)?),
            2 => out.num_rows = r.read_int32(wt, field)?,
            3 => out.num_cols = r.read_int32(wt, field)?,
            4 => out.grid.push(decode_table_row(&mut r.read_nested(wt, field)?)?),
            7 => out.column_aligns.push(decode_column_schema_align(&mut r.read_nested(wt, field)?)?),
            8 => out.row_prov.push(decode_prov(&mut r.read_nested(wt, field)?)?),
            12 => out.unplaced_cells.push(decode_table_cell(&mut r.read_nested(wt, field)?)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

fn decode_table_annotation(r: &mut WireReader<'_>, desc: &mut Option<String>) -> Result<(), PipestreamError> {
    let mut candidate = None;
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => decode_meta_text_into(&mut candidate, &mut r.read_nested(wt, field)?, 2)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    if desc.is_none() {
        *desc = candidate;
    }
    Ok(())
}

pub(super) fn decode_table_item(r: &mut WireReader<'_>) -> Result<TableItem, PipestreamError> {
    let mut out = TableItem::default();
    let mut meta = FloatingMetaText::default();
    let mut annot_desc = None;
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.self_ref = r.read_string(wt, field)?,
            2 => decode_ref_into(out.parent.get_or_insert_with(String::new), &mut r.read_nested(wt, field)?)?,
            3 => out.children.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            4 => out.content_layer = ContentLayer::from_wire(r.read_int32(wt, field)?),
            5 => decode_floating_meta_into(&mut meta, &mut r.read_nested(wt, field)?)?,
            6 => out.label = DocItemLabel::from_wire(r.read_int32(wt, field)?),
            7 => out.prov.push(decode_prov(&mut r.read_nested(wt, field)?)?),
            8 => out.captions.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            9 => out.references.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            10 => out.footnotes.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            12 => {
                decode_table_data_into(out.data.get_or_insert_with(Default::default), &mut r.read_nested(wt, field)?)?
            }
            13 => decode_source_into(&mut r.read_nested(wt, field)?, &mut out.track_sources)?,
            15 => decode_table_annotation(&mut r.read_nested(wt, field)?, &mut annot_desc)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    out.description = meta.resolve(annot_desc);
    Ok(out)
}

fn decode_tabular_chart_into(
    out: &mut TabularChartMeta,
    r: &mut WireReader<'_>,
    title_tag: u32,
    data_tag: u32,
) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        if field == title_tag {
            let t = r.read_string(wt, field)?;
            if !t.is_empty() {
                out.title = Some(t);
            }
        } else if field == data_tag {
            decode_table_data_into(
                out.chart_data.get_or_insert_with(Default::default),
                &mut r.read_nested(wt, field)?,
            )?;
        } else {
            r.skip_field(wt, field)?;
        }
    }
    Ok(())
}

fn decode_picture_meta_into(
    meta: &mut FloatingMetaText,
    chart: &mut Option<TabularChartMeta>,
    pic: &mut PictureItem,
    r: &mut WireReader<'_>,
) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => decode_meta_text_into(&mut meta.summary, &mut r.read_nested(wt, field)?, 3)?,
            2 => decode_meta_text_into(&mut meta.description, &mut r.read_nested(wt, field)?, 3)?,
            5 => decode_tabular_chart_into(
                chart.get_or_insert_with(Default::default),
                &mut r.read_nested(wt, field)?,
                3,
                4,
            )?,
            6 => decode_meta_text_into(&mut pic.code_text, &mut r.read_nested(wt, field)?, 3)?,
            12 => {
                let s = r.read_string(wt, field)?;
                if !s.is_empty() {
                    pic.accessibility_title = Some(s);
                }
            }
            13 => {
                let s = r.read_string(wt, field)?;
                if !s.is_empty() {
                    pic.alt_text = Some(s);
                }
            }
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

fn decode_picture_annotation(
    r: &mut WireReader<'_>,
    annot_desc: &mut Option<String>,
    annot_chart: &mut Option<TabularChartMeta>,
) -> Result<(), PipestreamError> {
    let mut desc = None;
    let mut chart = None;
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => decode_meta_text_into(&mut desc, &mut r.read_nested(wt, field)?, 2)?,
            5 => decode_tabular_chart_into(
                chart.get_or_insert_with(Default::default),
                &mut r.read_nested(wt, field)?,
                2,
                3,
            )?,
            _ => r.skip_field(wt, field)?,
        }
    }
    if annot_desc.is_none() {
        *annot_desc = desc;
    }
    if annot_chart.is_none() {
        *annot_chart = chart;
    }
    Ok(())
}

pub(super) fn decode_picture_item(r: &mut WireReader<'_>) -> Result<PictureItem, PipestreamError> {
    let mut out = PictureItem::default();
    let mut meta = FloatingMetaText::default();
    let mut meta_chart = None;
    let mut annot_desc = None;
    let mut annot_chart = None;
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.self_ref = r.read_string(wt, field)?,
            2 => decode_ref_into(out.parent.get_or_insert_with(String::new), &mut r.read_nested(wt, field)?)?,
            3 => out.children.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            4 => out.content_layer = ContentLayer::from_wire(r.read_int32(wt, field)?),
            5 => decode_picture_meta_into(&mut meta, &mut meta_chart, &mut out, &mut r.read_nested(wt, field)?)?,
            6 => out.label = DocItemLabel::from_wire(r.read_int32(wt, field)?),
            7 => out.prov.push(decode_prov(&mut r.read_nested(wt, field)?)?),
            8 => out.captions.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            9 => out.references.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            10 => out.footnotes.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            12 => decode_source_into(&mut r.read_nested(wt, field)?, &mut out.track_sources)?,
            14 => decode_picture_annotation(&mut r.read_nested(wt, field)?, &mut annot_desc, &mut annot_chart)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    out.description = meta.resolve(annot_desc);
    out.tabular_chart = meta_chart.or(annot_chart);
    Ok(out)
}

fn decode_graph_cell(r: &mut WireReader<'_>) -> Result<GraphCell, PipestreamError> {
    let mut out = GraphCell::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => {
                out.label = match r.read_int32(wt, field)? {
                    1 => GraphCellLabel::Key,
                    2 => GraphCellLabel::Value,
                    3 => GraphCellLabel::Checkbox,
                    _ => GraphCellLabel::Unspecified,
                };
            }
            2 => out.cell_id = r.read_int32(wt, field)?,
            3 => out.text = r.read_string(wt, field)?,
            4 => out.orig = r.read_string(wt, field)?,
            5 => decode_prov_into(out.prov.get_or_insert_with(Default::default), &mut r.read_nested(wt, field)?)?,
            6 => decode_ref_into(out.item_ref.get_or_insert_with(String::new), &mut r.read_nested(wt, field)?)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

fn decode_graph_link(r: &mut WireReader<'_>) -> Result<GraphLink, PipestreamError> {
    let mut out = GraphLink::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => {
                out.label = match r.read_int32(wt, field)? {
                    1 => GraphLinkLabel::ToValue,
                    2 => GraphLinkLabel::ToKey,
                    3 => GraphLinkLabel::ToParent,
                    4 => GraphLinkLabel::ToChild,
                    _ => GraphLinkLabel::Unspecified,
                };
            }
            2 => out.source_cell_id = r.read_int32(wt, field)?,
            3 => out.target_cell_id = r.read_int32(wt, field)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

fn decode_graph_data_into(out: &mut GraphData, r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.cells.push(decode_graph_cell(&mut r.read_nested(wt, field)?)?),
            2 => out.links.push(decode_graph_link(&mut r.read_nested(wt, field)?)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

pub(super) fn decode_kv_item(r: &mut WireReader<'_>) -> Result<KeyValueItem, PipestreamError> {
    let mut out = KeyValueItem::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.self_ref = r.read_string(wt, field)?,
            2 => decode_ref_into(out.parent.get_or_insert_with(String::new), &mut r.read_nested(wt, field)?)?,
            3 => out.children.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            4 => out.content_layer = ContentLayer::from_wire(r.read_int32(wt, field)?),
            6 => out.label = DocItemLabel::from_wire(r.read_int32(wt, field)?),
            7 => out.prov.push(decode_prov(&mut r.read_nested(wt, field)?)?),
            8 => out.captions.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            9 => out.references.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            10 => out.footnotes.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            12 => {
                decode_graph_data_into(out.graph.get_or_insert_with(Default::default), &mut r.read_nested(wt, field)?)?
            }
            13 => decode_source_into(&mut r.read_nested(wt, field)?, &mut out.track_sources)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

pub(super) fn decode_field_region(r: &mut WireReader<'_>) -> Result<FieldRegionItem, PipestreamError> {
    let mut out = FieldRegionItem::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.self_ref = r.read_string(wt, field)?,
            2 => decode_ref_into(out.parent.get_or_insert_with(String::new), &mut r.read_nested(wt, field)?)?,
            3 => out.children.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            4 => out.content_layer = ContentLayer::from_wire(r.read_int32(wt, field)?),
            6 => out.label = DocItemLabel::from_wire(r.read_int32(wt, field)?),
            7 => out.prov.push(decode_prov(&mut r.read_nested(wt, field)?)?),
            8 => decode_source_into(&mut r.read_nested(wt, field)?, &mut out.track_sources)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

pub(super) fn decode_field_item(r: &mut WireReader<'_>) -> Result<FieldItem, PipestreamError> {
    let mut out = FieldItem::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.self_ref = r.read_string(wt, field)?,
            2 => decode_ref_into(out.parent.get_or_insert_with(String::new), &mut r.read_nested(wt, field)?)?,
            3 => out.children.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            4 => out.content_layer = ContentLayer::from_wire(r.read_int32(wt, field)?),
            6 => out.label = DocItemLabel::from_wire(r.read_int32(wt, field)?),
            7 => out.prov.push(decode_prov(&mut r.read_nested(wt, field)?)?),
            8 => decode_source_into(&mut r.read_nested(wt, field)?, &mut out.track_sources)?,
            10 => out.field_name = Some(r.read_string(wt, field)?),
            11 => out.options.push(r.read_string(wt, field)?),
            12 => out.selected_index = Some(r.read_int32(wt, field)?),
            16 => out.value = Some(r.read_string(wt, field)?),
            17 => out.default_value = Some(r.read_string(wt, field)?),
            21 => out.description = Some(r.read_string(wt, field)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

fn decode_media_ref_into(out: &mut MediaRef, r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.mimetype = r.read_int32(wt, field)?,
            2 => {
                out.url = Some(r.read_string(wt, field)?);
                out.file_path = None;
            }
            3 => {
                out.file_path = Some(r.read_string(wt, field)?);
                out.url = None;
            }
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

pub(super) fn decode_track_item(r: &mut WireReader<'_>) -> Result<TrackItem, PipestreamError> {
    let mut out = TrackItem::default();
    let mut meta = FloatingMetaText::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.self_ref = r.read_string(wt, field)?,
            2 => decode_ref_into(out.parent.get_or_insert_with(String::new), &mut r.read_nested(wt, field)?)?,
            3 => out.children.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            4 => out.content_layer = ContentLayer::from_wire(r.read_int32(wt, field)?),
            5 => decode_floating_meta_into(&mut meta, &mut r.read_nested(wt, field)?)?,
            6 => out.label = DocItemLabel::from_wire(r.read_int32(wt, field)?),
            7 => out.prov.push(decode_prov(&mut r.read_nested(wt, field)?)?),
            8 => out.captions.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            9 => out.references.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            10 => out.footnotes.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            12 => decode_source_into(&mut r.read_nested(wt, field)?, &mut out.track_sources)?,
            15 => {
                decode_media_ref_into(out.audio.get_or_insert_with(Default::default), &mut r.read_nested(wt, field)?)?
            }
            16 => {
                decode_media_ref_into(out.video.get_or_insert_with(Default::default), &mut r.read_nested(wt, field)?)?
            }
            _ => r.skip_field(wt, field)?,
        }
    }
    out.description = meta.resolve(None);
    Ok(out)
}
