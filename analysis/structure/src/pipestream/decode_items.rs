//! Binary protobuf decoders for `TableItem`, `PictureItem`, `KeyValueItem`,
//! `FormItem`, `FieldRegionItem`, `FieldItem`, and `TrackItem`.

use super::PipestreamError;
use super::decode::{decode_alignment, decode_bbox, decode_prov, decode_ref, decode_source_into};
use super::types::{
    Alignment, ContentLayer, DocItemLabel, FieldItem, FieldRegionItem, GraphCell, GraphCellLabel, GraphData, GraphLink,
    GraphLinkLabel, KeyValueItem, MediaRef, PictureItem, RawTableCell, TableData, TableItem, TabularChartMeta,
    TrackItem,
};
use super::wire::WireReader;

fn decode_meta_text(r: &mut WireReader<'_>, text_tag: u32) -> Result<Option<String>, PipestreamError> {
    let mut text = None;
    while let Some((field, wt)) = r.next_tag()? {
        if field == text_tag {
            let s = r.read_string(wt, field)?;
            if !s.is_empty() {
                text = Some(s);
            }
        } else {
            r.skip_field(wt, field)?;
        }
    }
    Ok(text)
}

fn decode_floating_description(r: &mut WireReader<'_>) -> Result<Option<String>, PipestreamError> {
    let mut summary = None;
    let mut desc = None;
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => summary = decode_meta_text(&mut r.read_nested(wt, field)?, 3)?,
            2 => desc = decode_meta_text(&mut r.read_nested(wt, field)?, 3)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(desc.or(summary))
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
            1 => out.bbox = Some(decode_bbox(&mut r.read_nested(wt, field)?)?),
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
            13 => out.ref_item = Some(decode_ref(&mut r.read_nested(wt, field)?)?),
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

pub(super) fn decode_table_data(r: &mut WireReader<'_>) -> Result<TableData, PipestreamError> {
    let mut out = TableData::default();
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
    Ok(out)
}

fn decode_table_annotation(r: &mut WireReader<'_>, desc: &mut Option<String>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => {
                if let Some(t) = decode_meta_text(&mut r.read_nested(wt, field)?, 2)?
                    && desc.is_none()
                {
                    *desc = Some(t);
                }
            }
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

pub(super) fn decode_table_item(r: &mut WireReader<'_>) -> Result<TableItem, PipestreamError> {
    let mut out = TableItem::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.self_ref = r.read_string(wt, field)?,
            2 => out.parent = Some(decode_ref(&mut r.read_nested(wt, field)?)?),
            3 => out.children.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            4 => out.content_layer = ContentLayer::from_wire(r.read_int32(wt, field)?),
            5 => {
                if let Some(d) = decode_floating_description(&mut r.read_nested(wt, field)?)? {
                    out.description = Some(d);
                }
            }
            6 => out.label = DocItemLabel::from_wire(r.read_int32(wt, field)?),
            7 => out.prov.push(decode_prov(&mut r.read_nested(wt, field)?)?),
            8 => out.captions.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            9 => out.references.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            10 => out.footnotes.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            12 => out.data = Some(decode_table_data(&mut r.read_nested(wt, field)?)?),
            13 => decode_source_into(&mut r.read_nested(wt, field)?, &mut out.track_sources)?,
            15 => decode_table_annotation(&mut r.read_nested(wt, field)?, &mut out.description)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

fn decode_tabular_chart(
    r: &mut WireReader<'_>,
    title_tag: u32,
    data_tag: u32,
) -> Result<TabularChartMeta, PipestreamError> {
    let mut out = TabularChartMeta::default();
    while let Some((field, wt)) = r.next_tag()? {
        if field == title_tag {
            let t = r.read_string(wt, field)?;
            if !t.is_empty() {
                out.title = Some(t);
            }
        } else if field == data_tag {
            out.chart_data = Some(decode_table_data(&mut r.read_nested(wt, field)?)?);
        } else {
            r.skip_field(wt, field)?;
        }
    }
    Ok(out)
}

fn decode_picture_meta(r: &mut WireReader<'_>, pic: &mut PictureItem) -> Result<(), PipestreamError> {
    let mut summary = None;
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => summary = decode_meta_text(&mut r.read_nested(wt, field)?, 3)?,
            2 => pic.description = decode_meta_text(&mut r.read_nested(wt, field)?, 3)?,
            5 => pic.tabular_chart = Some(decode_tabular_chart(&mut r.read_nested(wt, field)?, 3, 4)?),
            6 => pic.code_text = decode_meta_text(&mut r.read_nested(wt, field)?, 3)?,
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
    if pic.description.is_none() {
        pic.description = summary;
    }
    Ok(())
}

fn decode_picture_annotation(r: &mut WireReader<'_>, pic: &mut PictureItem) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => {
                if let Some(d) = decode_meta_text(&mut r.read_nested(wt, field)?, 2)?
                    && pic.description.is_none()
                {
                    pic.description = Some(d);
                }
            }
            5 => {
                let chart = decode_tabular_chart(&mut r.read_nested(wt, field)?, 2, 3)?;
                if pic.tabular_chart.is_none() {
                    pic.tabular_chart = Some(chart);
                }
            }
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

pub(super) fn decode_picture_item(r: &mut WireReader<'_>) -> Result<PictureItem, PipestreamError> {
    let mut out = PictureItem::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.self_ref = r.read_string(wt, field)?,
            2 => out.parent = Some(decode_ref(&mut r.read_nested(wt, field)?)?),
            3 => out.children.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            4 => out.content_layer = ContentLayer::from_wire(r.read_int32(wt, field)?),
            5 => decode_picture_meta(&mut r.read_nested(wt, field)?, &mut out)?,
            6 => out.label = DocItemLabel::from_wire(r.read_int32(wt, field)?),
            7 => out.prov.push(decode_prov(&mut r.read_nested(wt, field)?)?),
            8 => out.captions.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            9 => out.references.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            10 => out.footnotes.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            12 => decode_source_into(&mut r.read_nested(wt, field)?, &mut out.track_sources)?,
            14 => decode_picture_annotation(&mut r.read_nested(wt, field)?, &mut out)?,
            _ => r.skip_field(wt, field)?,
        }
    }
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
            5 => out.prov = Some(decode_prov(&mut r.read_nested(wt, field)?)?),
            6 => out.item_ref = Some(decode_ref(&mut r.read_nested(wt, field)?)?),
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

fn decode_graph_data(r: &mut WireReader<'_>) -> Result<GraphData, PipestreamError> {
    let mut out = GraphData::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.cells.push(decode_graph_cell(&mut r.read_nested(wt, field)?)?),
            2 => out.links.push(decode_graph_link(&mut r.read_nested(wt, field)?)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

pub(super) fn decode_kv_item(r: &mut WireReader<'_>) -> Result<KeyValueItem, PipestreamError> {
    let mut out = KeyValueItem::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.self_ref = r.read_string(wt, field)?,
            2 => out.parent = Some(decode_ref(&mut r.read_nested(wt, field)?)?),
            3 => out.children.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            4 => out.content_layer = ContentLayer::from_wire(r.read_int32(wt, field)?),
            6 => out.label = DocItemLabel::from_wire(r.read_int32(wt, field)?),
            7 => out.prov.push(decode_prov(&mut r.read_nested(wt, field)?)?),
            8 => out.captions.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            9 => out.references.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            10 => out.footnotes.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            12 => out.graph = Some(decode_graph_data(&mut r.read_nested(wt, field)?)?),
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
            2 => out.parent = Some(decode_ref(&mut r.read_nested(wt, field)?)?),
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
            2 => out.parent = Some(decode_ref(&mut r.read_nested(wt, field)?)?),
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

fn decode_media_ref(r: &mut WireReader<'_>) -> Result<MediaRef, PipestreamError> {
    let mut out = MediaRef::default();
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
    Ok(out)
}

pub(super) fn decode_track_item(r: &mut WireReader<'_>) -> Result<TrackItem, PipestreamError> {
    let mut out = TrackItem::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.self_ref = r.read_string(wt, field)?,
            2 => out.parent = Some(decode_ref(&mut r.read_nested(wt, field)?)?),
            3 => out.children.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            4 => out.content_layer = ContentLayer::from_wire(r.read_int32(wt, field)?),
            5 => out.description = decode_floating_description(&mut r.read_nested(wt, field)?)?,
            6 => out.label = DocItemLabel::from_wire(r.read_int32(wt, field)?),
            7 => out.prov.push(decode_prov(&mut r.read_nested(wt, field)?)?),
            8 => out.captions.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            9 => out.references.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            10 => out.footnotes.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            12 => decode_source_into(&mut r.read_nested(wt, field)?, &mut out.track_sources)?,
            15 => out.audio = Some(decode_media_ref(&mut r.read_nested(wt, field)?)?),
            16 => out.video = Some(decode_media_ref(&mut r.read_nested(wt, field)?)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}
