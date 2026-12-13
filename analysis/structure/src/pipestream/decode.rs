//! Binary protobuf decoders for `Document`, `GroupItem`, `ProvenanceItem`,
//! and `BaseTextItem` variants in `ai.pipestream.document.v1`.

use super::PipestreamError;
use super::decode_items::{
    decode_field_item, decode_field_region, decode_kv_item, decode_picture_item, decode_table_item, decode_track_item,
};
use super::types::{
    Alignment, BaseTextItem, BoundingBox, ContentLayer, CoordOrigin, DocItemLabel, DocumentOrigin, GroupItem,
    GroupLabel, PageItem, ParseIdentity, ProvenanceItem, RawDocument, Size, TextItemBase, TextVariant, TimeSpan,
    TrackSource,
};
use super::wire::WireReader;

pub(super) fn decode_raw_document(bytes: &[u8]) -> Result<RawDocument, PipestreamError> {
    let mut r = WireReader::new(bytes);
    let mut doc = RawDocument::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => doc.schema_name = Some(r.read_string(wt, field)?),
            2 => doc.version = Some(r.read_string(wt, field)?),
            3 => doc.name = r.read_string(wt, field)?,
            4 => doc.origin = Some(decode_origin(&mut r.read_nested(wt, field)?)?),
            5 => doc.body = Some(decode_group(&mut r.read_nested(wt, field)?)?),
            6 => doc.groups.push(decode_group(&mut r.read_nested(wt, field)?)?),
            7 => doc.texts.push(decode_base_text(&mut r.read_nested(wt, field)?)?),
            8 => doc.pictures.push(decode_picture_item(&mut r.read_nested(wt, field)?)?),
            9 => doc.tables.push(decode_table_item(&mut r.read_nested(wt, field)?)?),
            10 => doc.key_value_items.push(decode_kv_item(&mut r.read_nested(wt, field)?)?),
            11 => doc.form_items.push(decode_kv_item(&mut r.read_nested(wt, field)?)?),
            12 => {
                let (k, v) = decode_page_entry(&mut r.read_nested(wt, field)?)?;
                doc.pages.insert(k, v);
            }
            13 => doc.furniture = Some(decode_group(&mut r.read_nested(wt, field)?)?),
            14 => doc.field_regions.push(decode_field_region(&mut r.read_nested(wt, field)?)?),
            15 => doc.field_items.push(decode_field_item(&mut r.read_nested(wt, field)?)?),
            16 => decode_source_meta(&mut r.read_nested(wt, field)?, &mut doc)?,
            29 => doc.parse = Some(decode_parse_identity(&mut r.read_nested(wt, field)?)?),
            31 => {
                skip_all(&mut r.read_nested(wt, field)?)?;
                doc.warnings_count += 1;
            }
            33 => doc.tracks.push(decode_track_item(&mut r.read_nested(wt, field)?)?),
            // Reserved/extension fields (including field 30) are skipped by wire framing.
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(doc)
}

pub(super) fn skip_all(r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        r.skip_field(wt, field)?;
    }
    Ok(())
}

pub(super) fn decode_ref(r: &mut WireReader<'_>) -> Result<String, PipestreamError> {
    let mut out = String::new();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out = r.read_string(wt, field)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

pub(super) fn decode_alignment(v: i32) -> Alignment {
    match v {
        1 => Alignment::Left,
        2 => Alignment::Center,
        3 => Alignment::Right,
        4 => Alignment::Justify,
        _ => Alignment::Unspecified,
    }
}

fn decode_origin(r: &mut WireReader<'_>) -> Result<DocumentOrigin, PipestreamError> {
    let mut out = DocumentOrigin::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.mimetype = r.read_string(wt, field)?,
            2 => out.binary_hash = r.read_uint64(wt, field)?,
            3 => out.filename = r.read_string(wt, field)?,
            4 => out.uri = Some(r.read_string(wt, field)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

fn decode_source_meta(r: &mut WireReader<'_>, doc: &mut RawDocument) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => doc.source_title = Some(r.read_string(wt, field)?),
            5 => doc.source_language = Some(r.read_string(wt, field)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

fn decode_parse_identity(r: &mut WireReader<'_>) -> Result<ParseIdentity, PipestreamError> {
    let mut out = ParseIdentity::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.producer = r.read_string(wt, field)?,
            2 => out.options_digest = r.read_string(wt, field)?,
            3 => out.settings_digest = r.read_string(wt, field)?,
            4 => out.build = r.read_string(wt, field)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

fn decode_page_entry(r: &mut WireReader<'_>) -> Result<(i32, PageItem), PipestreamError> {
    let mut key = 0i32;
    let mut val = PageItem::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => key = r.read_int32(wt, field)?,
            2 => val = decode_page_item(&mut r.read_nested(wt, field)?)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok((key, val))
}

fn decode_page_item(r: &mut WireReader<'_>) -> Result<PageItem, PipestreamError> {
    let mut out = PageItem::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.size = Some(decode_size(&mut r.read_nested(wt, field)?)?),
            3 => out.page_no = r.read_int32(wt, field)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

fn decode_size(r: &mut WireReader<'_>) -> Result<Size, PipestreamError> {
    let mut out = Size::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.width = r.read_f64(wt, field)?,
            2 => out.height = r.read_f64(wt, field)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

pub(super) fn decode_source_into(r: &mut WireReader<'_>, tracks: &mut Vec<TrackSource>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => tracks.push(decode_track_source(&mut r.read_nested(wt, field)?)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

fn decode_track_source(r: &mut WireReader<'_>) -> Result<TrackSource, PipestreamError> {
    let mut out = TrackSource::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.start_time = Some(r.read_f64(wt, field)?),
            2 => out.end_time = Some(r.read_f64(wt, field)?),
            3 => out.identifier = Some(r.read_string(wt, field)?),
            4 => out.voice = Some(r.read_string(wt, field)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

pub(super) fn decode_bbox(r: &mut WireReader<'_>) -> Result<BoundingBox, PipestreamError> {
    let mut out = BoundingBox::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.l = r.read_f64(wt, field)?,
            2 => out.t = r.read_f64(wt, field)?,
            3 => out.r = r.read_f64(wt, field)?,
            4 => out.b = r.read_f64(wt, field)?,
            5 => {
                out.coord_origin = match r.read_int32(wt, field)? {
                    1 => CoordOrigin::TopLeft,
                    2 => CoordOrigin::BottomLeft,
                    _ => CoordOrigin::Unspecified,
                };
            }
            6 => out.coord_origin_raw = Some(r.read_string(wt, field)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

fn decode_time_span(r: &mut WireReader<'_>) -> Result<TimeSpan, PipestreamError> {
    let mut out = TimeSpan::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.start_ms = r.read_f64(wt, field)?,
            2 => out.end_ms = r.read_f64(wt, field)?,
            3 => out.track = Some(r.read_int32(wt, field)?),
            4 => out.speaker = Some(r.read_string(wt, field)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

pub(super) fn decode_prov(r: &mut WireReader<'_>) -> Result<ProvenanceItem, PipestreamError> {
    let mut out = ProvenanceItem::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => {
                out.page_no = r.read_int32(wt, field)?;
                out.has_page_no = true;
            }
            2 => out.bbox = Some(decode_bbox(&mut r.read_nested(wt, field)?)?),
            4 => {
                out.time = Some(decode_time_span(&mut r.read_nested(wt, field)?)?);
                out.has_non_page_locator = true;
            }
            5 | 6 | 8 => {
                out.has_non_page_locator = true;
                skip_all(&mut r.read_nested(wt, field)?)?;
            }
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

fn decode_group(r: &mut WireReader<'_>) -> Result<GroupItem, PipestreamError> {
    let mut out = GroupItem::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.self_ref = r.read_string(wt, field)?,
            2 => out.parent = Some(decode_ref(&mut r.read_nested(wt, field)?)?),
            3 => out.children.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            4 => out.content_layer = ContentLayer::from_wire(r.read_int32(wt, field)?),
            6 => out.name = Some(r.read_string(wt, field)?),
            7 => out.label = GroupLabel::from_wire(r.read_int32(wt, field)?),
            10 => decode_source_into(&mut r.read_nested(wt, field)?, &mut out.track_sources)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

fn decode_text_base(r: &mut WireReader<'_>) -> Result<TextItemBase, PipestreamError> {
    let mut out = TextItemBase::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.self_ref = r.read_string(wt, field)?,
            2 => out.parent = Some(decode_ref(&mut r.read_nested(wt, field)?)?),
            3 => out.children.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            4 => out.content_layer = ContentLayer::from_wire(r.read_int32(wt, field)?),
            6 => out.label = DocItemLabel::from_wire(r.read_int32(wt, field)?),
            7 => out.prov.push(decode_prov(&mut r.read_nested(wt, field)?)?),
            8 => out.orig = r.read_string(wt, field)?,
            9 => out.text = r.read_string(wt, field)?,
            12 => decode_source_into(&mut r.read_nested(wt, field)?, &mut out.track_sources)?,
            15 => out.admonition_kind = Some(r.read_string(wt, field)?),
            28 => out.admonition_kind_enum = r.read_int32(wt, field)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(out)
}

fn decode_wrapped_base(r: &mut WireReader<'_>) -> Result<TextItemBase, PipestreamError> {
    let mut base = TextItemBase::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => base = decode_text_base(&mut r.read_nested(wt, field)?)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(base)
}

fn decode_leveled_base(r: &mut WireReader<'_>) -> Result<(TextItemBase, i32), PipestreamError> {
    let mut base = TextItemBase::default();
    let mut level = 0i32;
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => base = decode_text_base(&mut r.read_nested(wt, field)?)?,
            2 => level = r.read_int32(wt, field)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok((base, level))
}

fn decode_list_item(r: &mut WireReader<'_>) -> Result<TextVariant, PipestreamError> {
    let mut base = TextItemBase::default();
    let mut enumerated = false;
    let mut marker = None;
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => base = decode_text_base(&mut r.read_nested(wt, field)?)?,
            2 => enumerated = r.read_bool(wt, field)?,
            3 => marker = Some(r.read_string(wt, field)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(TextVariant::ListItem { base, enumerated, marker })
}

fn decode_field_value(r: &mut WireReader<'_>) -> Result<TextVariant, PipestreamError> {
    let mut base = TextItemBase::default();
    let mut kind = String::new();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => base = decode_text_base(&mut r.read_nested(wt, field)?)?,
            2 => kind = r.read_string(wt, field)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(TextVariant::FieldValue { base, kind })
}

fn decode_code_item(r: &mut WireReader<'_>) -> Result<TextVariant, PipestreamError> {
    let mut base = TextItemBase::default();
    let mut language_raw = None;
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => base.self_ref = r.read_string(wt, field)?,
            2 => base.parent = Some(decode_ref(&mut r.read_nested(wt, field)?)?),
            3 => base.children.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            4 => base.content_layer = ContentLayer::from_wire(r.read_int32(wt, field)?),
            6 => base.label = DocItemLabel::from_wire(r.read_int32(wt, field)?),
            7 => base.prov.push(decode_prov(&mut r.read_nested(wt, field)?)?),
            8 => base.orig = r.read_string(wt, field)?,
            9 => base.text = r.read_string(wt, field)?,
            12 => decode_source_into(&mut r.read_nested(wt, field)?, &mut base.track_sources)?,
            14 => base.captions.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            15 => base.references.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            16 => base.footnotes.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            19 => language_raw = Some(r.read_string(wt, field)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(TextVariant::Code { base, language_raw })
}

fn decode_base_text(r: &mut WireReader<'_>) -> Result<BaseTextItem, PipestreamError> {
    let mut variant = None;
    while let Some((field, wt)) = r.next_tag()? {
        variant = Some(match field {
            1 => TextVariant::Title(decode_wrapped_base(&mut r.read_nested(wt, field)?)?),
            2 => {
                let (base, level) = decode_leveled_base(&mut r.read_nested(wt, field)?)?;
                TextVariant::SectionHeader { base, level }
            }
            3 => decode_list_item(&mut r.read_nested(wt, field)?)?,
            4 => decode_code_item(&mut r.read_nested(wt, field)?)?,
            5 => TextVariant::Formula(decode_wrapped_base(&mut r.read_nested(wt, field)?)?),
            6 => TextVariant::Text(decode_wrapped_base(&mut r.read_nested(wt, field)?)?),
            7 => {
                let (base, level) = decode_leveled_base(&mut r.read_nested(wt, field)?)?;
                TextVariant::FieldHeading { base, level }
            }
            8 => decode_field_value(&mut r.read_nested(wt, field)?)?,
            _ => {
                r.skip_field(wt, field)?;
                continue;
            }
        });
    }
    Ok(BaseTextItem { variant })
}
