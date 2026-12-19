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
            4 => decode_origin_into(doc.origin.get_or_insert_with(Default::default), &mut r.read_nested(wt, field)?)?,
            5 => decode_group_into(doc.body.get_or_insert_with(Default::default), &mut r.read_nested(wt, field)?)?,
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
            13 => {
                decode_group_into(doc.furniture.get_or_insert_with(Default::default), &mut r.read_nested(wt, field)?)?;
            }
            14 => doc.field_regions.push(decode_field_region(&mut r.read_nested(wt, field)?)?),
            15 => doc.field_items.push(decode_field_item(&mut r.read_nested(wt, field)?)?),
            16 => decode_source_meta(&mut r.read_nested(wt, field)?, &mut doc)?,
            29 => {
                decode_parse_identity_into(
                    doc.parse.get_or_insert_with(Default::default),
                    &mut r.read_nested(wt, field)?,
                )?;
            }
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

pub(super) fn decode_ref_into(out: &mut String, r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => *out = r.read_string(wt, field)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

pub(super) fn decode_ref(r: &mut WireReader<'_>) -> Result<String, PipestreamError> {
    let mut out = String::new();
    decode_ref_into(&mut out, r)?;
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

fn decode_origin_into(out: &mut DocumentOrigin, r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.mimetype = r.read_string(wt, field)?,
            2 => out.binary_hash = r.read_uint64(wt, field)?,
            3 => out.filename = r.read_string(wt, field)?,
            4 => out.uri = Some(r.read_string(wt, field)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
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

fn decode_parse_identity_into(out: &mut ParseIdentity, r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.producer = r.read_string(wt, field)?,
            2 => out.options_digest = r.read_string(wt, field)?,
            3 => out.settings_digest = r.read_string(wt, field)?,
            4 => out.build = r.read_string(wt, field)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

fn decode_page_entry(r: &mut WireReader<'_>) -> Result<(i32, PageItem), PipestreamError> {
    let mut key = 0i32;
    let mut val = PageItem::default();
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => key = r.read_int32(wt, field)?,
            2 => decode_page_item_into(&mut val, &mut r.read_nested(wt, field)?)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok((key, val))
}

fn decode_page_item_into(out: &mut PageItem, r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => decode_size_into(out.size.get_or_insert_with(Default::default), &mut r.read_nested(wt, field)?)?,
            3 => out.page_no = r.read_int32(wt, field)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

fn decode_size_into(out: &mut Size, r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.width = r.read_f64(wt, field)?,
            2 => out.height = r.read_f64(wt, field)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

pub(super) fn decode_source_into(r: &mut WireReader<'_>, tracks: &mut Vec<TrackSource>) -> Result<(), PipestreamError> {
    let mut track = None;
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => {
                decode_track_source_into(track.get_or_insert_with(Default::default), &mut r.read_nested(wt, field)?)?;
            }
            _ => r.skip_field(wt, field)?,
        }
    }
    if let Some(ts) = track {
        tracks.push(ts);
    }
    Ok(())
}

fn decode_track_source_into(out: &mut TrackSource, r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.start_time = Some(r.read_f64(wt, field)?),
            2 => out.end_time = Some(r.read_f64(wt, field)?),
            3 => out.identifier = Some(r.read_string(wt, field)?),
            4 => out.voice = Some(r.read_string(wt, field)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

pub(super) fn decode_bbox_into(out: &mut BoundingBox, r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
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
    Ok(())
}

fn decode_time_span_into(out: &mut TimeSpan, r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.start_ms = r.read_f64(wt, field)?,
            2 => out.end_ms = r.read_f64(wt, field)?,
            3 => out.track = Some(r.read_int32(wt, field)?),
            4 => out.speaker = Some(r.read_string(wt, field)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

fn decode_int_span_into(out: &mut (i32, i32), r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.0 = r.read_int32(wt, field)?,
            2 => out.1 = r.read_int32(wt, field)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

pub(super) fn decode_prov_into(out: &mut ProvenanceItem, r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => {
                out.page_no = r.read_int32(wt, field)?;
                out.has_page_no = true;
            }
            2 => decode_bbox_into(out.bbox.get_or_insert_with(Default::default), &mut r.read_nested(wt, field)?)?,
            3 => decode_int_span_into(out.charspan.get_or_insert((0, 0)), &mut r.read_nested(wt, field)?)?,
            4 => decode_time_span_into(out.time.get_or_insert_with(Default::default), &mut r.read_nested(wt, field)?)?,
            5 | 6 | 8 => {
                let kind = match field {
                    5 => "byte_range",
                    6 => "grid",
                    8 => "line_range",
                    _ => unreachable!(),
                };
                out.unsupported_locator.get_or_insert(kind);
                skip_all(&mut r.read_nested(wt, field)?)?;
            }
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

pub(super) fn decode_prov(r: &mut WireReader<'_>) -> Result<ProvenanceItem, PipestreamError> {
    let mut out = ProvenanceItem::default();
    decode_prov_into(&mut out, r)?;
    Ok(out)
}

fn decode_group_into(out: &mut GroupItem, r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.self_ref = r.read_string(wt, field)?,
            2 => decode_ref_into(out.parent.get_or_insert_with(String::new), &mut r.read_nested(wt, field)?)?,
            3 => out.children.push(decode_ref(&mut r.read_nested(wt, field)?)?),
            4 => out.content_layer = ContentLayer::from_wire(r.read_int32(wt, field)?),
            6 => out.name = Some(r.read_string(wt, field)?),
            7 => out.label = GroupLabel::from_wire(r.read_int32(wt, field)?),
            10 => decode_source_into(&mut r.read_nested(wt, field)?, &mut out.track_sources)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

fn decode_group(r: &mut WireReader<'_>) -> Result<GroupItem, PipestreamError> {
    let mut out = GroupItem::default();
    decode_group_into(&mut out, r)?;
    Ok(out)
}

fn decode_text_base_into(out: &mut TextItemBase, r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => out.self_ref = r.read_string(wt, field)?,
            2 => decode_ref_into(out.parent.get_or_insert_with(String::new), &mut r.read_nested(wt, field)?)?,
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
    Ok(())
}

fn decode_wrapped_base_into(base: &mut TextItemBase, r: &mut WireReader<'_>) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => decode_text_base_into(base, &mut r.read_nested(wt, field)?)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

fn decode_leveled_base_into(
    base: &mut TextItemBase,
    level: &mut i32,
    r: &mut WireReader<'_>,
) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => decode_text_base_into(base, &mut r.read_nested(wt, field)?)?,
            2 => *level = r.read_int32(wt, field)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

fn decode_list_item_into(
    base: &mut TextItemBase,
    enumerated: &mut bool,
    marker: &mut Option<String>,
    r: &mut WireReader<'_>,
) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => decode_text_base_into(base, &mut r.read_nested(wt, field)?)?,
            2 => *enumerated = r.read_bool(wt, field)?,
            3 => *marker = Some(r.read_string(wt, field)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

fn decode_field_value_into(
    base: &mut TextItemBase,
    kind: &mut String,
    r: &mut WireReader<'_>,
) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => decode_text_base_into(base, &mut r.read_nested(wt, field)?)?,
            2 => *kind = r.read_string(wt, field)?,
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

fn decode_code_item_into(
    base: &mut TextItemBase,
    language_raw: &mut Option<String>,
    r: &mut WireReader<'_>,
) -> Result<(), PipestreamError> {
    while let Some((field, wt)) = r.next_tag()? {
        match field {
            1 => base.self_ref = r.read_string(wt, field)?,
            2 => decode_ref_into(base.parent.get_or_insert_with(String::new), &mut r.read_nested(wt, field)?)?,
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
            19 => *language_raw = Some(r.read_string(wt, field)?),
            _ => r.skip_field(wt, field)?,
        }
    }
    Ok(())
}

fn decode_base_text(r: &mut WireReader<'_>) -> Result<BaseTextItem, PipestreamError> {
    let mut variant = None;
    while let Some((field, wt)) = r.next_tag()? {
        if !(1..=8).contains(&field) {
            r.skip_field(wt, field)?;
            continue;
        }
        let mut sub = r.read_nested(wt, field)?;
        match field {
            1 => {
                if !matches!(variant, Some(TextVariant::Title(_))) {
                    variant = Some(TextVariant::Title(TextItemBase::default()));
                }
                if let Some(TextVariant::Title(base)) = &mut variant {
                    decode_wrapped_base_into(base, &mut sub)?;
                }
            }
            2 => {
                if !matches!(variant, Some(TextVariant::SectionHeader { .. })) {
                    variant = Some(TextVariant::SectionHeader { base: TextItemBase::default(), level: 0 });
                }
                if let Some(TextVariant::SectionHeader { base, level }) = &mut variant {
                    decode_leveled_base_into(base, level, &mut sub)?;
                }
            }
            3 => {
                if !matches!(variant, Some(TextVariant::ListItem { .. })) {
                    variant =
                        Some(TextVariant::ListItem { base: TextItemBase::default(), enumerated: false, marker: None });
                }
                if let Some(TextVariant::ListItem { base, enumerated, marker }) = &mut variant {
                    decode_list_item_into(base, enumerated, marker, &mut sub)?;
                }
            }
            4 => {
                if !matches!(variant, Some(TextVariant::Code { .. })) {
                    variant = Some(TextVariant::Code { base: TextItemBase::default(), language_raw: None });
                }
                if let Some(TextVariant::Code { base, language_raw }) = &mut variant {
                    decode_code_item_into(base, language_raw, &mut sub)?;
                }
            }
            5 => {
                if !matches!(variant, Some(TextVariant::Formula(_))) {
                    variant = Some(TextVariant::Formula(TextItemBase::default()));
                }
                if let Some(TextVariant::Formula(base)) = &mut variant {
                    decode_wrapped_base_into(base, &mut sub)?;
                }
            }
            6 => {
                if !matches!(variant, Some(TextVariant::Text(_))) {
                    variant = Some(TextVariant::Text(TextItemBase::default()));
                }
                if let Some(TextVariant::Text(base)) = &mut variant {
                    decode_wrapped_base_into(base, &mut sub)?;
                }
            }
            7 => {
                if !matches!(variant, Some(TextVariant::FieldHeading { .. })) {
                    variant = Some(TextVariant::FieldHeading { base: TextItemBase::default(), level: 0 });
                }
                if let Some(TextVariant::FieldHeading { base, level }) = &mut variant {
                    decode_leveled_base_into(base, level, &mut sub)?;
                }
            }
            8 => {
                if !matches!(variant, Some(TextVariant::FieldValue { .. })) {
                    variant = Some(TextVariant::FieldValue { base: TextItemBase::default(), kind: String::new() });
                }
                if let Some(TextVariant::FieldValue { base, kind }) = &mut variant {
                    decode_field_value_into(base, kind, &mut sub)?;
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(BaseTextItem { variant })
}
