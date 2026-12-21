//! Apache Ossie ontology YAML reader (`name` / `concept`, `iri` / `IRI`,
//! `description`, `prefixes`, `aliases`, `extends` / `broader`, and `relationships`).

mod yaml;

use std::collections::HashMap;

use turbo_glossary::decode_utf8;

use self::yaml::{YamlVal, lex_lines, parse_node, yaml_err};
use super::build::{
    SKOS_ALT_LABEL, SKOS_BROADER, SKOS_DEFINITION, SKOS_HIDDEN_LABEL, SKOS_NARROWER, SKOS_PREF_LABEL, SKOS_RELATED,
    SchemeBuilder, has_iri_scheme,
};
use super::iri::resolve_iri;
use super::{ConceptScheme, SchemeError, SchemeFormat, SchemeReadOptions};

pub(super) fn read_ossie_yaml(bytes: &[u8], options: &SchemeReadOptions) -> Result<ConceptScheme, SchemeError> {
    let (text, _) = decode_utf8(bytes).map_err(|e| SchemeError::ParseError {
        format: SchemeFormat::OssieYaml,
        line: 1,
        detail: e.to_string(),
    })?;
    let lines = lex_lines(text)?;
    if lines.is_empty() {
        let id =
            options.scheme_id.as_deref().map(str::trim).filter(|s| !s.is_empty()).ok_or(SchemeError::BlankSchemeId)?;
        return Err(SchemeError::EmptyScheme { scheme_id: id.to_owned() });
    }
    let mut idx = 0;
    let root = parse_node(&lines, &mut idx, lines[0].indent, 0)?;
    if let Some(line) = lines.get(idx) {
        return yaml_err(line.num, "unexpected trailing YAML content");
    }
    build_ossie_scheme(root, options)
}

fn map_get<'a>(entries: &'a [(String, usize, YamlVal)], keys: &[&str]) -> Option<&'a YamlVal> {
    for &want in keys {
        if let Some((_, _, v)) = entries.iter().find(|(k, _, _)| k == want) {
            return Some(v);
        }
    }
    None
}

fn as_str(val: &YamlVal) -> Option<&str> {
    match val {
        YamlVal::Scalar(s) => Some(s.as_str()),
        _ => None,
    }
}

fn collect_strings(val: &YamlVal) -> Vec<String> {
    match val {
        YamlVal::Scalar(s) if !s.trim().is_empty() => vec![s.clone()],
        YamlVal::Seq(items) => items.iter().filter_map(|(_, v)| as_str(v).map(str::to_owned)).collect(),
        _ => Vec::new(),
    }
}

fn expand_ossie_iri(raw: &str, prefixes: &HashMap<String, String>, base: Option<&str>) -> String {
    let trimmed = raw.trim();
    if let Some((pfx, local)) = trimmed.split_once(':')
        && let Some(ns) = prefixes.get(pfx)
    {
        return format!("{ns}{local}");
    }
    if has_iri_scheme(trimmed) {
        return trimmed.to_owned();
    }
    resolve_iri(base, trimmed)
}

fn build_ossie_scheme(root: YamlVal, options: &SchemeReadOptions) -> Result<ConceptScheme, SchemeError> {
    let mut prefixes = HashMap::new();
    let mut base_iri = options.base_iri.clone();
    let mut doc_lang: Option<String> = None;
    let mut builder = SchemeBuilder::default();

    let concept_items = match &root {
        YamlVal::Seq(items) => items.as_slice(),
        YamlVal::Map(entries) => {
            if let Some(YamlVal::Map(pmap)) = map_get(entries, &["prefixes"]) {
                for (k, _, v) in pmap {
                    if let Some(uri) = as_str(v) {
                        prefixes.insert(k.clone(), uri.trim().to_owned());
                    }
                }
            }
            if let Some(b) = map_get(entries, &["base_iri", "namespace_iri"]).and_then(as_str)
                && !b.trim().is_empty()
            {
                base_iri = Some(b.trim().to_owned());
            }
            if let Some(l) = map_get(entries, &["language", "lang"]).and_then(as_str)
                && !l.trim().is_empty()
            {
                doc_lang = Some(l.trim().to_owned());
            }
            if let Some(sid) = map_get(entries, &["iri", "IRI", "id", "name"]).and_then(as_str)
                && !sid.trim().is_empty()
            {
                let pfx = sid.split(':').next().unwrap_or("");
                let expanded = if has_iri_scheme(sid.trim()) || prefixes.contains_key(pfx) {
                    expand_ossie_iri(sid, &prefixes, base_iri.as_deref())
                } else {
                    sid.trim().to_owned()
                };
                builder.set_scheme_id_if_unset(&expanded);
            }
            match map_get(entries, &["ontology", "concepts", "entities"]) {
                Some(YamlVal::Seq(items)) => items.as_slice(),
                Some(YamlVal::Scalar(s)) if s.is_empty() => &[],
                None => &[],
                Some(_) => return yaml_err(1, "'ontology' or 'concepts' must be a YAML sequence"),
            }
        }
        YamlVal::Scalar(_) => return yaml_err(1, "expected YAML mapping or sequence at root"),
    };

    // Pass 1: resolve each concept's IRI and map local Ossie concept names to IRIs
    let mut resolved_iris = Vec::with_capacity(concept_items.len());
    let mut name_to_iri: HashMap<String, String> = HashMap::new();
    for (line, item) in concept_items {
        let YamlVal::Map(m) = item else {
            return yaml_err(*line, "each concept entry must be a YAML mapping");
        };
        let raw_iri = map_get(m, &["iri", "IRI"]).and_then(as_str).map(str::trim).unwrap_or("");
        if raw_iri.is_empty() {
            let label = map_get(m, &["name", "concept"]).and_then(as_str).unwrap_or("<unnamed>");
            return Err(SchemeError::InvalidIri {
                iri: label.to_owned(),
                detail: "Ossie concept entry is missing required 'iri' or 'IRI' field".into(),
            });
        }
        let iri = expand_ossie_iri(raw_iri, &prefixes, base_iri.as_deref());
        if let Some(local_name) = map_get(m, &["concept", "name"]).and_then(as_str).map(str::trim)
            && !local_name.is_empty()
        {
            name_to_iri.entry(local_name.to_owned()).or_insert_with(|| iri.clone());
        }
        resolved_iris.push(iri);
    }

    // Pass 2: populate labels, descriptions, and resolved relationships
    for ((_, item), iri) in concept_items.iter().zip(&resolved_iris) {
        let YamlVal::Map(m) = item else { unreachable!() };
        populate_ossie_concept(
            &mut builder,
            m,
            iri,
            doc_lang.as_deref(),
            &name_to_iri,
            &prefixes,
            base_iri.as_deref(),
        )?;
    }
    builder.finish(options)
}

fn populate_ossie_concept(
    builder: &mut SchemeBuilder,
    m: &[(String, usize, YamlVal)],
    iri: &str,
    doc_lang: Option<&str>,
    name_to_iri: &HashMap<String, String>,
    prefixes: &HashMap<String, String>,
    base_iri: Option<&str>,
) -> Result<(), SchemeError> {
    builder.declare_concept(iri, true, false)?;
    let item_lang =
        map_get(m, &["language", "lang"]).and_then(as_str).map(str::trim).filter(|s| !s.is_empty()).or(doc_lang);

    let explicit_pref = map_get(m, &["pref_label", "prefLabel", "label"]).map(collect_strings).unwrap_or_default();
    let name_vals = map_get(m, &["name", "concept"]).map(collect_strings).unwrap_or_default();
    if explicit_pref.is_empty() {
        for n in &name_vals {
            builder.add_literal_triple(iri, SKOS_PREF_LABEL, n, item_lang);
        }
    } else {
        for p in &explicit_pref {
            builder.add_literal_triple(iri, SKOS_PREF_LABEL, p, item_lang);
        }
        for n in &name_vals {
            builder.add_literal_triple(iri, SKOS_ALT_LABEL, n, item_lang);
        }
    }
    for (keys, pred) in [
        (&["aliases", "synonyms", "alt_labels", "altLabel"][..], SKOS_ALT_LABEL),
        (&["hidden_labels", "hiddenLabel"][..], SKOS_HIDDEN_LABEL),
        (&["description", "definition"][..], SKOS_DEFINITION),
    ] {
        if let Some(val) = map_get(m, keys) {
            for s in collect_strings(val) {
                builder.add_literal_triple(iri, pred, &s, item_lang);
            }
        }
    }

    let resolve_ref = |target: &str| -> Option<String> {
        let t = target.trim();
        if t.is_empty() {
            return None;
        }
        if let Some(mapped) = name_to_iri.get(t) {
            return Some(mapped.clone());
        }
        let exp = expand_ossie_iri(t, prefixes, base_iri);
        has_iri_scheme(&exp).then_some(exp)
    };

    for (keys, pred) in [
        (&["broader", "extends", "subClassOf"][..], SKOS_BROADER),
        (&["narrower"][..], SKOS_NARROWER),
        (&["related"][..], SKOS_RELATED),
    ] {
        if let Some(val) = map_get(m, keys) {
            for target in collect_strings(val) {
                if let Some(target_iri) = resolve_ref(&target) {
                    builder.add_iri_triple(iri, pred, &target_iri);
                }
            }
        }
    }
    if let Some(YamlVal::Seq(rels)) = map_get(m, &["relationships"]) {
        for (_, rel_item) in rels {
            if let YamlVal::Map(rm) = rel_item
                && let Some(roles_val) = map_get(rm, &["roles"])
            {
                for role_str in extract_ossie_roles(roles_val) {
                    if let Some(target_iri) = resolve_ref(&role_str) {
                        builder.add_iri_triple(iri, SKOS_RELATED, &target_iri);
                    }
                }
            }
        }
    }
    Ok(())
}

fn extract_ossie_roles(roles_val: &YamlVal) -> Vec<String> {
    let mut out = collect_strings(roles_val);
    if let YamlVal::Seq(items) = roles_val {
        for (_, item) in items {
            if let YamlVal::Map(m) = item
                && let Some(c) = map_get(m, &["concept", "target", "iri", "IRI"]).and_then(as_str)
            {
                out.push(c.to_owned());
            }
        }
    }
    out
}
