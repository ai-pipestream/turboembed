//! Shared validation, IRI resolution, language filtering, and symmetric
//! relation graph construction for SKOS, OWL, and Apache Ossie schemes.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::{Concept, ConceptScheme, LocalizedText, SchemeError, SchemeReadOptions};

pub(super) const RDF_NS: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";

pub(super) const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
pub(super) const RDFS_CLASS: &str = "http://www.w3.org/2000/01/rdf-schema#Class";
pub(super) const RDFS_LABEL: &str = "http://www.w3.org/2000/01/rdf-schema#label";
pub(super) const RDFS_COMMENT: &str = "http://www.w3.org/2000/01/rdf-schema#comment";
pub(super) const RDFS_SUBCLASS_OF: &str = "http://www.w3.org/2000/01/rdf-schema#subClassOf";
pub(super) const OWL_ONTOLOGY: &str = "http://www.w3.org/2002/07/owl#Ontology";
pub(super) const OWL_CLASS: &str = "http://www.w3.org/2002/07/owl#Class";
pub(super) const OWL_THING: &str = "http://www.w3.org/2002/07/owl#Thing";
pub(super) const OWL_NOTHING: &str = "http://www.w3.org/2002/07/owl#Nothing";
pub(super) const SKOS_CONCEPT_SCHEME: &str = "http://www.w3.org/2004/02/skos/core#ConceptScheme";
pub(super) const SKOS_CONCEPT: &str = "http://www.w3.org/2004/02/skos/core#Concept";
pub(super) const SKOS_IN_SCHEME: &str = "http://www.w3.org/2004/02/skos/core#inScheme";
pub(super) const SKOS_PREF_LABEL: &str = "http://www.w3.org/2004/02/skos/core#prefLabel";
pub(super) const SKOS_ALT_LABEL: &str = "http://www.w3.org/2004/02/skos/core#altLabel";
pub(super) const SKOS_HIDDEN_LABEL: &str = "http://www.w3.org/2004/02/skos/core#hiddenLabel";
pub(super) const SKOS_DEFINITION: &str = "http://www.w3.org/2004/02/skos/core#definition";
pub(super) const SKOS_BROADER: &str = "http://www.w3.org/2004/02/skos/core#broader";
pub(super) const SKOS_NARROWER: &str = "http://www.w3.org/2004/02/skos/core#narrower";
pub(super) const SKOS_RELATED: &str = "http://www.w3.org/2004/02/skos/core#related";

/// Checks that `iri` is a syntactically valid RFC 3987 absolute IRI.
pub(super) fn validate_absolute_iri(iri: &str) -> Result<(), SchemeError> {
    let trimmed = iri.trim();
    if trimmed.is_empty() || trimmed != iri {
        return Err(SchemeError::InvalidIri {
            iri: iri.to_owned(),
            detail: "IRI must be non-empty without surrounding whitespace".into(),
        });
    }
    if iri.starts_with("_:") {
        return Err(SchemeError::InvalidIri {
            iri: iri.to_owned(),
            detail: "blank node identifier is not an absolute IRI".into(),
        });
    }
    let Some((scheme, rest)) = iri.split_once(':') else {
        return Err(SchemeError::InvalidIri {
            iri: iri.to_owned(),
            detail: "missing IRI scheme (expected '<scheme>:...')".into(),
        });
    };
    let mut sch = scheme.chars();
    let valid_scheme = sch.next().is_some_and(|c| c.is_ascii_alphabetic())
        && sch.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'));
    if !valid_scheme || rest.is_empty() {
        return Err(SchemeError::InvalidIri {
            iri: iri.to_owned(),
            detail: "malformed IRI scheme or empty scheme-specific part".into(),
        });
    }
    if let Some(bad) = iri.chars().find(|&c| {
        c.is_whitespace() || c.is_control() || matches!(c, '<' | '>' | '"' | '{' | '}' | '|' | '\\' | '^' | '`')
    }) {
        return Err(SchemeError::InvalidIri {
            iri: iri.to_owned(),
            detail: format!("disallowed character U+{:04X}", bad as u32),
        });
    }
    Ok(())
}

/// Checks whether `raw` begins with a valid RFC 3987 scheme before any `/`, `?`, or `#`.
pub(super) fn has_iri_scheme(raw: &str) -> bool {
    let Some(colon) = raw.find(':') else {
        return false;
    };
    if raw[..colon].contains(['/', '?', '#']) {
        return false;
    }
    let mut chars = raw[..colon].chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic())
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
}

/// Resolves a possibly relative IRI reference against an optional `base` IRI.
pub(super) fn resolve_iri(base: Option<&str>, raw: &str) -> String {
    if has_iri_scheme(raw) {
        return raw.to_owned();
    }
    let Some(base) = base.filter(|b| !b.is_empty()) else {
        return raw.to_owned();
    };
    let base_no_frag = base.split('#').next().unwrap_or(base);
    if raw.is_empty() {
        return base_no_frag.to_owned();
    }
    if raw.starts_with('#') {
        return format!("{base_no_frag}{raw}");
    }
    if raw.starts_with('/')
        && let Some(scheme_end) = base_no_frag.find("://")
    {
        let after_scheme = &base_no_frag[scheme_end + 3..];
        let authority_end = after_scheme.find('/').map_or(base_no_frag.len(), |i| scheme_end + 3 + i);
        return format!("{}{raw}", &base_no_frag[..authority_end]);
    }
    if let Some(slash) = base_no_frag.rfind('/') {
        format!("{}{raw}", &base_no_frag[..=slash])
    } else {
        format!("{base_no_frag}/{raw}")
    }
}

/// Returns the priority rank (`0..requested.len()`) of `lang` against `requested`,
/// or `Some(0)` when `requested` is empty.
pub(super) fn lang_rank(requested: &[String], lang: Option<&str>) -> Option<usize> {
    if requested.is_empty() {
        return Some(0);
    }
    let tag = lang?.trim();
    if tag.is_empty() {
        return None;
    }
    let tag_low = tag.to_ascii_lowercase();
    requested.iter().position(|req| {
        let r = req.trim().to_ascii_lowercase();
        tag_low == r || tag_low.strip_prefix(r.as_str()).is_some_and(|rest| rest.starts_with('-'))
    })
}

fn validate_requested_languages(languages: &[String]) -> Result<(), SchemeError> {
    if languages.iter().any(|l| l.trim().is_empty()) {
        return Err(SchemeError::BlankLanguageTag);
    }
    Ok(())
}

fn push_unique_localized(dst: &mut Vec<LocalizedText>, text: &str, lang: Option<&str>) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }
    let norm_lang = lang.map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned);
    if !dst.iter().any(|e| {
        e.text == trimmed
            && e.lang.as_deref().map(str::to_ascii_lowercase) == norm_lang.as_deref().map(str::to_ascii_lowercase)
    }) {
        dst.push(LocalizedText { text: trimmed.to_owned(), lang: norm_lang });
    }
}

fn filter_and_order_localized(items: &[LocalizedText], requested: &[String]) -> Vec<LocalizedText> {
    let mut ranked: Vec<(usize, usize, LocalizedText)> = items
        .iter()
        .enumerate()
        .filter_map(|(ord, item)| lang_rank(requested, item.lang.as_deref()).map(|r| (r, ord, item.clone())))
        .collect();
    ranked.sort_by_key(|(r, ord, _)| (*r, *ord));
    ranked.into_iter().map(|(_, _, item)| item).collect()
}

#[derive(Default)]
struct RawNode {
    is_skos_concept: bool,
    is_owl_class: bool,
    skos_pref: Vec<LocalizedText>,
    rdfs_labels: Vec<LocalizedText>,
    alt_labels: Vec<LocalizedText>,
    hidden_labels: Vec<LocalizedText>,
    skos_defs: Vec<LocalizedText>,
    rdfs_comments: Vec<LocalizedText>,
    broader: Vec<String>,
    narrower: Vec<String>,
    related: Vec<String>,
}

/// Shared graph accumulator used by the Turtle, RDF/XML, and Ossie YAML readers.
#[derive(Default)]
pub(super) struct SchemeBuilder {
    scheme_iri: Option<String>,
    next_blank: usize,
    order: Vec<String>,
    nodes: HashMap<String, RawNode>,
    declared_blocks: HashSet<String>,
}

impl SchemeBuilder {
    pub(super) fn fresh_blank(&mut self) -> String {
        let id = format!("_:b{}", self.next_blank);
        self.next_blank += 1;
        id
    }

    pub(super) fn set_scheme_id_if_unset(&mut self, id: &str) {
        let trimmed = id.trim();
        if self.scheme_iri.is_none() && !trimmed.is_empty() && !trimmed.starts_with("_:") {
            self.scheme_iri = Some(trimmed.to_owned());
        }
    }

    fn node_mut(&mut self, subject: &str) -> &mut RawNode {
        if !self.nodes.contains_key(subject) {
            self.order.push(subject.to_owned());
            self.nodes.insert(subject.to_owned(), RawNode::default());
        }
        self.nodes.get_mut(subject).expect("just inserted")
    }

    /// Records one concept/class declaration block for `iri`, refusing non-absolute
    /// IRIs and duplicate declarations of the same concept IRI.
    pub(super) fn declare_concept(&mut self, iri: &str, is_skos: bool, is_owl: bool) -> Result<(), SchemeError> {
        validate_absolute_iri(iri)?;
        if !self.declared_blocks.insert(iri.to_owned()) {
            return Err(SchemeError::DuplicateConceptIri { iri: iri.to_owned() });
        }
        let n = self.node_mut(iri);
        n.is_skos_concept |= is_skos;
        n.is_owl_class |= is_owl;
        Ok(())
    }

    pub(super) fn add_iri_triple(&mut self, subject: &str, predicate: &str, object: &str) {
        if subject.starts_with("_:") || object.starts_with("_:") || object.trim().is_empty() {
            return;
        }
        match predicate {
            RDF_TYPE => match object {
                SKOS_CONCEPT_SCHEME | OWL_ONTOLOGY => self.set_scheme_id_if_unset(subject),
                _ => {}
            },
            SKOS_IN_SCHEME => self.set_scheme_id_if_unset(object),
            SKOS_BROADER | RDFS_SUBCLASS_OF => {
                let n = self.node_mut(subject);
                if !n.broader.iter().any(|x| x == object) {
                    n.broader.push(object.to_owned());
                }
            }
            SKOS_NARROWER => {
                let n = self.node_mut(subject);
                if !n.narrower.iter().any(|x| x == object) {
                    n.narrower.push(object.to_owned());
                }
            }
            SKOS_RELATED => {
                let n = self.node_mut(subject);
                if !n.related.iter().any(|x| x == object) {
                    n.related.push(object.to_owned());
                }
            }
            _ => {}
        }
    }

    pub(super) fn add_literal_triple(&mut self, subject: &str, predicate: &str, text: &str, lang: Option<&str>) {
        if subject.starts_with("_:") {
            return;
        }
        match predicate {
            SKOS_PREF_LABEL => push_unique_localized(&mut self.node_mut(subject).skos_pref, text, lang),
            RDFS_LABEL => push_unique_localized(&mut self.node_mut(subject).rdfs_labels, text, lang),
            SKOS_ALT_LABEL => push_unique_localized(&mut self.node_mut(subject).alt_labels, text, lang),
            SKOS_HIDDEN_LABEL => push_unique_localized(&mut self.node_mut(subject).hidden_labels, text, lang),
            SKOS_DEFINITION => push_unique_localized(&mut self.node_mut(subject).skos_defs, text, lang),
            RDFS_COMMENT => push_unique_localized(&mut self.node_mut(subject).rdfs_comments, text, lang),
            _ => {}
        }
    }

    pub(super) fn finish(mut self, options: &SchemeReadOptions) -> Result<ConceptScheme, SchemeError> {
        validate_requested_languages(&options.languages)?;
        let scheme_id = options
            .scheme_id
            .as_deref()
            .or(self.scheme_iri.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(SchemeError::BlankSchemeId)?
            .to_owned();

        let mut concepts = Vec::new();
        for iri in &self.order {
            let Some(raw) = self.nodes.remove(iri) else { continue };
            if !raw.is_skos_concept && !raw.is_owl_class {
                continue;
            }
            if raw.is_owl_class
                && !raw.is_skos_concept
                && (iri == OWL_THING || iri == OWL_NOTHING)
                && raw.skos_pref.is_empty()
                && raw.rdfs_labels.is_empty()
            {
                continue;
            }
            validate_absolute_iri(iri)?;

            let mut raw_prefs = raw.skos_pref;
            let mut raw_alts = raw.alt_labels;
            if raw.is_owl_class {
                if raw_prefs.is_empty() {
                    raw_prefs = raw.rdfs_labels;
                } else {
                    for l in raw.rdfs_labels {
                        push_unique_localized(&mut raw_alts, &l.text, l.lang.as_deref());
                    }
                }
            }
            if raw_prefs.is_empty() {
                return Err(SchemeError::MissingLabel { iri: iri.clone() });
            }

            let pref_labels = filter_and_order_localized(&raw_prefs, &options.languages);
            if pref_labels.is_empty() {
                let avail: BTreeSet<String> =
                    raw_prefs.iter().map(|l| l.lang.clone().unwrap_or_else(|| "<untagged>".into())).collect();
                return Err(SchemeError::NoLabelInRequestedLanguages {
                    iri: iri.clone(),
                    requested: options.languages.clone(),
                    available: avail.into_iter().collect(),
                });
            }

            let alt_labels = filter_and_order_localized(&raw_alts, &options.languages);
            let hidden_labels = filter_and_order_localized(&raw.hidden_labels, &options.languages);
            let mut definitions = filter_and_order_localized(&raw.skos_defs, &options.languages);
            if definitions.is_empty() && raw.is_owl_class {
                definitions = filter_and_order_localized(&raw.rdfs_comments, &options.languages);
            }

            let clean_links = |links: Vec<String>| -> Result<Vec<String>, SchemeError> {
                let mut out = Vec::new();
                for target in links {
                    if target == *iri {
                        continue;
                    }
                    validate_absolute_iri(&target)?;
                    if !out.contains(&target) {
                        out.push(target);
                    }
                }
                Ok(out)
            };

            concepts.push(Concept {
                iri: iri.clone(),
                pref_labels,
                alt_labels,
                hidden_labels,
                definitions,
                broader: clean_links(raw.broader)?,
                narrower: clean_links(raw.narrower)?,
                related: clean_links(raw.related)?,
            });
        }

        if concepts.is_empty() {
            return Err(SchemeError::EmptyScheme { scheme_id });
        }
        symmetrize_in_scheme(&mut concepts);
        Ok(ConceptScheme { scheme_id, concepts })
    }
}

/// Symmetrizes `broader`/`narrower` inverses and `related` links among concepts in `concepts`.
pub(super) fn symmetrize_in_scheme(concepts: &mut [Concept]) {
    let index_by_iri: HashMap<String, usize> = concepts.iter().enumerate().map(|(i, c)| (c.iri.clone(), i)).collect();
    let mut add_broader: Vec<(usize, String)> = Vec::new();
    let mut add_narrower: Vec<(usize, String)> = Vec::new();
    let mut add_related: Vec<(usize, String)> = Vec::new();

    for c in concepts.iter() {
        for b in &c.broader {
            if let Some(&b_idx) = index_by_iri.get(b) {
                add_narrower.push((b_idx, c.iri.clone()));
            }
        }
        for n in &c.narrower {
            if let Some(&n_idx) = index_by_iri.get(n) {
                add_broader.push((n_idx, c.iri.clone()));
            }
        }
        for r in &c.related {
            if let Some(&r_idx) = index_by_iri.get(r) {
                add_related.push((r_idx, c.iri.clone()));
            }
        }
    }
    for (idx, iri) in add_broader {
        if concepts[idx].iri != iri && !concepts[idx].broader.contains(&iri) {
            concepts[idx].broader.push(iri);
        }
    }
    for (idx, iri) in add_narrower {
        if concepts[idx].iri != iri && !concepts[idx].narrower.contains(&iri) {
            concepts[idx].narrower.push(iri);
        }
    }
    for (idx, iri) in add_related {
        if concepts[idx].iri != iri && !concepts[idx].related.contains(&iri) {
            concepts[idx].related.push(iri);
        }
    }
}

/// Validates a `ConceptScheme::new(scheme_id, concepts)` call built directly in Rust code.
pub(super) fn validate_direct_scheme(
    scheme_id: String,
    mut concepts: Vec<Concept>,
) -> Result<ConceptScheme, SchemeError> {
    let scheme_id = scheme_id.trim().to_owned();
    if scheme_id.is_empty() {
        return Err(SchemeError::BlankSchemeId);
    }
    if concepts.is_empty() {
        return Err(SchemeError::EmptyScheme { scheme_id });
    }
    let mut seen = HashSet::with_capacity(concepts.len());
    for c in &mut concepts {
        validate_absolute_iri(&c.iri)?;
        if !seen.insert(c.iri.clone()) {
            return Err(SchemeError::DuplicateConceptIri { iri: c.iri.clone() });
        }
        c.pref_labels.retain_mut(|l| {
            let t = l.text.trim();
            if t.is_empty() {
                false
            } else {
                l.text = t.to_owned();
                true
            }
        });
        if c.pref_labels.is_empty() {
            return Err(SchemeError::MissingLabel { iri: c.iri.clone() });
        }
        for target in c.broader.iter().chain(&c.narrower).chain(&c.related) {
            validate_absolute_iri(target)?;
        }
    }
    symmetrize_in_scheme(&mut concepts);
    Ok(ConceptScheme { scheme_id, concepts })
}
