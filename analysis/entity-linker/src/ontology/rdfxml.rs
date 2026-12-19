//! Striped W3C RDF/XML reader for SKOS concept schemes and OWL class ontologies,
//! built on `turbo-glossary`'s XML 1.0 + DOCTYPE + namespace pull parser.

use turbo_glossary::decode_utf8;
use turbo_glossary::xml::{Event, Start, Xml};

use super::build::{OWL_CLASS, RDF_NS, RDF_TYPE, RDFS_CLASS, SKOS_CONCEPT, SchemeBuilder, resolve_iri};
use super::{ConceptScheme, SchemeError, SchemeFormat, SchemeReadOptions};

const XML_NS: &str = "http://www.w3.org/XML/1998/namespace";
const MAX_XML_DEPTH: usize = 64;

#[derive(Clone, Default)]
struct ScopeCtx {
    base: Option<String>,
    lang: Option<String>,
}

struct RdfXmlReader<'a> {
    xml: Xml<'a>,
    next_blank: usize,
    builder: SchemeBuilder,
}

pub(super) fn read_rdfxml(bytes: &[u8], options: &SchemeReadOptions) -> Result<ConceptScheme, SchemeError> {
    let (text, base_offset) = decode_utf8(bytes).map_err(|e| SchemeError::ParseError {
        format: SchemeFormat::RdfXml,
        line: 1,
        detail: e.to_string(),
    })?;
    let mut reader = RdfXmlReader {
        xml: Xml::new(text, base_offset as usize, RDF_NS),
        next_blank: 0,
        builder: SchemeBuilder::default(),
    };
    let root_ctx = ScopeCtx { base: options.base_iri.clone(), lang: None };
    reader.parse_root(root_ctx)?;
    reader.builder.finish(options)
}

impl<'a> RdfXmlReader<'a> {
    fn next_event(&mut self) -> Result<Event<'a>, SchemeError> {
        self.xml.next_event().map_err(|e| SchemeError::ParseError {
            format: SchemeFormat::RdfXml,
            line: self.xml.line() as usize,
            detail: e.to_string(),
        })
    }

    fn err<T>(&self, line: u32, detail: impl Into<String>) -> Result<T, SchemeError> {
        Err(SchemeError::ParseError { format: SchemeFormat::RdfXml, line: line as usize, detail: detail.into() })
    }

    fn fresh_blank(&mut self) -> String {
        let id = format!("_:b{}", self.next_blank);
        self.next_blank += 1;
        id
    }

    fn child_ctx(parent: &ScopeCtx, start: &Start<'_>) -> ScopeCtx {
        let mut base = parent.base.clone();
        for attr in &start.attrs {
            if attr.ns.as_deref() == Some(XML_NS) && attr.local == "base" {
                base = Some(resolve_iri(parent.base.as_deref(), &attr.value));
            }
        }
        let lang = match &start.lang {
            Some(l) if l.trim().is_empty() => None,
            Some(l) => Some(l.trim().to_owned()),
            None => parent.lang.clone(),
        };
        ScopeCtx { base, lang }
    }

    fn expanded_iri(ns: Option<&str>, local: &str) -> Option<String> {
        let uri = ns.filter(|u| !u.is_empty())?;
        Some(format!("{uri}{local}"))
    }

    fn rdf_attr<'s>(start: &'s Start<'_>, local: &str) -> Option<&'s str> {
        start
            .attrs
            .iter()
            .find(|a| {
                a.local == local
                    && (a.ns.as_deref() == Some(RDF_NS) || (a.ns.is_none() && start.ns.as_deref() == Some(RDF_NS)))
            })
            .map(|a| a.value.as_str())
    }

    fn parse_root(&mut self, root_ctx: ScopeCtx) -> Result<(), SchemeError> {
        loop {
            match self.next_event()? {
                Event::Start(root) => {
                    let ctx = Self::child_ctx(&root_ctx, &root);
                    if root.ns.as_deref() == Some(RDF_NS) && root.local == "RDF" {
                        self.parse_rdf_children(&ctx)?;
                    } else {
                        let _ = self.parse_node_element(&root, &ctx, 1)?;
                    }
                }
                Event::Eof => return Ok(()),
                Event::End { .. } | Event::Text(_) => {}
            }
        }
    }

    fn parse_rdf_children(&mut self, ctx: &ScopeCtx) -> Result<(), SchemeError> {
        loop {
            match self.next_event()? {
                Event::End { .. } | Event::Eof => return Ok(()),
                Event::Start(node) => {
                    let node_ctx = Self::child_ctx(ctx, &node);
                    let _ = self.parse_node_element(&node, &node_ctx, 1)?;
                }
                Event::Text(_) => {}
            }
        }
    }

    fn parse_node_element(&mut self, start: &Start<'_>, ctx: &ScopeCtx, depth: usize) -> Result<String, SchemeError> {
        if depth > MAX_XML_DEPTH {
            return self.err(start.line, "RDF/XML nesting exceeds maximum depth");
        }
        let subject = if let Some(about) = Self::rdf_attr(start, "about") {
            resolve_iri(ctx.base.as_deref(), about)
        } else if let Some(id) = Self::rdf_attr(start, "ID") {
            resolve_iri(ctx.base.as_deref(), &format!("#{id}"))
        } else if let Some(node_id) = Self::rdf_attr(start, "nodeID") {
            format!("_:{node_id}")
        } else {
            self.fresh_blank()
        };

        let mut saw_skos = false;
        let mut saw_owl = false;

        if let Some(tag_iri) = Self::expanded_iri(start.ns.as_deref(), start.local)
            && !(start.ns.as_deref() == Some(RDF_NS) && start.local == "Description")
        {
            match tag_iri.as_str() {
                SKOS_CONCEPT => saw_skos = true,
                OWL_CLASS | RDFS_CLASS => saw_owl = true,
                _ => self.builder.add_iri_triple(&subject, RDF_TYPE, &tag_iri),
            }
        }

        // Abbreviated RDF/XML property attributes on the node element
        for attr in &start.attrs {
            if attr.ns.as_deref() == Some(XML_NS) || attr.ns.as_deref() == Some(RDF_NS) {
                continue;
            }
            if let Some(pred_iri) = Self::expanded_iri(attr.ns.as_deref(), attr.local) {
                self.builder.add_literal_triple(&subject, &pred_iri, &attr.value, ctx.lang.as_deref());
            }
        }

        loop {
            match self.next_event()? {
                Event::End { .. } => break,
                Event::Start(prop) => {
                    let prop_ctx = Self::child_ctx(ctx, &prop);
                    self.parse_property_element(&subject, &prop, &prop_ctx, depth + 1, &mut saw_skos, &mut saw_owl)?;
                }
                Event::Text(_) => {}
                Event::Eof => return self.err(start.line, "unexpected EOF inside RDF/XML node element"),
            }
        }

        if (saw_skos || saw_owl) && (!subject.starts_with("_:") || saw_skos) {
            self.builder.declare_concept(&subject, saw_skos, saw_owl)?;
        }
        Ok(subject)
    }

    fn parse_property_element(
        &mut self,
        subject: &str,
        prop: &Start<'_>,
        ctx: &ScopeCtx,
        depth: usize,
        saw_skos: &mut bool,
        saw_owl: &mut bool,
    ) -> Result<(), SchemeError> {
        if depth > MAX_XML_DEPTH {
            return self.err(prop.line, "RDF/XML nesting exceeds maximum depth");
        }
        let Some(pred_iri) = Self::expanded_iri(prop.ns.as_deref(), prop.local) else {
            self.skip_subtree()?;
            return Ok(());
        };

        if let Some(res) = Self::rdf_attr(prop, "resource") {
            let obj_iri = resolve_iri(ctx.base.as_deref(), res);
            self.record_iri_object(subject, &pred_iri, &obj_iri, saw_skos, saw_owl);
            self.skip_subtree()?;
            return Ok(());
        }
        if Self::rdf_attr(prop, "nodeID").is_some() {
            self.skip_subtree()?;
            return Ok(());
        }

        let parse_type = Self::rdf_attr(prop, "parseType");
        if parse_type == Some("Resource") {
            let bnode = self.fresh_blank();
            let mut b_skos = false;
            let mut b_owl = false;
            loop {
                match self.next_event()? {
                    Event::End { .. } => break,
                    Event::Start(inner_prop) => {
                        let inner_ctx = Self::child_ctx(ctx, &inner_prop);
                        self.parse_property_element(
                            &bnode,
                            &inner_prop,
                            &inner_ctx,
                            depth + 1,
                            &mut b_skos,
                            &mut b_owl,
                        )?;
                    }
                    Event::Text(_) => {}
                    Event::Eof => return self.err(prop.line, "unexpected EOF in rdf:parseType='Resource'"),
                }
            }
            return Ok(());
        }
        if parse_type.is_some() {
            self.skip_subtree()?;
            return Ok(());
        }

        let mut text = String::new();
        let mut saw_child_node = false;
        loop {
            match self.next_event()? {
                Event::End { .. } => break,
                Event::Start(child_node) => {
                    saw_child_node = true;
                    let child_ctx = Self::child_ctx(ctx, &child_node);
                    let child_subj = self.parse_node_element(&child_node, &child_ctx, depth + 1)?;
                    self.record_iri_object(subject, &pred_iri, &child_subj, saw_skos, saw_owl);
                }
                Event::Text(t) if !saw_child_node => text.push_str(&t),
                Event::Text(_) => {}
                Event::Eof => return self.err(prop.line, "unexpected EOF inside RDF/XML property element"),
            }
        }
        if !saw_child_node {
            self.builder.add_literal_triple(subject, &pred_iri, &text, ctx.lang.as_deref());
        }
        Ok(())
    }

    fn record_iri_object(
        &mut self,
        subject: &str,
        predicate: &str,
        object: &str,
        saw_skos: &mut bool,
        saw_owl: &mut bool,
    ) {
        if predicate == RDF_TYPE {
            match object {
                SKOS_CONCEPT => *saw_skos = true,
                OWL_CLASS | RDFS_CLASS => *saw_owl = true,
                _ => self.builder.add_iri_triple(subject, predicate, object),
            }
        } else {
            self.builder.add_iri_triple(subject, predicate, object);
        }
    }

    fn skip_subtree(&mut self) -> Result<(), SchemeError> {
        let mut depth = 1usize;
        while depth > 0 {
            match self.next_event()? {
                Event::Start(_) => depth += 1,
                Event::End { .. } => depth -= 1,
                Event::Text(_) => {}
                Event::Eof => return self.err(self.xml.line(), "unexpected EOF while skipping XML element"),
            }
        }
        Ok(())
    }
}
