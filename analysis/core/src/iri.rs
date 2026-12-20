//! Dependency-free RFC 3987 absolute IRI and concept-scheme identifier
//! validation.
//!
//! Ontology concept IRIs in SKOS, OWL, and RDF 1.1 follow the RFC 3987 `IRI`
//! grammar (`scheme ":" ihier-part [ "?" iquery ] [ "#" ifragment ]`), which
//! permits `#` namespace fragments such as
//! `http://www.w3.org/2004/02/skos/core#Concept` while refusing relative IRI
//! references (`/concepts/1`, `Concept`, `#Concept`, `//example.org/x`),
//! whitespace, control characters, malformed `%HEXDIG HEXDIG` escapes, and
//! characters excluded from RFC 3987 `iunreserved` / `ucschar`.

use std::net::Ipv6Addr;
use std::str::FromStr;

/// Upper bound on a concept IRI or scheme identifier in UTF-8 bytes.
pub const MAX_CONCEPT_ID_BYTES: usize = 4096;

/// Validates that `iri` is a non-relative RFC 3987 IRI
/// (`scheme ":" ihier-part [ "?" iquery ] [ "#" ifragment ]`) with a
/// non-empty `ihier-part`.
pub fn check_absolute_iri(iri: &str) -> Result<(), String> {
    if iri.is_empty() {
        return Err("concept IRI must not be empty".into());
    }
    if iri.len() > MAX_CONCEPT_ID_BYTES {
        return Err(format!("concept IRI exceeds {MAX_CONCEPT_ID_BYTES} bytes"));
    }
    let Some((scheme, after_scheme)) = iri.split_once(':') else {
        return Err("concept IRI must be an absolute RFC 3987 IRI with a scheme".into());
    };
    check_iri_scheme(scheme)?;
    let (before_frag, fragment) = match after_scheme.split_once('#') {
        Some((head, frag)) => (head, Some(frag)),
        None => (after_scheme, None),
    };
    let (hier, query) = match before_frag.split_once('?') {
        Some((h, q)) => (h, Some(q)),
        None => (before_frag, None),
    };
    if hier.is_empty() {
        return Err("concept IRI has an empty hierarchical part after ':'".into());
    }
    check_ihier_part(scheme, hier)?;
    if let Some(q) = query {
        check_icars(q, Component::Query)?;
    }
    if let Some(f) = fragment {
        check_icars(f, Component::Fragment)?;
    }
    Ok(())
}

/// Validates a concept-scheme identifier (`scheme` field accompanying a label).
pub fn check_scheme_id(scheme: &str) -> Result<(), String> {
    if scheme.trim().is_empty() {
        return Err("concept scheme identifier must not be empty or blank".into());
    }
    if scheme.len() > MAX_CONCEPT_ID_BYTES {
        return Err(format!("concept scheme identifier exceeds {MAX_CONCEPT_ID_BYTES} bytes"));
    }
    if scheme.trim() != scheme {
        return Err("concept scheme identifier must not have leading or trailing whitespace".into());
    }
    if scheme.chars().any(char::is_control) {
        return Err("concept scheme identifier must not contain control characters".into());
    }
    Ok(())
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Component {
    Userinfo,
    RegName,
    Segment,
    Query,
    Fragment,
}

fn check_iri_scheme(scheme: &str) -> Result<(), String> {
    let mut bytes = scheme.bytes();
    let Some(first) = bytes.next() else {
        return Err("concept IRI scheme before ':' must not be empty".into());
    };
    if !first.is_ascii_alphabetic() {
        return Err("concept IRI scheme must start with an ASCII letter".into());
    }
    if !bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')) {
        return Err("concept IRI scheme contains an invalid character".into());
    }
    Ok(())
}

fn check_ihier_part(scheme: &str, hier: &str) -> Result<(), String> {
    let is_http = scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https");
    if let Some(rest) = hier.strip_prefix("//") {
        let (authority, path) = match rest.find('/') {
            Some(slash) => (&rest[..slash], &rest[slash..]),
            None => (rest, ""),
        };
        if authority.is_empty() && path.is_empty() {
            return Err("concept IRI has empty authority and empty path after '//'".into());
        }
        check_iauthority(authority, is_http)?;
        for seg in path.split('/').skip(1) {
            check_icars(seg, Component::Segment)?;
        }
        return Ok(());
    }
    if is_http {
        return Err("HTTP(S) concept IRI must include '//' authority".into());
    }
    if let Some(rest) = hier.strip_prefix('/') {
        for seg in rest.split('/') {
            check_icars(seg, Component::Segment)?;
        }
        return Ok(());
    }
    for seg in hier.split('/') {
        check_icars(seg, Component::Segment)?;
    }
    Ok(())
}

fn check_iauthority(authority: &str, require_host: bool) -> Result<(), String> {
    let host_port = match authority.split_once('@') {
        Some((userinfo, rest)) => {
            check_icars(userinfo, Component::Userinfo)?;
            rest
        }
        None => authority,
    };
    if let Some(after_open) = host_port.strip_prefix('[') {
        let Some((literal, after_close)) = after_open.split_once(']') else {
            return Err("concept IRI host has an unclosed '['".into());
        };
        check_ip_literal(literal)?;
        if let Some(port) = after_close.strip_prefix(':') {
            check_port(port)?;
        } else if !after_close.is_empty() {
            return Err("concept IRI host has trailing characters after ']'".into());
        }
        return Ok(());
    }
    let host = match host_port.rsplit_once(':') {
        Some((h, port)) => {
            check_port(port)?;
            h
        }
        None => host_port,
    };
    if require_host && host.is_empty() {
        return Err("HTTP(S) concept IRI host must not be empty".into());
    }
    check_icars(host, Component::RegName)
}

fn check_port(port: &str) -> Result<(), String> {
    if !port.bytes().all(|b| b.is_ascii_digit()) {
        return Err("concept IRI port must contain ASCII digits only".into());
    }
    Ok(())
}

fn check_ip_literal(literal: &str) -> Result<(), String> {
    if literal.is_empty() {
        return Err("concept IRI IP-literal must not be empty".into());
    }
    if let Some(rest) = literal.strip_prefix('v').or_else(|| literal.strip_prefix('V'))
        && let Some((ver, addr)) = rest.split_once('.')
    {
        if !ver.is_empty()
            && ver.bytes().all(|b| b.is_ascii_hexdigit())
            && !addr.is_empty()
            && addr.bytes().all(|b| is_unreserved_ascii(b) || is_sub_delim(b) || b == b':')
        {
            return Ok(());
        }
        return Err("concept IRI IPvFuture literal is malformed".into());
    }
    if literal.contains('%') || Ipv6Addr::from_str(literal).is_err() {
        return Err("concept IRI IPv6 literal is malformed".into());
    }
    Ok(())
}

fn check_icars(s: &str, component: Component) -> Result<(), String> {
    let bytes = s.as_bytes();
    let mut chars = s.char_indices();
    while let Some((at, ch)) = chars.next() {
        if ch == '%' {
            let ok = bytes.get(at + 1).is_some_and(u8::is_ascii_hexdigit)
                && bytes.get(at + 2).is_some_and(u8::is_ascii_hexdigit);
            if !ok {
                return Err("concept IRI has malformed percent-encoding".into());
            }
            let _ = chars.next();
            let _ = chars.next();
            continue;
        }
        if !allows_char(ch, component) {
            return Err(format!("concept IRI contains disallowed character U+{:04X}", ch as u32));
        }
    }
    Ok(())
}

fn allows_char(ch: char, component: Component) -> bool {
    if ch.is_ascii() {
        let b = ch as u8;
        if is_unreserved_ascii(b) || is_sub_delim(b) {
            return true;
        }
        return match component {
            Component::RegName => false,
            Component::Userinfo => b == b':',
            Component::Segment => matches!(b, b':' | b'@'),
            Component::Query | Component::Fragment => matches!(b, b':' | b'@' | b'/' | b'?'),
        };
    }
    is_ucschar(ch as u32) || (component == Component::Query && is_iprivate(ch as u32))
}

const fn is_unreserved_ascii(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~')
}

const fn is_sub_delim(b: u8) -> bool {
    matches!(b, b'!' | b'$' | b'&' | b'\'' | b'(' | b')' | b'*' | b'+' | b',' | b';' | b'=')
}

/// RFC 3987 Section 2.2 `ucschar`.
const fn is_ucschar(cp: u32) -> bool {
    matches!(
        cp,
        0x00A0..=0xD7FF
            | 0xF900..=0xFDCF
            | 0xFDF0..=0xFFEF
            | 0x10000..=0x1FFFD
            | 0x20000..=0x2FFFD
            | 0x30000..=0x3FFFD
            | 0x40000..=0x4FFFD
            | 0x50000..=0x5FFFD
            | 0x60000..=0x6FFFD
            | 0x70000..=0x7FFFD
            | 0x80000..=0x8FFFD
            | 0x90000..=0x9FFFD
            | 0xA0000..=0xAFFFD
            | 0xB0000..=0xBFFFD
            | 0xC0000..=0xCFFFD
            | 0xD0000..=0xDFFFD
            | 0xE1000..=0xEFFFD
    )
}

/// RFC 3987 Section 2.2 `iprivate` (permitted only in `iquery`).
const fn is_iprivate(cp: u32) -> bool {
    matches!(cp, 0xE000..=0xF8FF | 0xF0000..=0xFFFFD | 0x100000..=0x10FFFD)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_rfc3987_absolute_iris_and_ontology_fragments() {
        for valid in [
            "https://example.org/concepts/123",
            "http://www.w3.org/2004/02/skos/core#Concept",
            "http://example.org/onto#Concept",
            "http://purl.org/dc/terms/creator",
            "urn:isbn:0451450523",
            "urn:uuid:f81d4fae-7dec-11d0-a765-00a0c91e6bf6",
            "tag:example.org,2026:Pump",
            "did:web:example.org:onto:Sensor",
            "https://example.org/概念/1",
            "https://example.org/über/größe?lang=de#Konzept",
            "https://example.org/path%20ok/a%2Fb?q=%3D1#frag%231",
            "http://[::1]:8080/onto#Node",
            "http://[v1.fe80::a+en1]/onto",
            "file:///usr/share/ontologies/core.ttl#Thing",
            "example+custom-1.0:/concepts/42",
            "https://example.org/c?\u{E000}",
        ] {
            assert_eq!(check_absolute_iri(valid), Ok(()), "expected valid IRI: {valid:?}");
        }
    }

    #[test]
    fn refuses_relative_malformed_and_disallowed_character_iris() {
        for invalid in [
            "",
            "   ",
            " https://example.org/a",
            "https://example.org/a ",
            "/concepts/1",
            "//example.org/concepts/1",
            "#Concept",
            "?concept=1",
            "Concept",
            "skos/Concept",
            "1http://example.org/a",
            "+http://example.org/a",
            "ht_tp://example.org/a",
            "://example.org/a",
            "http:",
            "urn:",
            "http://",
            "https://",
            "https:///concepts/1",
            "https:/example.org/concepts/1",
            "http:Concept",
            "custom://",
            "http://exa mple.org/a",
            "https://example.org/a b",
            "https://example.org/a\nb",
            "https://example.org/a\0b",
            "https://example.org/a\u{007F}b",
            "https://example.org/a\u{0085}b",
            "https://example.org/<bad>",
            "https://example.org/\"bad\"",
            "https://example.org/{bad}",
            "https://example.org/a|b",
            "https://example.org/a\\b",
            "https://example.org/a^b",
            "https://example.org/a`b",
            "https://example.org/path[0]",
            "https://example.org/bad%2G",
            "https://example.org/bad%",
            "https://example.org/bad%2",
            "https://example.org:abc/concepts/1",
            "https://example.org/a#b#c",
            "https://example.org/[not-ipv6]/a",
            "https://example.org/[::1/a",
            "https://example.org/[::1]extra/a",
            "https://example.org/\u{FFFD}",
            "https://example.org/\u{FDD0}",
            "https://example.org/\u{FFFE}",
            "https://example.org/\u{E000}",
        ] {
            assert!(check_absolute_iri(invalid).is_err(), "expected invalid IRI refusal: {invalid:?}");
        }
    }

    #[test]
    fn validates_concept_scheme_identifiers() {
        for valid in ["sosa", "isa-95", "http://www.w3.org/ns/sosa/", "urn:example:scheme:v1"] {
            assert_eq!(check_scheme_id(valid), Ok(()), "{valid:?}");
        }
        for invalid in ["", "   ", " sosa", "sosa ", "sosa\n", "sosa\0", "sosa\u{0085}"] {
            assert!(check_scheme_id(invalid).is_err(), "{invalid:?}");
        }
    }
}
