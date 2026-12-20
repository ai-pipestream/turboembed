//! IRI reference resolution (RFC 3987 section 6.5, RFC 3986 section 5.2).
//! Operate only on ASCII delimiters; do not decode escapes or fold Unicode.
use super::build::has_iri_scheme;

struct Reference<'a> {
    scheme: Option<&'a str>,
    authority: Option<&'a str>,
    path: &'a str,
    query: Option<&'a str>,
    fragment: Option<&'a str>,
}

impl<'a> Reference<'a> {
    fn split(raw: &'a str) -> Self {
        let (rest, fragment) = raw.split_once('#').map_or((raw, None), |(s, f)| (s, Some(f)));
        let (hier, query) = rest.split_once('?').map_or((rest, None), |(s, q)| (s, Some(q)));
        let (scheme, hier) = if has_iri_scheme(hier) {
            let (s, rest) = hier.split_once(':').expect("scheme has a colon");
            (Some(s), rest)
        } else {
            (None, hier)
        };
        let (authority, path) = if let Some(after) = hier.strip_prefix("//") {
            let (a, p) = after.split_at(after.find('/').unwrap_or(after.len()));
            (Some(a), p)
        } else {
            (None, hier)
        };
        Self { scheme, authority, path, query, fragment }
    }
}

/// RFC 3986 section 5.2.4. Keep empty segments and never operate on the query or fragment.
fn remove_dot_segments(mut input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    while !input.is_empty() {
        if let Some(rest) = input.strip_prefix("../").or_else(|| input.strip_prefix("./")) {
            input = rest;
        } else if input.starts_with("/./") {
            input = &input[2..];
        } else if input == "/." {
            input = "/";
        } else if input == "/.." || input.starts_with("/../") {
            input = if input.len() == 3 { "/" } else { &input[3..] };
            out.truncate(out.rfind('/').unwrap_or(0));
        } else if matches!(input, "." | "..") {
            break;
        } else {
            let skip = usize::from(input.starts_with('/'));
            let end = input[skip..].find('/').map_or(input.len(), |i| skip + i);
            out.push_str(&input[..end]);
            input = &input[end..];
        }
    }
    out
}

pub(super) fn resolve_iri(base: Option<&str>, raw: &str) -> String {
    let Some(base) = base.filter(|s| !s.is_empty()) else {
        return raw.to_owned();
    };
    let b = Reference::split(base);
    let r = Reference::split(raw);
    let scheme = r.scheme.or(b.scheme);
    let authority = if r.scheme.is_some() { r.authority } else { r.authority.or(b.authority) };
    let (path, query) = if r.scheme.is_some() || r.authority.is_some() || r.path.starts_with('/') {
        (remove_dot_segments(r.path), r.query)
    } else if r.path.is_empty() {
        (b.path.to_owned(), r.query.or(b.query))
    } else {
        let dir = if b.authority.is_some() && b.path.is_empty() {
            "/"
        } else {
            b.path.rfind('/').map_or("", |i| &b.path[..=i])
        };
        (remove_dot_segments(&format!("{dir}{}", r.path)), r.query)
    };
    let mut out = String::with_capacity(base.len() + raw.len());
    for (component, prefix, suffix) in [
        (scheme, "", ":"),
        (authority, "//", ""),
        (Some(path.as_str()), "", ""),
        (query, "?", ""),
        (r.fragment, "#", ""),
    ] {
        if let Some(value) = component {
            out.push_str(prefix);
            out.push_str(value);
            out.push_str(suffix);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::resolve_iri;

    #[test]
    fn rfc3986_section_5_4() {
        let base = Some("http://a/b/c/d;p?q");
        for (r, expected) in [
            ("g:h", "g:h"),
            ("g", "http://a/b/c/g"),
            ("./g", "http://a/b/c/g"),
            ("g/", "http://a/b/c/g/"),
            ("/g", "http://a/g"),
            ("//g", "http://g"),
            ("?y", "http://a/b/c/d;p?y"),
            ("g?y", "http://a/b/c/g?y"),
            ("#s", "http://a/b/c/d;p?q#s"),
            ("g#s", "http://a/b/c/g#s"),
            ("g?y#s", "http://a/b/c/g?y#s"),
            (";x", "http://a/b/c/;x"),
            ("g;x", "http://a/b/c/g;x"),
            ("g;x?y#s", "http://a/b/c/g;x?y#s"),
            ("", "http://a/b/c/d;p?q"),
            (".", "http://a/b/c/"),
            ("./", "http://a/b/c/"),
            ("..", "http://a/b/"),
            ("../", "http://a/b/"),
            ("../g", "http://a/b/g"),
            ("../..", "http://a/"),
            ("../../", "http://a/"),
            ("../../g", "http://a/g"),
            ("../../../g", "http://a/g"),
            ("../../../../g", "http://a/g"),
            ("/./g", "http://a/g"),
            ("/../g", "http://a/g"),
            ("g.", "http://a/b/c/g."),
            (".g", "http://a/b/c/.g"),
            ("g..", "http://a/b/c/g.."),
            ("..g", "http://a/b/c/..g"),
            ("./../g", "http://a/b/g"),
            ("./g/.", "http://a/b/c/g/"),
            ("g/./h", "http://a/b/c/g/h"),
            ("g/../h", "http://a/b/c/h"),
            ("g;x=1/./y", "http://a/b/c/g;x=1/y"),
            ("g;x=1/../y", "http://a/b/c/y"),
            ("g?y/./x", "http://a/b/c/g?y/./x"),
            ("g?y/../x", "http://a/b/c/g?y/../x"),
            ("g#s/./x", "http://a/b/c/g#s/./x"),
            ("g#s/../x", "http://a/b/c/g#s/../x"),
            ("http:g", "http:g"),
        ] {
            assert_eq!(resolve_iri(base, r), expected, "{r}");
        }
    }
}
