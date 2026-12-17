//! Who may call through the demo, checked before the allowlist: the name
//! a loopback listener is called under, the page's origin, and a bearer
//! token when one is set.
//!
//! A listener on a loopback address answers only under a loopback name
//! (`named`). The origin check below compares the `Origin` with the
//! request's own `Host`, so without it a page whose host name was
//! re-pointed at 127.0.0.1 after it loaded (DNS rebinding) would pass as
//! the demo's own page: its browser sends that name in both headers.
//!
//! The page is served from the demo's own origin, so by default no other
//! origin is let in: a call whose `Origin` is not the demo's own is
//! refused, and no CORS header is ever sent. Origins named with
//! `--cors-origin` are let in and granted CORS; there is no wildcard.

use axum::http::uri::Authority;
use axum::http::{HeaderMap, HeaderValue, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use tonic::Code;

/// What a request under another name is told. It repeats nothing the
/// caller sent.
const NOT_NAMED: &str = "this listener is on a loopback address and answers only under localhost or a loopback \
                         address: the Host header names another host\n";

/// The request headers a page may send on a call.
const ALLOW_HEADERS: &str = "content-type, connect-protocol-version, connect-timeout-ms, authorization";
/// The response headers a page may read: the server's error metadata
/// (`turbo-licence` names each licence a refused load still needs, which
/// the Load form asks the person to accept), and an upload's status
/// (upload.rs).
const EXPOSE_HEADERS: &str = "turbo-code, turbo-field, turbo-licence, grpc-status, grpc-message";

/// Whether `token` can travel in a header: one or more visible ASCII
/// characters.
pub fn check_token(token: &str) -> Result<(), String> {
    if token.is_empty() || !token.bytes().all(|b| b.is_ascii_graphic()) {
        return Err("the token must be one or more visible ASCII characters".into());
    }
    Ok(())
}

#[derive(Debug, Default)]
pub(crate) struct Gate {
    token: Option<String>,
    origins: Vec<String>,
    secure: bool,
    /// The listener is on a loopback address.
    loopback: bool,
}

impl Gate {
    pub(crate) fn new(token: Option<String>, origins: &[String], secure: bool) -> Result<Gate, String> {
        if let Some(t) = &token {
            check_token(t)?;
        }
        let origins = origins.iter().map(|o| origin(o)).collect::<Result<_, _>>()?;
        Ok(Gate { token, origins, secure, loopback: false })
    }

    /// The gate of a listener bound to a loopback address, which holds
    /// every request to a loopback name.
    pub(crate) fn on_loopback(mut self, loopback: bool) -> Gate {
        self.loopback = loopback;
        self
    }

    /// The refusal of a request that reached a loopback listener under a
    /// name that is not loopback's, if this is one: checked before the
    /// page, the bridge, the uploads and a preflight. The port is not
    /// compared: a tunnel to the listener is opened under another one,
    /// and a re-pointed name is refused under any.
    pub(crate) fn named(&self, uri: &Uri, headers: &HeaderMap) -> Option<Response> {
        if !self.loopback {
            return None;
        }
        let mut hosts = headers.get_all(header::HOST).iter();
        let host = match (hosts.next(), hosts.next()) {
            (Some(h), None) => h.to_str().ok().is_some_and(loopback_name),
            _ => false,
        };
        // A request line with a full URL names the host a second time.
        if host && uri.authority().is_none_or(|a| loopback_name(a.as_str())) {
            return None;
        }
        Some((StatusCode::FORBIDDEN, [(header::CONTENT_TYPE, "text/plain; charset=utf-8")], NOT_NAMED).into_response())
    }

    /// Why a call is refused, if it is.
    pub(crate) fn check(&self, headers: &HeaderMap) -> Result<(), (Code, String)> {
        if let Some(o) = headers.get(header::ORIGIN) {
            let o = o.to_str().unwrap_or("");
            if !self.listed(o) && !same_origin(o, headers, self.secure) {
                return Err((Code::PermissionDenied, format!("origin {o} is not allowed")));
            }
        }
        let Some(token) = &self.token else { return Ok(()) };
        let given = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(bearer);
        match given {
            Some(g) if same(g.as_bytes(), token.as_bytes()) => Ok(()),
            Some(_) => Err((Code::Unauthenticated, "the bearer token is wrong".into())),
            None => Err((Code::Unauthenticated, "a bearer token is required".into())),
        }
    }

    /// The CORS headers for a call from a listed origin.
    pub(crate) fn grant(&self, origin: Option<&HeaderValue>, reply: &mut HeaderMap) {
        if self.origins.is_empty() {
            return;
        }
        reply.append(header::VARY, HeaderValue::from_static("origin"));
        if let Some(o) = origin
            && self.listed(o.to_str().unwrap_or(""))
        {
            reply.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, o.clone());
            reply.insert(header::ACCESS_CONTROL_EXPOSE_HEADERS, HeaderValue::from_static(EXPOSE_HEADERS));
        }
    }

    /// The answer to a CORS preflight: a grant for a POST, or a PUT
    /// upload, from a listed origin, else 403 with no CORS headers.
    pub(crate) fn preflight(&self, headers: &HeaderMap) -> Response {
        let method = headers.get(header::ACCESS_CONTROL_REQUEST_METHOD).map(|m| m.as_bytes());
        if !matches!(method, Some(b"POST" | b"PUT")) {
            return StatusCode::FORBIDDEN.into_response();
        }
        let mut reply = HeaderMap::new();
        self.grant(headers.get(header::ORIGIN), &mut reply);
        if !reply.contains_key(header::ACCESS_CONTROL_ALLOW_ORIGIN) {
            return (StatusCode::FORBIDDEN, reply).into_response();
        }
        reply.insert(header::ACCESS_CONTROL_ALLOW_METHODS, HeaderValue::from_static("POST, PUT"));
        reply.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, HeaderValue::from_static(ALLOW_HEADERS));
        reply.insert(header::ACCESS_CONTROL_MAX_AGE, HeaderValue::from_static("600"));
        (StatusCode::NO_CONTENT, reply).into_response()
    }

    fn listed(&self, origin: &str) -> bool {
        canonical(origin).is_some_and(|value| self.origins.contains(&value))
    }
}

/// An origin as `--cors-origin` takes it: `http://` or `https://` and a
/// host with an optional port, nothing after.
pub fn origin(s: &str) -> Result<String, String> {
    canonical(s.trim()).ok_or_else(|| format!("--cors-origin {s}: must be http://HOST[:PORT] or https://HOST[:PORT]"))
}

/// Parse an origin, including its effective port, without accepting a
/// path, credentials, opaque schemes or malformed host/port syntax.
fn canonical(s: &str) -> Option<String> {
    let (scheme, authority) = s.split_once("://")?;
    let secure = if scheme.eq_ignore_ascii_case("https") {
        true
    } else if scheme.eq_ignore_ascii_case("http") {
        false
    } else {
        return None;
    };
    let host = authority.parse::<axum::http::uri::Authority>().ok()?;
    let name = host.host();
    let name = if let Some(ip) = name.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        format!("[{}]", ip.parse::<std::net::Ipv6Addr>().ok()?)
    } else {
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b"-._".contains(&b)) {
            return None;
        }
        name.to_ascii_lowercase()
    };
    // An explicit but invalid port must not become the default port.
    let suffix = authority.strip_prefix(host.host())?;
    let port = if suffix.is_empty() {
        if secure { 443 } else { 80 }
    } else {
        let port = suffix.strip_prefix(':')?;
        if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        port.parse::<u16>().ok()?
    };
    let default = if secure { 443 } else { 80 };
    let scheme = if secure { "https" } else { "http" };
    Some(if port == default { format!("{scheme}://{name}") } else { format!("{scheme}://{name}:{port}") })
}

/// Match the listener's transport scheme and the request's authority.
/// Forwarded headers cannot change the listener's origin identity.
fn same_origin(origin: &str, headers: &HeaderMap, secure: bool) -> bool {
    let Some(host) = headers.get(header::HOST).and_then(|h| h.to_str().ok()) else { return false };
    let Some(origin) = canonical(origin) else { return false };
    let scheme = if secure { "https" } else { "http" };
    canonical(&format!("{scheme}://{host}")).is_some_and(|own| own == origin)
}

/// Whether a `Host` value, a name with an optional port, is `localhost`
/// or a loopback address.
fn loopback_name(host: &str) -> bool {
    let Ok(authority) = host.parse::<Authority>() else { return false };
    let name = authority.host();
    // Nothing before the name, and after it only a port.
    let Some(port) = host.strip_prefix(name) else { return false };
    if !port.is_empty() && !port.strip_prefix(':').is_some_and(|p| p.parse::<u16>().is_ok()) {
        return false;
    }
    if let Some(ip) = name.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        return ip.parse::<std::net::Ipv6Addr>().is_ok_and(|ip| ip.is_loopback());
    }
    if let Ok(ip) = name.parse::<std::net::Ipv4Addr>() {
        return ip.is_loopback();
    }
    name.strip_suffix('.').unwrap_or(name).eq_ignore_ascii_case("localhost")
}

fn bearer(v: &str) -> Option<&str> {
    let (scheme, token) = v.split_once(' ')?;
    scheme.eq_ignore_ascii_case("bearer").then(|| token.trim())
}

/// Equal, in time that does not depend on where they differ.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origins_are_scheme_and_host_only_and_wildcards_are_refused() {
        assert_eq!(origin(" HTTPS://App.Example:8443 ").unwrap(), "https://app.example:8443");
        assert_eq!(origin("http://[::1]:8080").unwrap(), "http://[::1]:8080");
        assert_eq!(origin("http://[0:0:0:0:0:0:0:1]:80").unwrap(), "http://[::1]");
        assert_eq!(origin("https://App.Example:443").unwrap(), "https://app.example");
        for bad in ["https://a:abc", "https://a:65536", "https://a:", "http://[oops]", "http://user@a"] {
            assert!(origin(bad).is_err(), "{bad}");
        }
        for bad in
            ["*", "null", "http://*", "https://a.example/", "https://a.example/x", "ftp://a", "http://", "a.example"]
        {
            assert!(origin(bad).is_err(), "{bad}");
        }
        assert!(Gate::new(Some(String::new()), &[], false).is_err());
        assert!(Gate::new(Some("two words".into()), &[], false).is_err());
        assert_eq!(bearer("Bearer  abc "), Some("abc"));
        assert_eq!(bearer("Basic abc"), None);
        assert!(same(b"abc", b"abc") && !same(b"abc", b"abd") && !same(b"abc", b"ab"));
    }

    fn named(gate: &Gate, uri: &str, hosts: &[&str]) -> bool {
        let mut headers = HeaderMap::new();
        for h in hosts {
            headers.append(header::HOST, HeaderValue::from_str(h).unwrap());
        }
        gate.named(&uri.parse().unwrap(), &headers).is_none()
    }

    #[test]
    fn a_loopback_name_is_localhost_or_a_loopback_address_with_any_port() {
        for yes in ["localhost", "LOCALHOST:8090", "localhost.", "localhost.:1", "127.0.0.1:8090", "127.255.0.9"] {
            assert!(loopback_name(yes), "{yes}");
        }
        for yes in ["[::1]", "[::1]:8090", "[0:0:0:0:0:0:0:1]:65535"] {
            assert!(loopback_name(yes), "{yes}");
        }
        let no = [
            "",
            "other.example",
            "localhost.other.example",
            "other.localhost",
            "127.0.0.1.other.example",
            "localhost..",
            "128.0.0.1",
            "0.0.0.0",
            "[::2]",
            "[::ffff:127.0.0.1]",
            "::1",
            "user@localhost",
            "localhost:",
            "localhost:x",
            "localhost:65536",
            "localhost:80:80",
            "localhost/",
            "localhost other.example",
        ];
        for no in no {
            assert!(!loopback_name(no), "{no}");
        }
    }

    #[test]
    fn only_a_loopback_listener_holds_a_request_to_a_loopback_name() {
        let on = Gate::new(None, &[], false).unwrap().on_loopback(true);
        assert!(named(&on, "/", &["localhost:8090"]));
        assert!(named(&on, "http://127.0.0.1:8090/", &["localhost:8090"]));
        assert!(!named(&on, "/", &["other.example:8090"]));
        assert!(!named(&on, "/", &[]), "no Host at all");
        assert!(!named(&on, "/", &["localhost", "other.example"]), "two Host headers");
        assert!(!named(&on, "/", &["localhost", "localhost"]), "two Host headers");
        assert!(!named(&on, "http://other.example/", &["localhost"]), "the request line names another host");
        let off = Gate::new(None, &[], false).unwrap();
        assert!(named(&off, "/", &["other.example"]));
        assert!(named(&off, "/", &[]));
    }
}
