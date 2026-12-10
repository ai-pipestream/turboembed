//! HTTP liveness and readiness probes (`/livez` and `/readyz`) shared by
//! the metrics listener (`--metrics-listen`) and the HTTP/JSON edge
//! listener (`--http-listen`). Plain text bodies, no authentication, and
//! no model data in the response.

use crate::state::State;

pub(crate) const LIVEZ: &str = "/livez";
pub(crate) const READYZ: &str = "/readyz";
pub(crate) const PLAIN: &str = "text/plain; charset=utf-8";

/// One HTTP probe answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ProbeReply {
    pub(crate) status: u16,
    pub(crate) reason: &'static str,
    pub(crate) body: &'static str,
}

impl ProbeReply {
    const LIVE: ProbeReply = ProbeReply { status: 200, reason: "OK", body: "ok\n" };
    const READY: ProbeReply = ProbeReply { status: 200, reason: "OK", body: "ready\n" };
    const NOT_READY: ProbeReply = ProbeReply { status: 503, reason: "Service Unavailable", body: "not ready\n" };

    pub(crate) fn status_line(self) -> String {
        format!("{} {}", self.status, self.reason)
    }
}

/// Evaluates `path` and optional `query` against `state`, returning
/// `Some(reply)` when the path is `/livez` or `/readyz`.
pub(crate) fn check(state: &State, path: &str, query: Option<&str>) -> Option<ProbeReply> {
    match path {
        LIVEZ => Some(ProbeReply::LIVE),
        READYZ => {
            let ready = match query.map(query_model) {
                Some(ModelQuery::Present(Some(name))) => model_ready(state, &name),
                Some(ModelQuery::Present(None)) => false,
                _ => state.is_ready(),
            };
            Some(if ready { ProbeReply::READY } else { ProbeReply::NOT_READY })
        }
        _ => None,
    }
}

/// Same truth as `ModelReady`: the named model exists, is loaded, and
/// the server is not draining.
fn model_ready(state: &State, name: &str) -> bool {
    if state.is_draining() {
        return false;
    }
    let models = state.models.read().unwrap_or_else(|e| e.into_inner());
    models.iter().find(|m| m.name == name).is_some_and(|m| crate::state::gliner::is_loaded(m))
}

/// Outcome of looking up the `model` query parameter. A present key whose
/// value is empty or fails percent-decoding is `Present(None)`, which the
/// caller answers NOT_READY: a malformed named probe must never fall back
/// to whole-server readiness.
#[derive(Debug, PartialEq, Eq)]
enum ModelQuery {
    Absent,
    Present(Option<String>),
}

/// Extracts and percent-decodes the first `model` query parameter.
fn query_model(query: &str) -> ModelQuery {
    for pair in query.split('&') {
        let (k, v) = match pair.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (pair, None),
        };
        if k == "model" {
            return ModelQuery::Present(match v {
                Some(v) if !v.is_empty() => percent_decode(v),
                _ => None,
            });
        }
    }
    ModelQuery::Absent
}

fn percent_decode(raw: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hi = hex(bytes.get(i + 1).copied()?)?;
            let lo = hex(bytes.get(i + 2).copied()?)?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn hex(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_model_decodes_names_and_distinguishes_absent_from_invalid() {
        assert_eq!(query_model("model=tiny"), ModelQuery::Present(Some("tiny".into())));
        assert_eq!(query_model("foo=1&model=org%2Fembed&bar=2"), ModelQuery::Present(Some("org/embed".into())));
        assert_eq!(query_model("model="), ModelQuery::Present(None));
        assert_eq!(query_model("model"), ModelQuery::Present(None));
        assert_eq!(query_model("other=tiny"), ModelQuery::Absent);
        assert_eq!(query_model("model=bad%ZZ"), ModelQuery::Present(None));
        assert_eq!(query_model("model=%FF"), ModelQuery::Present(None));
    }

    #[test]
    fn livez_and_readyz_reflect_state_and_drain() {
        let state = State::new(Vec::new(), Vec::new());
        assert_eq!(check(&state, LIVEZ, None), Some(ProbeReply::LIVE));
        assert_eq!(check(&state, READYZ, None), Some(ProbeReply::READY));
        assert_eq!(check(&state, READYZ, Some("model=missing")), Some(ProbeReply::NOT_READY));
        // A present but malformed `model` never falls back to whole-server readiness.
        for bad in ["model=", "model", "model=bad%ZZ", "model=%FF"] {
            assert_eq!(check(&state, READYZ, Some(bad)), Some(ProbeReply::NOT_READY), "{bad}");
        }
        assert_eq!(check(&state, "/other", None), None);

        state.drain();
        assert_eq!(check(&state, LIVEZ, None), Some(ProbeReply::LIVE));
        assert_eq!(check(&state, READYZ, None), Some(ProbeReply::NOT_READY));
    }
}
