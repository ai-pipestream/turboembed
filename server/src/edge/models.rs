//! `GET /v1/models` and `GET /v1/models/{id}` in the OpenAI spelling,
//! read from the Capabilities answer (docs/http-json.md): the loaded
//! embedding and rerank models by the names requests use, in serve
//! order. Every field is fixed or the listing's own, so the same server
//! state always lists alike.

use super::error::Refusal;
use super::json;
use crate::proto::result::{BundleCapabilities, CapabilitiesResponse};

/// The tasks the edge's routes serve.
const TASKS: [&str; 2] = ["TASK_EMBED", "TASK_RERANK"];

fn listed(caps: &CapabilitiesResponse) -> impl Iterator<Item = &BundleCapabilities> {
    caps.bundles.iter().filter(|b| TASKS.contains(&b.task.as_str()))
}

/// One model object. `created` is 0: the listing keeps no clock.
fn model(out: &mut String, bundle: &BundleCapabilities) {
    out.push_str("{\"id\":");
    json::string(out, &bundle.name);
    out.push_str(",\"object\":\"model\",\"created\":0,\"owned_by\":\"turboembed\",\"task\":");
    json::string(out, &bundle.task);
    out.push('}');
}

/// The model list.
pub(crate) fn list(caps: &CapabilitiesResponse) -> String {
    let mut out = String::from("{\"object\":\"list\",\"data\":[");
    for (k, bundle) in listed(caps).enumerate() {
        if k > 0 {
            out.push(',');
        }
        model(&mut out, bundle);
    }
    out.push_str("]}");
    out
}

/// The model object of `id`, or the 404 for a name the list does not have.
pub(crate) fn one(caps: &CapabilitiesResponse, id: &str) -> Result<String, Refusal> {
    let bundle = listed(caps)
        .find(|b| b.name == id)
        .ok_or_else(|| Refusal::not_found(format!("no loaded embedding or rerank model is named {id}")))?;
    let mut out = String::new();
    model(&mut out, bundle);
    Ok(out)
}

/// A URL path segment or query value with its percent escapes resolved, or
/// `None` when an escape is malformed or the bytes are not UTF-8.
pub(crate) fn percent_decode(segment: &str) -> Option<String> {
    let mut bytes = Vec::with_capacity(segment.len());
    let mut rest = segment.as_bytes();
    while let Some((&b, tail)) = rest.split_first() {
        if b == b'%' {
            let (hex, after) = tail.split_at_checked(2)?;
            let hex = std::str::from_utf8(hex).ok().filter(|h| h.bytes().all(|d| d.is_ascii_hexdigit()))?;
            bytes.push(u8::from_str_radix(hex, 16).ok()?);
            rest = after;
        } else {
            bytes.push(b);
            rest = tail;
        }
    }
    String::from_utf8(bytes).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps(bundles: &[(&str, &str)]) -> CapabilitiesResponse {
        CapabilitiesResponse {
            bundles: bundles
                .iter()
                .map(|(name, task)| BundleCapabilities {
                    name: name.to_string(),
                    task: task.to_string(),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn the_list_holds_the_embedding_and_rerank_models_in_serve_order() {
        let c = caps(&[("b/embed", "TASK_EMBED"), ("qa", "TASK_EXTRACTIVE_QA"), ("a-rerank", "TASK_RERANK")]);
        assert_eq!(
            list(&c),
            "{\"object\":\"list\",\"data\":[\
             {\"id\":\"b/embed\",\"object\":\"model\",\"created\":0,\"owned_by\":\"turboembed\",\"task\":\"TASK_EMBED\"},\
             {\"id\":\"a-rerank\",\"object\":\"model\",\"created\":0,\"owned_by\":\"turboembed\",\"task\":\"TASK_RERANK\"}]}"
        );
        assert_eq!(list(&caps(&[])), "{\"object\":\"list\",\"data\":[]}");
        assert_eq!(
            one(&c, "b/embed").unwrap(),
            "{\"id\":\"b/embed\",\"object\":\"model\",\"created\":0,\"owned_by\":\"turboembed\",\"task\":\"TASK_EMBED\"}"
        );
        for absent in ["qa", "nope", ""] {
            assert_eq!(one(&c, absent).unwrap_err().http.as_u16(), 404, "{absent}");
        }
    }

    #[test]
    fn path_segments_resolve_their_percent_escapes() {
        assert_eq!(percent_decode("org%2Fmodel-1").as_deref(), Some("org/model-1"));
        assert_eq!(percent_decode("plain/name").as_deref(), Some("plain/name"));
        assert_eq!(percent_decode("caf%C3%A9%20x").as_deref(), Some("caf\u{e9} x"));
        assert_eq!(percent_decode("").as_deref(), Some(""));
        for bad in ["%", "%2", "%zz", "%+1", "%ff", "a%C3"] {
            assert_eq!(percent_decode(bad), None, "{bad}");
        }
    }
}
