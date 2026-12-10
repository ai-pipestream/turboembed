//! A refusal on the JSON edge: the gRPC status the adapted call gave (or
//! the one a gRPC caller would have been given for the same request), as
//! the HTTP status and the error body an OpenAI client reads
//! (docs/http-json.md, Errors).

use axum::body::Body;
use axum::http::{Response, StatusCode, header};
use tonic::{Code, Status};

use super::json::{self, Bad};
use crate::api::{
    TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_BUSY, TURBO_E_CAPACITY, TURBO_E_UNSUPPORTED, TURBO_E_UNSUPPORTED_OPTION,
    TURBO_E_UNSUPPORTED_TASK, status_name,
};
use crate::metrics::code_name;

/// One refused request.
#[derive(Debug)]
pub(crate) struct Refusal {
    pub(crate) http: StatusCode,
    /// The gRPC code the request is counted under.
    pub(crate) grpc: Code,
    /// The body's `error.code`: the turbo status name when the call gave
    /// one, else the gRPC code's name.
    code: String,
    message: String,
    allow: Option<&'static str>,
}

impl Refusal {
    fn new(http: StatusCode, grpc: Code, message: impl Into<String>) -> Refusal {
        Refusal { http, grpc, code: code_name(grpc).to_owned(), message: message.into(), allow: None }
    }

    /// A request the edge itself cannot read: INVALID_ARGUMENT, 400.
    pub(crate) fn bad_request(message: impl Into<String>) -> Refusal {
        Refusal::new(StatusCode::BAD_REQUEST, Code::InvalidArgument, message)
    }

    /// A request body or message over the limit: RESOURCE_EXHAUSTED as
    /// gRPC refuses an oversized message, 413.
    pub(crate) fn too_large(what: &str, limit: usize) -> Refusal {
        let message = format!("{what} is over the message limit of {limit} bytes (--max-message-bytes)");
        Refusal::new(StatusCode::PAYLOAD_TOO_LARGE, Code::ResourceExhausted, message)
    }

    /// An answer over the reply limit: RESOURCE_EXHAUSTED as gRPC refuses
    /// to send it. A retry of the same request cannot pass, so 400.
    pub(crate) fn reply_too_large(limit: usize) -> Refusal {
        let message =
            format!("the answer is over the reply limit of {limit} bytes; ask for fewer inputs in one request");
        Refusal::new(StatusCode::BAD_REQUEST, Code::ResourceExhausted, message)
    }

    pub(crate) fn unsupported_media() -> Refusal {
        let message = "the request body must be sent as Content-Type: application/json";
        Refusal::new(StatusCode::UNSUPPORTED_MEDIA_TYPE, Code::InvalidArgument, message)
    }

    pub(crate) fn body_timeout() -> Refusal {
        Refusal::new(StatusCode::REQUEST_TIMEOUT, Code::Cancelled, "the request body stopped arriving")
    }

    pub(crate) fn not_found(message: impl Into<String>) -> Refusal {
        Refusal::new(StatusCode::NOT_FOUND, Code::NotFound, message)
    }

    pub(crate) fn not_implemented(message: impl Into<String>) -> Refusal {
        Refusal::new(StatusCode::NOT_IMPLEMENTED, Code::Unimplemented, message)
    }

    pub(crate) fn method(allow: &'static str) -> Refusal {
        let message = format!("this route takes {allow} only");
        Refusal { allow: Some(allow), ..Refusal::new(StatusCode::METHOD_NOT_ALLOWED, Code::Unimplemented, message) }
    }

    pub(crate) fn internal(message: impl Into<String>) -> Refusal {
        Refusal::new(StatusCode::INTERNAL_SERVER_ERROR, Code::Internal, message)
    }

    /// The refusal a gRPC status reads as over HTTP.
    pub(crate) fn from_status(status: &Status) -> Refusal {
        let turbo = status.metadata().get("turbo-code").and_then(|v| v.to_str().ok()).and_then(|v| v.parse().ok());
        Refusal {
            http: http_status(status.code(), turbo),
            grpc: status.code(),
            code: turbo.map_or_else(|| code_name(status.code()).to_owned(), status_name),
            message: status.message().to_owned(),
            allow: None,
        }
    }

    /// The OpenAI error object: `{"error": {"message", "type", "param", "code"}}`.
    pub(crate) fn response(&self) -> Response<Body> {
        let kind = match self.http {
            StatusCode::UNAUTHORIZED => "authentication_error",
            StatusCode::FORBIDDEN => "permission_error",
            StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
            s if s.is_server_error() => "server_error",
            _ => "invalid_request_error",
        };
        let mut body = String::from("{\"error\":{\"message\":");
        json::string(&mut body, &self.message);
        body.push_str(",\"type\":");
        json::string(&mut body, kind);
        body.push_str(",\"param\":null,\"code\":");
        json::string(&mut body, &self.code);
        body.push_str("}}");
        let mut out = Response::builder().status(self.http).header(header::CONTENT_TYPE, super::JSON);
        if self.http == StatusCode::UNAUTHORIZED {
            out = out.header(header::WWW_AUTHENTICATE, "Bearer");
        }
        if self.http == StatusCode::TOO_MANY_REQUESTS {
            out = out.header(header::RETRY_AFTER, "1");
        }
        if let Some(allow) = self.allow {
            out = out.header(header::ALLOW, allow);
        }
        out.body(Body::from(body)).expect("static header names and values")
    }
}

impl From<Bad> for Refusal {
    fn from(bad: Bad) -> Refusal {
        Refusal::bad_request(bad.0)
    }
}

/// The HTTP status of a gRPC status and its turbo status code, when it
/// carries one (docs/http-json.md, Errors). A client retries a 429 and a
/// 5xx, so what a retry cannot mend is a 4xx: a full queue is 429, and an
/// option or task the model does not have is 400, not gRPC's
/// UNIMPLEMENTED as 501.
fn http_status(code: Code, turbo: Option<i32>) -> StatusCode {
    match (code, turbo) {
        (_, Some(TURBO_E_BUSY)) => StatusCode::TOO_MANY_REQUESTS,
        (_, Some(TURBO_E_UNSUPPORTED | TURBO_E_UNSUPPORTED_OPTION | TURBO_E_UNSUPPORTED_TASK | TURBO_E_CAPACITY)) => {
            StatusCode::BAD_REQUEST
        }
        (_, Some(TURBO_E_BUNDLE_NOT_FOUND)) => StatusCode::NOT_FOUND,
        (Code::InvalidArgument | Code::OutOfRange, _) => StatusCode::BAD_REQUEST,
        (Code::Unauthenticated, _) => StatusCode::UNAUTHORIZED,
        (Code::PermissionDenied, _) => StatusCode::FORBIDDEN,
        (Code::NotFound, _) => StatusCode::NOT_FOUND,
        (Code::ResourceExhausted, None) => StatusCode::PAYLOAD_TOO_LARGE,
        (Code::Unimplemented, _) => StatusCode::NOT_IMPLEMENTED,
        (Code::DeadlineExceeded, _) => StatusCode::GATEWAY_TIMEOUT,
        // The model is not loaded yet, a device is away, memory ran out:
        // the server's state, which a later request may find changed.
        (Code::FailedPrecondition | Code::Unavailable | Code::ResourceExhausted | Code::Aborted, _) => {
            StatusCode::SERVICE_UNAVAILABLE
        }
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{
        Failure, TURBO_E_DEVICE_UNAVAILABLE, TURBO_E_INTERNAL, TURBO_E_INVALID_ARGUMENT, TURBO_E_INVALID_STATE,
        TURBO_E_OUT_OF_MEMORY,
    };
    use crate::status::to_status;

    fn of(code: i32) -> (u16, String) {
        let r = Refusal::from_status(&to_status(&Failure::new(code, 0, "why"), &[]));
        (r.http.as_u16(), r.code)
    }

    #[test]
    fn turbo_statuses_read_as_the_http_statuses_the_page_gives() {
        assert_eq!(of(TURBO_E_INVALID_ARGUMENT), (400, "TURBO_E_INVALID_ARGUMENT".into()));
        assert_eq!(of(TURBO_E_CAPACITY), (400, "TURBO_E_CAPACITY".into()));
        assert_eq!(of(TURBO_E_UNSUPPORTED_OPTION), (400, "TURBO_E_UNSUPPORTED_OPTION".into()));
        assert_eq!(of(TURBO_E_UNSUPPORTED_TASK), (400, "TURBO_E_UNSUPPORTED_TASK".into()));
        assert_eq!(of(TURBO_E_UNSUPPORTED), (400, "TURBO_E_UNSUPPORTED".into()));
        assert_eq!(of(TURBO_E_BUNDLE_NOT_FOUND), (404, "TURBO_E_BUNDLE_NOT_FOUND".into()));
        assert_eq!(of(TURBO_E_BUSY), (429, "TURBO_E_BUSY".into()));
        assert_eq!(of(TURBO_E_INVALID_STATE), (503, "TURBO_E_INVALID_STATE".into()));
        assert_eq!(of(TURBO_E_DEVICE_UNAVAILABLE), (503, "TURBO_E_DEVICE_UNAVAILABLE".into()));
        assert_eq!(of(TURBO_E_OUT_OF_MEMORY), (503, "TURBO_E_OUT_OF_MEMORY".into()));
        assert_eq!(of(TURBO_E_INTERNAL), (500, "TURBO_E_INTERNAL".into()));
    }

    #[test]
    fn plain_grpc_statuses_read_by_their_code() {
        for (status, http, code) in [
            (Status::unauthenticated("no token"), 401, "UNAUTHENTICATED"),
            (Status::permission_denied("not admin"), 403, "PERMISSION_DENIED"),
            (Status::invalid_argument("bad header"), 400, "INVALID_ARGUMENT"),
            (Status::resource_exhausted("too large"), 413, "RESOURCE_EXHAUSTED"),
            (Status::deadline_exceeded("late"), 504, "DEADLINE_EXCEEDED"),
            (Status::unimplemented("no"), 501, "UNIMPLEMENTED"),
            (Status::unavailable("away"), 503, "UNAVAILABLE"),
            (Status::unknown("odd"), 500, "UNKNOWN"),
        ] {
            let r = Refusal::from_status(&status);
            assert_eq!((r.http.as_u16(), r.code.as_str(), r.grpc), (http, code, status.code()));
        }
    }

    #[test]
    fn the_body_is_the_openai_error_object_with_the_headers_a_client_needs() {
        let read = |r: &Refusal| {
            let out = r.response();
            let header = |name: header::HeaderName| out.headers().get(name).map(|v| v.to_str().unwrap().to_owned());
            (
                out.status().as_u16(),
                header(header::WWW_AUTHENTICATE),
                header(header::RETRY_AFTER),
                header(header::ALLOW),
            )
        };
        assert_eq!(
            read(&Refusal::from_status(&Status::unauthenticated("x"))),
            (401, Some("Bearer".into()), None, None)
        );
        assert_eq!(read(&of_refusal(TURBO_E_BUSY)), (429, None, Some("1".into()), None));
        assert_eq!(read(&Refusal::method("POST")), (405, None, None, Some("POST".into())));
        let r = Refusal::bad_request("a \"quoted\"\nline");
        assert_eq!(r.response().headers().get(header::CONTENT_TYPE).unwrap(), "application/json");
        assert_eq!(r.code, "INVALID_ARGUMENT");
    }

    fn of_refusal(code: i32) -> Refusal {
        Refusal::from_status(&to_status(&Failure::new(code, 0, "why"), &[]))
    }
}
