//! Optional OpenTelemetry trace export over OTLP (gRPC and HTTP/protobuf),
//! off by default. Honors W3C `traceparent` on incoming gRPC metadata and
//! HTTP headers, and never attaches request text or vectors to any span.

mod export;
pub mod proto;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tonic::metadata::MetadataMap;

pub(crate) use self::proto::{SPAN_KIND_INTERNAL, SPAN_KIND_SERVER};

/// Standard W3C trace context header / gRPC metadata key.
pub(crate) const TRACEPARENT_HEADER: &str = "traceparent";

/// OTLP wire protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OtlpProtocol {
    Grpc,
    HttpProtobuf,
}

impl OtlpProtocol {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "grpc" => Ok(Self::Grpc),
            "http/protobuf" | "http" => Ok(Self::HttpProtobuf),
            other => Err(format!("unknown OTLP protocol {other:?}; expected `grpc` or `http/protobuf`")),
        }
    }
}

/// Configuration for optional OTLP trace export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OtlpConfig {
    pub endpoint: String,
    pub protocol: OtlpProtocol,
    pub service_name: String,
}

impl OtlpConfig {
    /// Resolves OTLP configuration from CLI flags and standard
    /// `OTEL_EXPORTER_OTLP_*` / `OTEL_SERVICE_NAME` environment variables.
    /// Returns `Ok(None)` when no endpoint is set.
    pub fn resolve(
        flag_endpoint: Option<String>,
        flag_protocol: Option<String>,
        env: impl Fn(&str) -> Option<String>,
    ) -> Result<Option<Self>, String> {
        let endpoint = flag_endpoint
            .or_else(|| env("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"))
            .or_else(|| env("OTEL_EXPORTER_OTLP_ENDPOINT"))
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        // A protocol with no endpoint still has to parse: an unknown value
        // is a bad flag, not a silent request to leave export off.
        let raw_proto = flag_protocol
            .or_else(|| env("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL"))
            .or_else(|| env("OTEL_EXPORTER_OTLP_PROTOCOL"))
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let protocol = match raw_proto {
            Some(p) => Some(OtlpProtocol::parse(&p)?),
            None => None,
        };
        let Some(endpoint) = endpoint else {
            return Ok(None);
        };
        let protocol = protocol.unwrap_or(OtlpProtocol::HttpProtobuf);
        let service_name = env("OTEL_SERVICE_NAME")
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "turbo-kserve".to_owned());
        let config = Self { endpoint, protocol, service_name };
        config.validate()?;
        Ok(Some(config))
    }

    /// Validates that the endpoint scheme, host, and wire protocol are
    /// supported by this build.
    pub fn validate(&self) -> Result<(), String> {
        if !self.endpoint.starts_with("http://") && !self.endpoint.starts_with("https://") {
            return Err(format!("OTLP endpoint {:?} must start with http:// or https://", self.endpoint));
        }
        if !endpoint_has_host(&self.endpoint) {
            return Err(format!("OTLP endpoint {:?} must include a host", self.endpoint));
        }
        if self.protocol == OtlpProtocol::Grpc && self.endpoint.starts_with("https://") {
            return Err(
                "OTLP gRPC export does not support https:// endpoints; use http:// for gRPC or --otlp-protocol http/protobuf for HTTPS"
                    .into(),
            );
        }
        if self.protocol == OtlpProtocol::HttpProtobuf
            && self.endpoint.starts_with("https://")
            && !cfg!(feature = "catalog-http")
        {
            return Err("OTLP HTTP export over https needs the catalog-http feature".into());
        }
        Ok(())
    }
}

/// `endpoint` has a host after `http://` or `https://`. A bare scheme, or
/// a port with nothing in front of it, is not a place to connect.
fn endpoint_has_host(endpoint: &str) -> bool {
    let Some(rest) = endpoint.strip_prefix("https://").or_else(|| endpoint.strip_prefix("http://")) else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = match authority.rsplit_once(':') {
        Some((host, port)) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => host,
        _ => authority,
    };
    let host = host.trim_matches(['[', ']']);
    !host.is_empty()
}

/// Parsed W3C `traceparent` context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TraceContext {
    pub(crate) trace_id: [u8; 16],
    pub(crate) parent_span_id: [u8; 8],
    pub(crate) sampled: bool,
}

/// Parses a W3C `traceparent` value (`00-<32-hex>-<16-hex>-<2-hex>`).
pub(crate) fn parse_traceparent(raw: &str) -> Option<TraceContext> {
    let mut parts = raw.trim().split('-');
    let version = parts.next()?;
    let trace_hex = parts.next()?;
    let span_hex = parts.next()?;
    let flags_hex = parts.next()?;
    if parts.next().is_some()
        || version != "00"
        || trace_hex.len() != 32
        || span_hex.len() != 16
        || flags_hex.len() != 2
    {
        return None;
    }
    let trace_id = decode_hex::<16>(trace_hex)?;
    let parent_span_id = decode_hex::<8>(span_hex)?;
    let [flags] = decode_hex::<1>(flags_hex)?;
    if trace_id.iter().all(|&b| b == 0) || parent_span_id.iter().all(|&b| b == 0) {
        return None;
    }
    Some(TraceContext { trace_id, parent_span_id, sampled: (flags & 1) != 0 })
}

pub(crate) fn from_metadata(md: &MetadataMap) -> Option<TraceContext> {
    md.get(TRACEPARENT_HEADER).and_then(|v| v.to_str().ok()).and_then(parse_traceparent)
}

fn decode_hex<const N: usize>(s: &str) -> Option<[u8; N]> {
    let bytes = s.as_bytes();
    if bytes.len() != N * 2 {
        return None;
    }
    let mut out = [0u8; N];
    for i in 0..N {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub(crate) enum AttrVal {
    Str(String),
    Int(i64),
}

#[derive(Debug, Clone)]
pub(crate) struct SpanRecord {
    pub(crate) trace_id: [u8; 16],
    pub(crate) span_id: [u8; 8],
    pub(crate) parent_span_id: Option<[u8; 8]>,
    pub(crate) name: &'static str,
    pub(crate) kind: i32,
    pub(crate) start_unix_ns: u64,
    pub(crate) end_unix_ns: u64,
    pub(crate) attrs: Vec<(&'static str, AttrVal)>,
    pub(crate) error: Option<String>,
}

/// Non-blocking OTLP tracer held on [`crate::state::State`] when enabled.
pub(crate) struct Tracer {
    tx: mpsc::Sender<SpanRecord>,
}

static DROPPED_SPANS: AtomicU64 = AtomicU64::new(0);

/// Handle owned by [`crate::Server`] to flush pending spans on stop.
pub(crate) struct TracerHandle {
    task: JoinHandle<()>,
}

impl Tracer {
    /// [`Tracer::start`] when export is configured; no tracer and no
    /// handle otherwise.
    pub(crate) fn start_configured(
        config: Option<OtlpConfig>,
    ) -> Result<(Option<Arc<Self>>, Option<TracerHandle>), String> {
        let Some(config) = config else { return Ok((None, None)) };
        let (tracer, handle) = Self::start(config)?;
        Ok((Some(tracer), Some(handle)))
    }

    pub(crate) fn start(config: OtlpConfig) -> Result<(Arc<Self>, TracerHandle), String> {
        let destination = export::Destination::new(&config)?;
        let (tx, rx) = mpsc::channel(1024);
        let task = tokio::spawn(export::run_exporter(destination, config.service_name, rx));
        Ok((Arc::new(Self { tx }), TracerHandle { task }))
    }

    /// Begins a server span for one RPC, honoring an incoming `traceparent`.
    pub(crate) fn start_server(self: &Arc<Self>, parent: Option<TraceContext>, name: &'static str) -> ActiveSpan {
        let (trace_id, parent_span_id) = match parent {
            Some(ctx) => (ctx.trace_id, Some(ctx.parent_span_id)),
            None => (next_trace_id(), None),
        };
        ActiveSpan {
            tracer: Arc::clone(self),
            trace_id,
            span_id: next_span_id(),
            parent_span_id,
            name,
            kind: SPAN_KIND_SERVER,
            start_unix_ns: now_unix_ns(),
            attrs: Vec::new(),
            error: None,
            finished: false,
        }
    }

    fn emit(&self, record: SpanRecord) {
        if self.tx.try_send(record).is_err() {
            let dropped = DROPPED_SPANS.fetch_add(1, Ordering::Relaxed) + 1;
            if dropped == 1 || dropped.is_multiple_of(1024) {
                eprintln!("turbo-kserve: OTLP dropped {dropped} spans: the export queue is full or closed");
            }
        }
    }
}

impl TracerHandle {
    /// Drops `owner`, which holds the last span senders, then waits for
    /// the exporter to flush; without a handle only the drop happens.
    pub(crate) async fn finish_after<T>(handle: Option<Self>, owner: T) {
        drop(owner);
        if let Some(handle) = handle {
            handle.finish().await;
        }
    }

    pub(crate) async fn finish(self) {
        match tokio::time::timeout(std::time::Duration::from_secs(5), self.task).await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => eprintln!("turbo-kserve: OTLP exporter task failed: {e}"),
            Err(_) => eprintln!("turbo-kserve: OTLP exporter flush timed out"),
        }
    }
}

/// One in-flight span; emits on drop if not explicitly finished.
pub(crate) struct ActiveSpan {
    tracer: Arc<Tracer>,
    trace_id: [u8; 16],
    span_id: [u8; 8],
    parent_span_id: Option<[u8; 8]>,
    name: &'static str,
    kind: i32,
    start_unix_ns: u64,
    attrs: Vec<(&'static str, AttrVal)>,
    error: Option<String>,
    finished: bool,
}

/// Lightweight parent context that can be cloned into a blocking task
/// to emit child spans while the parent span stays in the async handler.
#[derive(Clone)]
pub(crate) struct SpanParent {
    tracer: Arc<Tracer>,
    trace_id: [u8; 16],
    span_id: [u8; 8],
}

impl SpanParent {
    pub(crate) fn child(&self, name: &'static str) -> ActiveSpan {
        ActiveSpan {
            tracer: Arc::clone(&self.tracer),
            trace_id: self.trace_id,
            span_id: next_span_id(),
            parent_span_id: Some(self.span_id),
            name,
            kind: SPAN_KIND_INTERNAL,
            start_unix_ns: now_unix_ns(),
            attrs: Vec::new(),
            error: None,
            finished: false,
        }
    }

    /// One finished child whose start and end are already known. The batch
    /// dispatcher records queue wait and session grant this way: those
    /// phases end before the call that owns the parent is back on its task.
    pub(crate) fn record(&self, name: &'static str, start_unix_ns: u64, end_unix_ns: u64) {
        self.tracer.emit(SpanRecord {
            trace_id: self.trace_id,
            span_id: next_span_id(),
            parent_span_id: Some(self.span_id),
            name,
            kind: SPAN_KIND_INTERNAL,
            start_unix_ns,
            end_unix_ns: end_unix_ns.max(start_unix_ns),
            attrs: Vec::new(),
            error: None,
        });
    }

    /// A live child for every parent that is set.
    pub(crate) fn open_all(parents: &[Option<Self>], name: &'static str) -> Vec<ActiveSpan> {
        parents.iter().filter_map(|p| p.as_ref().map(|s| s.child(name))).collect()
    }
}

impl ActiveSpan {
    pub(crate) fn as_parent(&self) -> SpanParent {
        SpanParent { tracer: Arc::clone(&self.tracer), trace_id: self.trace_id, span_id: self.span_id }
    }

    pub(crate) fn child(&self, name: &'static str) -> ActiveSpan {
        self.as_parent().child(name)
    }

    pub(crate) fn attr_str(&mut self, key: &'static str, value: impl Into<String>) {
        self.attrs.push((key, AttrVal::Str(value.into())));
    }

    pub(crate) fn attr_int(&mut self, key: &'static str, value: i64) {
        self.attrs.push((key, AttrVal::Int(value)));
    }

    pub(crate) fn set_error(&mut self, message: impl Into<String>) {
        self.error = Some(message.into());
    }

    pub(crate) fn finish(mut self) {
        self.emit_now();
    }

    fn emit_now(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        let end_unix_ns = now_unix_ns().max(self.start_unix_ns);
        self.tracer.emit(SpanRecord {
            trace_id: self.trace_id,
            span_id: self.span_id,
            parent_span_id: self.parent_span_id,
            name: self.name,
            kind: self.kind,
            start_unix_ns: self.start_unix_ns,
            end_unix_ns,
            attrs: std::mem::take(&mut self.attrs),
            error: self.error.take(),
        });
    }
}

impl Drop for ActiveSpan {
    fn drop(&mut self) {
        self.emit_now();
    }
}

pub(crate) fn now_unix_ns() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos().min(u64::MAX as u128) as u64)
}

static ID_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_span_id() -> [u8; 8] {
    let seq = ID_SEQ.fetch_add(1, Ordering::Relaxed);
    let mix = splitmix64(seq ^ now_unix_ns());
    let val = if mix == 0 { 1 } else { mix };
    val.to_be_bytes()
}

fn next_trace_id() -> [u8; 16] {
    let a = next_span_id();
    let b = next_span_id();
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&a);
    out[8..].copy_from_slice(&b);
    out
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_traceparent_accepts_valid_and_rejects_malformed() {
        let valid = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
        let ctx = parse_traceparent(valid).unwrap();
        assert!(ctx.sampled);
        assert_eq!(ctx.trace_id[0], 0x4b);
        assert_eq!(ctx.parent_span_id[7], 0xb7);

        let unsampled = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00";
        assert!(!parse_traceparent(unsampled).unwrap().sampled);

        for bad in [
            "",
            "01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            "00-00000000000000000000000000000000-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01",
            "00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01",
            "00-short-00f067aa0ba902b7-01",
        ] {
            assert!(parse_traceparent(bad).is_none(), "expected {bad:?} to be rejected");
        }
    }

    #[test]
    fn otlp_config_resolves_flags_over_env_and_defaults_off() {
        let none = OtlpConfig::resolve(None, None, |_| None).unwrap();
        assert_eq!(none, None);

        let env_cfg = OtlpConfig::resolve(None, None, |k| match k {
            "OTEL_EXPORTER_OTLP_ENDPOINT" => Some("http://127.0.0.1:4318".into()),
            "OTEL_EXPORTER_OTLP_PROTOCOL" => Some("grpc".into()),
            "OTEL_SERVICE_NAME" => Some("my-embed".into()),
            _ => None,
        })
        .unwrap()
        .unwrap();
        assert_eq!(env_cfg.endpoint, "http://127.0.0.1:4318");
        assert_eq!(env_cfg.protocol, OtlpProtocol::Grpc);
        assert_eq!(env_cfg.service_name, "my-embed");

        let err = OtlpConfig::resolve(Some("ftp://bad".into()), None, |_| None).unwrap_err();
        assert!(err.contains("http://"), "{err}");

        // A protocol flag is checked even when export stays off.
        assert_eq!(OtlpConfig::resolve(None, Some("grpc".into()), |_| None).unwrap(), None);
        let bad_proto = OtlpConfig::resolve(None, Some("bogus".into()), |_| None).unwrap_err();
        assert!(bad_proto.contains("unknown OTLP protocol"), "{bad_proto}");
        let no_host = OtlpConfig::resolve(Some("http://".into()), None, |_| None).unwrap_err();
        assert!(no_host.contains("host"), "{no_host}");
        let port_only = OtlpConfig::resolve(Some("http://:4318".into()), None, |_| None).unwrap_err();
        assert!(port_only.contains("host"), "{port_only}");

        for portless in ["http://otel-collector", "http://[::1]"] {
            let cfg = OtlpConfig::resolve(Some(portless.into()), None, |_| None).unwrap().unwrap();
            assert_eq!(cfg.endpoint, portless);
        }
    }

    #[test]
    fn https_grpc_export_is_refused_at_startup() {
        let err =
            OtlpConfig::resolve(Some("https://otel-collector:4317".into()), Some("grpc".into()), |_| None).unwrap_err();
        assert!(err.contains("http://") && err.contains("http/protobuf"), "{err}");
    }

    #[cfg(not(feature = "catalog-http"))]
    #[test]
    fn https_http_export_without_the_tls_stack_is_refused() {
        let err = OtlpConfig::resolve(Some("https://127.0.0.1:4318".into()), Some("http/protobuf".into()), |_| None)
            .unwrap_err();
        assert!(err.contains("catalog-http"), "{err}");
    }

    #[test]
    fn a_closed_export_queue_counts_a_dropped_span() {
        let (tx, rx) = mpsc::channel(1);
        drop(rx);
        let tracer = Tracer { tx };
        let before = DROPPED_SPANS.load(Ordering::Relaxed);
        tracer.emit(SpanRecord {
            trace_id: [1; 16],
            span_id: [2; 8],
            parent_span_id: None,
            name: "test",
            kind: SPAN_KIND_INTERNAL,
            start_unix_ns: 1,
            end_unix_ns: 1,
            attrs: Vec::new(),
            error: None,
        });
        assert!(DROPPED_SPANS.load(Ordering::Relaxed) > before);
    }
}
