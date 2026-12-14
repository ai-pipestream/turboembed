//! An S3 bucket as a source and a store: each file read by its SHA-256
//! from `<prefix>/blobs/sha256/<hex>`, the layout a zoo server's store and
//! a library's local copy share, with one signed GET, and kept there with
//! one signed PUT.

use std::io::Read;
use std::time::{SystemTime, UNIX_EPOCH};

use super::bucket::valid_bucket;
use super::sigv4::{Credentials, EMPTY_SHA256, amz_date, sign};
use super::sources::Keep;
use super::transport::{CONNECT_TIMEOUT, READ_TIMEOUT, Transport, config_with_timeouts};
use crate::digest::Sha256;
use crate::holders::SignIn;
use crate::index::{Artifact, File, Url};

/// The region a bucket is in when nothing names one.
const DEFAULT_REGION: &str = "us-east-1";

/// An S3 bucket, or a prefix in one, on AWS or any S3-compatible store
/// (RustFS). The bucket holds files the way [`crate::Blobs`]
/// does, so a store copied there (`aws s3 sync <root> s3://bucket/zoo`)
/// serves as is.
#[derive(Clone)]
pub struct S3Bucket {
    address: String,
    /// `scheme://authority`, with no path.
    base: String,
    /// The Host header the request carries and the signature covers.
    host: String,
    /// The path up to `blobs`: `/bucket/prefix` path-style, `/prefix` on a
    /// bucket's own host.
    path: String,
    region: String,
    creds: Option<Credentials>,
    agent: ureq::Agent,
}

impl S3Bucket {
    /// The bucket `s3://bucket[/prefix]` as the AWS tools name it from the
    /// environment: `AWS_ENDPOINT_URL_S3` or `AWS_ENDPOINT_URL` for a
    /// store other than AWS, `AWS_REGION` or `AWS_DEFAULT_REGION` (else
    /// `us-east-1`), and `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and
    /// `AWS_SESSION_TOKEN`. With no key it reads a public bucket unsigned.
    pub fn new(address: &str) -> Result<S3Bucket, String> {
        let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let endpoint = var("AWS_ENDPOINT_URL_S3").or_else(|| var("AWS_ENDPOINT_URL"));
        let region = var("AWS_REGION").or_else(|| var("AWS_DEFAULT_REGION")).unwrap_or_else(|| DEFAULT_REGION.into());
        let creds = match (var("AWS_ACCESS_KEY_ID"), var("AWS_SECRET_ACCESS_KEY")) {
            (Some(key), Some(secret)) => Some(Credentials { key, secret, token: var("AWS_SESSION_TOKEN") }),
            (None, None) => None,
            _ => return Err(format!("{address}: set both AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, or neither")),
        };
        S3Bucket::with(address, endpoint.as_deref(), &region, creds)
    }

    /// The bucket a holder names, signed in as it says (#1744): from the
    /// environment as [`S3Bucket::new`] reads it, or with the holder's own
    /// [`SignIn::S3Keys`], which read nothing from the environment: AWS in
    /// their region (else `us-east-1`), or the store at their endpoint. Any
    /// other sign-in is refused.
    pub fn signed_in(address: &str, sign_in: &SignIn) -> Result<S3Bucket, String> {
        match sign_in {
            SignIn::Environment => S3Bucket::new(address),
            SignIn::S3Keys { access_key_id, secret_access_key, session_token, region, endpoint } => {
                sign_in.validate().map_err(|e| format!("{address}: {e}"))?;
                let creds = Credentials {
                    key: access_key_id.clone(),
                    secret: secret_access_key.clone(),
                    token: session_token.clone(),
                };
                let region = region.as_deref().unwrap_or(DEFAULT_REGION);
                S3Bucket::with(address, endpoint.as_deref(), region, Some(creds))
            }
            _ => Err(format!("{address}: an s3:// source signs in from the environment or with its own S3 keys")),
        }
    }

    /// The bucket at `endpoint` (`http://host:port` or `https://host`,
    /// addressed path-style, as RustFS serves), or on AWS when
    /// none is given, read with `creds`, or unsigned without.
    pub fn with(
        address: &str,
        endpoint: Option<&str>,
        region: &str,
        creds: Option<Credentials>,
    ) -> Result<S3Bucket, String> {
        let bad = |why: &str| format!("{address}: {why}");
        let rest = address.strip_prefix("s3://").ok_or_else(|| bad("an S3 source starts s3://"))?;
        let (bucket, prefix) = rest.split_once('/').unwrap_or((rest, ""));
        let prefix = prefix.trim_end_matches('/');
        if !valid_bucket(bucket) {
            return Err(bad("a bucket name is 3 to 63 lower-case letters, digits, dots and hyphens"));
        }
        if !valid_prefix(prefix) {
            return Err(bad("a prefix holds letters, digits, '.', '_', '-' and single '/' between names"));
        }
        if region.is_empty() || !region.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-') {
            return Err(bad(&format!("{region:?} is not a region name")));
        }
        let under = if prefix.is_empty() { String::new() } else { format!("/{prefix}") };
        let (base, host, path) = match endpoint {
            Some(e) => {
                let (scheme, authority) = split_endpoint(e).ok_or_else(|| {
                    bad(&format!("the endpoint {e} is http:// or https:// with a host and port alone"))
                })?;
                (format!("{scheme}://{authority}"), authority, format!("/{bucket}{under}"))
            }
            // A dotted name breaks the bucket's own certificate, so it is
            // addressed path-style.
            None if bucket.contains('.') => {
                let host = format!("s3.{region}.amazonaws.com");
                (format!("https://{host}"), host, format!("/{bucket}{under}"))
            }
            None => {
                let host = format!("{bucket}.s3.{region}.amazonaws.com");
                (format!("https://{host}"), host, under)
            }
        };
        // A signed request is not replayed elsewhere, so no redirect is
        // followed; the bytes are asked for unencoded, as the zoo's own
        // HTTPS transport asks.
        let agent = config_with_timeouts(CONNECT_TIMEOUT, READ_TIMEOUT).max_redirects(0).build().into();
        Ok(S3Bucket { address: address.to_owned(), base, host, path, region: region.to_owned(), creds, agent })
    }

    pub fn address(&self) -> &str {
        &self.address
    }

    /// The URL the file with SHA-256 `hex` is read from.
    pub fn url_of(&self, hex: &str) -> String {
        format!("{}{}/blobs/sha256/{hex}", self.base, self.path)
    }

    /// `method` on the object for `hex`, signed when there are credentials.
    fn request(&self, method: &str, hex: &str, payload: &str) -> Result<(String, Vec<(String, String)>), String> {
        let path = format!("{}/blobs/sha256/{hex}", self.path);
        let url = format!("{}{path}", self.base);
        let Some(creds) = &self.creds else { return Ok((url, Vec::new())) };
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e| e.to_string())?.as_secs();
        let headers = sign(method, creds, &self.region, (&self.host, &path), payload, &[], &amz_date(now))?;
        Ok((url, headers))
    }

    /// Keeps `bytes` in the bucket under their own SHA-256, with one PUT,
    /// and returns that SHA-256.
    pub fn put(&self, bytes: &[u8]) -> Result<Sha256, String> {
        // The payload's SHA-256 is the key's: one hash serves both.
        let sha256 = Sha256::of(bytes);
        let hex = sha256.to_string();
        let (url, headers) = self.request("PUT", &hex, &hex)?;
        let mut req = self.agent.put(&url);
        for (name, value) in headers {
            req = req.header(name, value);
        }
        req.send(bytes).map_err(|e| format!("{url}: {e}"))?;
        Ok(sha256)
    }

    /// The blob under `sha256`, unpacked, as the store keeps it, at most
    /// `max_bytes` and one byte more so the caller's size check fails on a
    /// longer object.
    pub fn get_blob(&self, sha256: &Sha256, max_bytes: u64) -> Result<Vec<u8>, String> {
        let missing = || format!("{}: {}", self.url_of(&sha256.to_string()), ureq::Error::StatusCode(404));
        Keep::get_blob(self, sha256, max_bytes)?.ok_or_else(missing)
    }
}

impl Keep for S3Bucket {
    /// A key the bucket does not hold (404) is a miss.
    fn get_blob(&self, sha256: &Sha256, max_bytes: u64) -> Result<Option<Vec<u8>>, String> {
        let (url, headers) = self.request("GET", &sha256.to_string(), EMPTY_SHA256)?;
        let mut req = self.agent.get(&url);
        for (name, value) in headers {
            req = req.header(name, value);
        }
        let mut resp = match req.call() {
            Ok(resp) => resp,
            Err(ureq::Error::StatusCode(404)) => return Ok(None),
            Err(e) => return Err(format!("{url}: {e}")),
        };
        let mut out = Vec::new();
        let body = resp.body_mut().with_config().reader();
        body.take(max_bytes.saturating_add(1)).read_to_end(&mut out).map_err(|e| format!("{url}: {e}"))?;
        Ok(Some(out))
    }

    fn keep(&self, bytes: &[u8]) -> Result<(), String> {
        self.put(bytes).map(|_| ())
    }
}

impl Transport for S3Bucket {
    fn get(&self, url: &Url, _size: u64) -> Result<Vec<u8>, String> {
        Err(format!("{url}: an S3 source serves a file by its SHA-256, not its address"))
    }

    /// The file, unpacked, as the store keeps it, at most its size and one
    /// byte more so the zoo's size check fails on a longer one.
    fn get_file(&self, _artifact: &Artifact, file: &File) -> Result<Vec<u8>, String> {
        self.get_blob(&file.sha256, file.size)
    }
}

/// Names that need no URI encoding, so the signed path is the sent path.
fn valid_prefix(prefix: &str) -> bool {
    prefix.is_empty()
        || prefix.split('/').all(|part| {
            !part.is_empty()
                && part != "."
                && part != ".."
                && part.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
        })
}

/// `http://host:port` or `https://host` as (scheme, authority), the
/// authority as the Host header carries it: a default port is dropped.
fn split_endpoint(endpoint: &str) -> Option<(&'static str, String)> {
    let (scheme, rest) = if let Some(r) = endpoint.strip_prefix("https://") {
        ("https", r)
    } else {
        ("http", endpoint.strip_prefix("http://")?)
    };
    let authority = rest.strip_suffix('/').unwrap_or(rest);
    if authority.is_empty() || authority.contains(['/', '?', '#', '@']) {
        return None;
    }
    let default = if scheme == "https" { ":443" } else { ":80" };
    Some((scheme, authority.strip_suffix(default).unwrap_or(authority).to_ascii_lowercase()))
}

#[cfg(test)]
mod tests {
    use super::super::transport::{CONNECT_TIMEOUT, READ_TIMEOUT};
    use super::S3Bucket;

    #[test]
    fn the_s3_agent_bounds_each_connect_and_read() {
        let bucket = S3Bucket::with("s3://bucket", None, "us-east-1", None).unwrap();
        let config = bucket.agent.config();
        assert!(
            matches!(config.accept_encoding(), ureq::config::AutoHeaderValue::Provided(v) if v.as_str() == "identity")
        );
        assert_eq!(config.timeouts().resolve, Some(CONNECT_TIMEOUT));
        assert_eq!(config.timeouts().connect, Some(CONNECT_TIMEOUT));
        assert_eq!(config.timeout_per_read(), Some(READ_TIMEOUT));
        // No whole transfer limit, so a slow trickle can still complete.
        assert_eq!(config.timeouts().global, None);
        assert_eq!(config.timeouts().recv_body, None);
        assert_eq!(config.max_redirects(), 0);
    }
}
