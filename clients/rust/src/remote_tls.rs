//! TLS and mutual-TLS endpoint configuration, and the crypto provider rule.
//!
//! The `tls` feature names no rustls crypto provider. A TLS endpoint builds
//! when the application installed a process default, or when `tls-aws-lc` or
//! `tls-ring` compiled one into tonic. Otherwise it is refused here, before
//! tonic reaches rustls's own selection, which panics without a provider.
//! A provider feature another crate enables on tonic directly is not seen
//! from here, so such a build installs a process default.

use tonic::transport::{Certificate, ClientTlsConfig, Endpoint, Identity};

use crate::error::{ClientError, Result};
use crate::remote::RemoteTlsConfig;

/// Applies `tls` to `endpoint`, or names why TLS cannot be configured.
pub(crate) fn apply(endpoint: Endpoint, tls: &RemoteTlsConfig) -> Result<Endpoint> {
    require_provider()?;
    let mut config = ClientTlsConfig::new().ca_certificate(Certificate::from_pem(tls.server_ca_pem.clone()));
    if let Some(domain) = &tls.domain_name {
        config = config.domain_name(domain.clone());
    }
    if let Some((cert, key)) = &tls.client_identity_pem {
        config = config.identity(Identity::from_pem(cert.clone(), key.clone()));
    }
    endpoint.tls_config(config).map_err(|e| ClientError::InvalidArgument(format!("invalid TLS configuration: {e}")))
}

/// True when this build compiled a provider into tonic.
const fn provider_compiled_in() -> bool {
    cfg!(any(feature = "tls-aws-lc", feature = "tls-ring"))
}

fn require_provider() -> Result<()> {
    if provider_compiled_in() || rustls::crypto::CryptoProvider::get_default().is_some() {
        return Ok(());
    }
    Err(ClientError::InvalidArgument(
        "TLS needs a rustls crypto provider: install a process default \
         (`CryptoProvider::install_default`), or enable the `tls-aws-lc` or `tls-ring` feature"
            .into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tls() -> RemoteTlsConfig {
        RemoteTlsConfig { server_ca_pem: Vec::new(), client_identity_pem: None, domain_name: None }
    }

    fn endpoint() -> Endpoint {
        Endpoint::from_static("https://kserve.example:9000")
    }

    /// No test in this binary installs a process default, so the outcome
    /// follows from the compiled features alone.
    #[test]
    fn a_tls_endpoint_needs_a_provider() {
        let built = apply(endpoint(), &tls());
        if provider_compiled_in() {
            assert!(built.is_ok(), "a compiled-in provider serves TLS: {:?}", built.err());
            return;
        }
        let ClientError::InvalidArgument(message) = built.expect_err("no provider is available") else {
            panic!("the missing provider is an argument error");
        };
        assert!(message.contains("rustls crypto provider"), "{message}");
        assert!(message.contains("tls-aws-lc"), "{message}");
    }
}
