use super::*;

impl Encoder {
    /// Open a package's sealed core bundle, translating a missing backend
    /// artifact or unsupported backend capability into `UNSUPPORTED_OPTION`
    /// naming the requested backend.
    pub fn open_package(dir: &Path, o: &EncoderOptions) -> Result<Encoder, Error> {
        Self::open_package_with_verified(dir, o, None)
    }

    /// Open a package, consuming its already verified raw weights when supplied.
    pub fn open_package_with_verified(
        dir: &Path,
        o: &EncoderOptions,
        verified: Option<bundle::VerifiedWeights>,
    ) -> Result<Encoder, Error> {
        Self::open_package_inner(dir, o, verified, None)
    }

    /// Open a package using the checked bundle manifest and any retained weights.
    pub fn open_package_from_bundle(
        dir: &Path,
        o: &EncoderOptions,
        bundle: &bundle::Bundle,
        verified: Option<bundle::VerifiedWeights>,
    ) -> Result<Encoder, Error> {
        Self::open_package_inner(dir, o, verified, Some(bundle))
    }

    fn open_package_inner(
        dir: &Path,
        o: &EncoderOptions,
        verified: Option<bundle::VerifiedWeights>,
        checked_bundle: Option<&bundle::Bundle>,
    ) -> Result<Encoder, Error> {
        Self::open_with_verified(dir, o, verified, checked_bundle).map_err(|err| {
            if matches!(err.code, BUNDLE_NO_ARTIFACT | UNSUPPORTED) {
                let backend = match &o.device {
                    Device::Cpu => Some("cpu"),
                    Device::Backend(b) => Some(b.as_str()),
                    Device::Index(_) | Device::Select => None,
                };
                let msg = match backend {
                    Some(b) if !err.message.contains(b) => format!("backend {b}: {}", err.message),
                    _ => err.message,
                };
                Error::new(UNSUPPORTED_OPTION, msg)
            } else {
                err
            }
        })
    }
}
