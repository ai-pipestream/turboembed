use super::*;

impl Encoder {
    /// Open a package's sealed core bundle, translating a missing backend
    /// artifact or unsupported backend capability into `UNSUPPORTED_OPTION`
    /// naming the requested backend.
    pub fn open_package(dir: &Path, o: &EncoderOptions) -> Result<Encoder, Error> {
        Self::open_package_with_verified(dir, o, None)
    }

    /// Open a package using its verified bundle identity and available weight snapshot.
    pub fn open_package_with_verified(
        dir: &Path,
        o: &EncoderOptions,
        verified: Option<bundle::VerifiedBundle>,
    ) -> Result<Encoder, Error> {
        Self::open_with_verified(dir, o, verified).map_err(|err| {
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
