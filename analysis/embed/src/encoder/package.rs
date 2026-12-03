use super::*;

pub(super) enum Source<'a> {
    Path(&'a Path),
    Snapshot(&'a bundle::BundleSnapshot),
}

impl Source<'_> {
    pub(super) fn to_model_source(&self) -> Result<ModelSource<'_>, Error> {
        match self {
            Self::Path(dir) => {
                let path = dir
                    .to_str()
                    .ok_or_else(|| Error::new(INVALID_ARGUMENT, format!("{}: not a UTF-8 path", dir.display())))?;
                Ok(ModelSource::Path(turbo_text { ptr: path.as_ptr().cast(), len: path.len() as u64 }))
            }
            Self::Snapshot(snapshot) => Ok(ModelSource::Snapshot(snapshot)),
        }
    }
}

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
        Self::open_package_inner(Source::Path(dir), o, verified)
    }

    /// Open a package on the device selected in `o` using the captured
    /// manifest and directory. Retained weights must match the snapshot and
    /// selected artifact. Other files are read from the captured directory
    /// and verified against the captured manifest.
    pub fn open_package_from_bundle(
        snapshot: &bundle::BundleSnapshot,
        o: &EncoderOptions,
        verified: Option<bundle::VerifiedWeights>,
    ) -> Result<Encoder, Error> {
        Self::open_package_inner(Source::Snapshot(snapshot), o, verified)
    }

    fn open_package_inner(
        source: Source<'_>,
        o: &EncoderOptions,
        verified: Option<bundle::VerifiedWeights>,
    ) -> Result<Encoder, Error> {
        Self::open_with_verified(source, o, verified).map_err(|err| {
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
