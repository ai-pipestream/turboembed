//! The bound on the encoder layers one pass of a
//! [`WordEncoder`](crate::words::WordEncoder) reads, checked when the
//! encoder opens and again when a head group asks for more taps.

use turbo::status::{Error, INVALID_ARGUMENT, Result, UNSUPPORTED_OPTION};

pub(crate) fn validate_taps(layers: u32, max_layers: u32, max_batch: u32) -> Result<()> {
    if layers > 1 && max_layers == 0 {
        return Err(Error::new(UNSUPPORTED_OPTION, "static_embedding has no encoder layers"));
    }
    if layers > 1 && (layers > max_layers || layers > max_batch) {
        return Err(Error::new(INVALID_ARGUMENT, format!("{layers} layers: 1 to {}", max_layers.min(max_batch))));
    }
    Ok(())
}

/// What bounds the encoder layers one pass of a [`WordEncoder`](crate::words::WordEncoder) reads.
#[derive(Clone, Copy, Debug)]
pub struct TapLimits {
    max_layers: u32,
    max_batch: u32,
}

impl TapLimits {
    pub(crate) fn new(max_layers: u32, max_batch: u32) -> TapLimits {
        TapLimits { max_layers, max_batch }
    }

    /// Whether one pass can read `taps` encoder layers.
    pub fn check(&self, taps: u32) -> Result<()> {
        validate_taps(taps, self.max_layers, self.max_batch)
    }
}
