//! Ops the analysis crates run on a device from Rust, outside the C
//! backend table: the taggers' recurrences (#860) and SPLADE's masked
//! language model head (#2612) reach a GPU here instead of through a new
//! model family.
//!
//! Each op has the shape of its CPU form and the same refusals; a device
//! the library was built without, or one that is not there, is refused when
//! the op is made, never answered on the CPU. CUDA's LSTM is
//! core/cuda/lstm.cu and its MLM head is core/cuda/mlm.cu; Level Zero's
//! LSTM is in core/src/levelzero/lstm.rs, on kernels in
//! core/levelzero/encoder.cl; Metal's LSTM is in core/metal/backend.mm, on
//! kernels in kernels.metal.

#[cfg(feature = "cuda")]
mod cuda_gliner;
#[cfg(feature = "cuda")]
mod cuda_gliner2;
#[cfg(feature = "cuda")]
mod cuda_glirel;
#[cfg(feature = "cuda")]
mod cuda_heads;
#[cfg(feature = "cuda")]
mod cuda_lstm;
#[cfg(feature = "cuda")]
mod cuda_mlm;
pub mod gliner;
pub mod gliner2;
pub mod glirel;
mod gpu;
pub mod lstm;
#[cfg(feature = "metal")]
mod metal_lstm;
pub mod mlm;
mod span_common;

use crate::status::{Error, INVALID_ARGUMENT, Result};

/// What an op computes in: MODEL in F32 throughout; FASTEST with its
/// weights in F16 and its sums and state in F32, held to no bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Model,
    Fastest,
}

/// Where an op runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    /// The CPU's packed kernels, the reference every device is held to.
    Cpu,
    /// An NVIDIA GPU, by CUDA ordinal.
    Cuda(u32),
    /// An Intel GPU, by the levelzero backend's ordinal.
    LevelZero(u32),
    /// An Apple GPU, by the metal backend's ordinal.
    Metal(u32),
}

impl Device {
    /// `cpu`, `cuda`, `levelzero` or `metal` (ordinal 0), or `cuda:N`,
    /// `levelzero:N` or `metal:N`, as TURBO_TEST_DEVICE names a device.
    pub fn parse(name: &str) -> Result<Device> {
        let bad = || {
            let message =
                format!("device {name:?}: expected cpu, cuda, cuda:N, levelzero, levelzero:N, metal or metal:N");
            Error::new(INVALID_ARGUMENT, message)
        };
        match name.split_once(':') {
            None if name == "cpu" => Ok(Device::Cpu),
            None if name == "cuda" => Ok(Device::Cuda(0)),
            None if name == "levelzero" => Ok(Device::LevelZero(0)),
            None if name == "metal" => Ok(Device::Metal(0)),
            Some(("cuda", n)) => n.parse().map(Device::Cuda).map_err(|_| bad()),
            Some(("levelzero", n)) => n.parse().map(Device::LevelZero).map_err(|_| bad()),
            Some(("metal", n)) => n.parse().map(Device::Metal).map_err(|_| bad()),
            _ => Err(bad()),
        }
    }

    /// The backend's name, as `turbo_version` lists it.
    pub fn backend(self) -> &'static str {
        match self {
            Device::Cpu => "cpu",
            Device::Cuda(_) => "cuda",
            Device::LevelZero(_) => "levelzero",
            Device::Metal(_) => "metal",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Device;

    #[test]
    fn names_parse() {
        assert_eq!(Device::parse("cpu").unwrap(), Device::Cpu);
        assert_eq!(Device::parse("cuda").unwrap(), Device::Cuda(0));
        assert_eq!(Device::parse("cuda:3").unwrap(), Device::Cuda(3));
        assert_eq!(Device::parse("levelzero").unwrap(), Device::LevelZero(0));
        assert_eq!(Device::parse("levelzero:1").unwrap(), Device::LevelZero(1));
        assert_eq!(Device::parse("metal").unwrap(), Device::Metal(0));
        assert_eq!(Device::parse("metal:1").unwrap(), Device::Metal(1));
        for bad in ["", "gpu", "cuda:", "cuda:x", "cpu:0", "cuda:-1"] {
            assert!(Device::parse(bad).is_err(), "{bad:?} parsed");
        }
    }
}
