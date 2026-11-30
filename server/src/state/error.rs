//! Structured model-load error reporting for `LoadBundle` and startup loads.

use crate::api::Failure;
use crate::status::describe;

/// A structured failure from loading a model or creating its sessions,
/// preserving the turbo status code, field index, and field name table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LoadError {
    pub model: String,
    pub call: &'static str,
    pub failure: Failure,
    pub fields: &'static [&'static str],
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "model {}: {}: {}", self.model, self.call, describe(&self.failure, self.fields))
    }
}

impl LoadError {
    /// Converts the load failure to its mapped gRPC Status with `turbo-code`
    /// and `turbo-field` trailing metadata.
    pub fn to_status(&self) -> tonic::Status {
        let msg = format!("model {}: {}: {}", self.model, self.call, self.failure.message);
        crate::status::to_status(&Failure::new(self.failure.code, self.failure.field, msg), self.fields)
    }
}
