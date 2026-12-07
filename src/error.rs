//! Algebraic domain errors for `bclr`.

use core::fmt;

use crate::runtime::RunId;

/// Recoverable domain failures returned by pure BCLR transitions and constructors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BclrError {
    /// A configuration invariant was violated during construction.
    InvalidConfig(&'static str),
    /// An observation key overlapped with the frozen held-out evaluation boundary.
    HeldOutLeakage,
    /// A host sanitizer rejected an observation (for example PII or invalid shape).
    SanitizationRejected(&'static str),
    /// An event is illegal in the current consolidation phase.
    InvalidTransition {
        /// Name of the current consolidation phase.
        phase: &'static str,
        /// Name of the rejected event.
        event: &'static str,
    },
    /// A completion event carried a [`RunId`] that does not match the active run.
    RunIdMismatch {
        /// The active run identifier expected by the runtime.
        expected: RunId,
        /// The mismatched run identifier supplied by the event.
        actual: RunId,
    },
}

impl fmt::Display for BclrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid BCLR configuration: {msg}"),
            Self::HeldOutLeakage => write!(f, "observation overlaps frozen held-out boundary"),
            Self::SanitizationRejected(reason) => write!(f, "observation rejected: {reason}"),
            Self::InvalidTransition { phase, event } => {
                write!(f, "invalid transition: event '{event}' in phase '{phase}'")
            }
            Self::RunIdMismatch { expected, actual } => {
                write!(
                    f,
                    "run id mismatch: expected {}, got {}",
                    expected.as_u64(),
                    actual.as_u64()
                )
            }
        }
    }
}

impl core::error::Error for BclrError {}
