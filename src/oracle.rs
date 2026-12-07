//! External oracle provenance, sanitization, and held-out leakage boundaries.
//!
//! Basis: `OracleSource`, `Observation<K, L>`, `HeldOutBoundary<K>`, `Sanitizer<K, L>`.
//! Tightness: raw model self-predictions are unrepresentable in `OracleSource`.

use crate::error::BclrError;

/// Provenance of an external ground-truth supervision signal.
///
/// Raw model self-predictions are intentionally excluded from this sum type so
/// self-reinforcing drift cannot enter the quarantine ledger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OracleSource {
    /// Implicit behavioral correction (e.g. refusal, cancellation, or undo followed by user action).
    UserCorrection,
    /// Verified supervision distilled from a higher-tier teacher or oracle.
    TeacherDistillation,
    /// Explicit human-authored label from a review dashboard or curated import.
    ExplicitLabel,
}

/// A single external supervision record ready for validation and ledger ingestion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Observation<K, L> {
    /// Canonical input key (for example normalized phrase or feature signature).
    pub key: K,
    /// Verified target label.
    pub label: L,
    /// Provenance of this supervision signal.
    pub source: OracleSource,
}

impl<K, L> Observation<K, L> {
    /// Construct a new external oracle observation.
    pub const fn new(key: K, label: L, source: OracleSource) -> Self {
        Self { key, label, source }
    }
}

/// Boundary predicate protecting frozen held-out benchmarks and calibration sets.
///
/// Any observation whose key satisfies `is_held_out` is rejected with
/// [`BclrError::HeldOutLeakage`] before it can enter episodic recall or training.
pub trait HeldOutBoundary<K> {
    /// Return `true` if `key` overlaps any frozen benchmark or calibration set.
    fn is_held_out(&self, key: &K) -> bool;
}

/// Stateless boundary validating and scrubbing incoming observations (PII, syntax, arity).
pub trait Sanitizer<K, L> {
    /// Normalize or scrub `obs`, or reject it with [`BclrError::SanitizationRejected`].
    fn sanitize(&self, obs: Observation<K, L>) -> Result<Observation<K, L>, BclrError>;
}
