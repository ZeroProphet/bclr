//! Host adapter traits separating pure BCLR algebra from concrete execution.
//!
//! `bclr` provides no concrete implementations of these traits. Host applications
//! (for example `lispm-llm` or `writingwell-core`) implement them to bridge
//! declarative [`crate::runtime::Effect`] values to storage, trainers, and evaluators.

use alloc::collections::BTreeMap;

use crate::runtime::{GateVerdict, RunId};

/// Fast-path atomic store backing immediate episodic recall without reloading model weights.
pub trait EpisodicStore<K, L> {
    /// Host persistence error type.
    type Error;

    /// Atomically replace the active episodic table with `entries`.
    fn sync(&mut self, entries: &BTreeMap<K, L>) -> Result<(), Self::Error>;

    /// Look up an exact episodic override for `key`.
    fn lookup(&self, key: &K) -> Option<&L>;
}

/// Slow-path trainer that produces a candidate model from fresh weights.
///
/// Implementations should not mutate the active baseline in place.
pub trait FreshTrainer<K, L, M> {
    /// Host training error type.
    type Error;

    /// Train a fresh candidate model for `run_id` using the snapshot `dataset`.
    fn train_fresh(&mut self, run_id: RunId, dataset: &[(K, L)]) -> Result<M, Self::Error>;
}

/// Frozen benchmark evaluator deciding whether a candidate may replace `baseline`.
pub trait FrozenBenchmarkGate<M> {
    /// Host evaluation error type.
    type Error;

    /// Evaluate `candidate` against `baseline` on immutable held-out suites.
    fn evaluate(
        &mut self,
        run_id: RunId,
        baseline: &M,
        candidate: &M,
    ) -> Result<GateVerdict, Self::Error>;
}

/// Model activation and rollback boundary owned by the host runtime.
pub trait ModelRegistry<M> {
    /// Host activation error type.
    type Error;

    /// Activate a verified model artifact.
    fn activate(&mut self, model: &M) -> Result<(), Self::Error>;
}
