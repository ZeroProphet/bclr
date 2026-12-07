//! Pure dual-speed consolidation and circuit-breaker state machine.
//!
//! Basis: `RunId`, `GateFailure`, `GateVerdict`, `CircuitBreakerConfig`,
//! `CircuitBreaker<M>`, `ConsolidationPhase<M>`, `RuntimeConfig`, `Event`, `Effect`,
//! and `BclrRuntime<K, L, M>`.
//!
//! Orthogonality: `BclrRuntime::step` performs pure state transitions and emits
//! declarative [`Effect`] values. It never executes I/O, reads clocks, or spawns tasks.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::num::{NonZeroU64, NonZeroUsize};

use crate::error::BclrError;
use crate::ledger::QuarantineLedger;
use crate::oracle::{HeldOutBoundary, Observation, Sanitizer};

/// Monotonic identifier for a single slow-path consolidation run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RunId(u64);

impl RunId {
    /// Construct a `RunId` from its raw integer value.
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Return the underlying integer identifier.
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Return the next sequential `RunId` (saturating at `u64::MAX`).
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

/// Specific reason a candidate failed the frozen benchmark gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GateFailure {
    /// Candidate regressed on the frozen held-out evaluation suite.
    RegressionOnHeldOut,
    /// Candidate failed an isolated end-to-end execution/task suite.
    TaskSuiteFailed,
    /// Candidate produced no eligible calibration checkpoint.
    CalibrationIneligible,
}

/// Binary decision returned by a [`crate::ports::FrozenBenchmarkGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateVerdict {
    /// Candidate satisfied all frozen gates and may be promoted.
    Pass,
    /// Candidate failed a frozen gate and must be discarded.
    Fail(GateFailure),
}

/// Validated rational threshold parameters for [`CircuitBreaker`].
///
/// Invariant: `max_error_numerator <= max_error_denominator.get()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CircuitBreakerConfig {
    min_samples: NonZeroU64,
    max_error_numerator: u64,
    max_error_denominator: NonZeroU64,
}

impl CircuitBreakerConfig {
    /// Construct a validated circuit-breaker configuration.
    ///
    /// Example: `min_samples = 8`, `max_error_numerator = 35`, `max_error_denominator = 100`
    /// triggers rollback when at least 8 proposals have been evaluated and the failure
    /// ratio strictly exceeds `35 / 100`.
    pub fn new(
        min_samples: NonZeroU64,
        max_error_numerator: u64,
        max_error_denominator: NonZeroU64,
    ) -> Result<Self, BclrError> {
        if max_error_numerator > max_error_denominator.get() {
            return Err(BclrError::InvalidConfig(
                "max_error_numerator must not exceed max_error_denominator",
            ));
        }
        Ok(Self {
            min_samples,
            max_error_numerator,
            max_error_denominator,
        })
    }

    /// Minimum number of online samples required before rollback can trigger.
    pub const fn min_samples(&self) -> NonZeroU64 {
        self.min_samples
    }

    /// Numerator of the maximum tolerated online failure ratio.
    pub const fn max_error_numerator(&self) -> u64 {
        self.max_error_numerator
    }

    /// Denominator of the maximum tolerated online failure ratio.
    pub const fn max_error_denominator(&self) -> NonZeroU64 {
        self.max_error_denominator
    }
}

/// Online quality monitor guarding an auto-promoted model with automatic rollback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CircuitBreaker<M> {
    config: CircuitBreakerConfig,
    active: M,
    fallback: Option<M>,
    evaluated: u64,
    failures: u64,
}

impl<M> CircuitBreaker<M> {
    /// Create a circuit breaker anchored on an immutable `baseline` model.
    pub const fn new(config: CircuitBreakerConfig, baseline: M) -> Self {
        Self {
            config,
            active: baseline,
            fallback: None,
            evaluated: 0,
            failures: 0,
        }
    }

    /// Currently active model identifier.
    pub const fn active(&self) -> &M {
        &self.active
    }

    /// Prior safe model available for rollback, if the active model was auto-promoted.
    pub const fn fallback(&self) -> Option<&M> {
        self.fallback.as_ref()
    }

    /// Total online proposals evaluated on the active model.
    pub const fn evaluated(&self) -> u64 {
        self.evaluated
    }

    /// Total rejected, cancelled, or immediately undone proposals on the active model.
    pub const fn failures(&self) -> u64 {
        self.failures
    }

    /// Promote `candidate` to active, preserving the previous active model as `fallback`.
    pub fn promote(&mut self, candidate: M) {
        let previous = core::mem::replace(&mut self.active, candidate);
        self.fallback = Some(previous);
        self.evaluated = 0;
        self.failures = 0;
    }

    /// Record one online feedback outcome and return `Some(rollback_target)` if tripped.
    pub fn record(&mut self, accepted: bool) -> Option<M>
    where
        M: Clone,
    {
        self.evaluated = self.evaluated.saturating_add(1);
        if !accepted {
            self.failures = self.failures.saturating_add(1);
        }
        if self.should_rollback() {
            let target = self.fallback.take()?;
            self.active = target.clone();
            self.evaluated = 0;
            self.failures = 0;
            Some(target)
        } else {
            None
        }
    }

    /// Semantic predicate: `true` iff a fallback exists, sample minimum is reached,
    /// and `failures / evaluated > max_error_numerator / max_error_denominator`.
    pub const fn should_rollback(&self) -> bool {
        if self.fallback.is_none() || self.evaluated < self.config.min_samples.get() {
            return false;
        }
        let lhs = (self.failures as u128) * (self.config.max_error_denominator.get() as u128);
        let rhs = (self.evaluated as u128) * (self.config.max_error_numerator as u128);
        lhs > rhs
    }
}

/// Tight sum type representing the slow-path consolidation lifecycle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConsolidationPhase<M> {
    /// No background consolidation run is active.
    Idle,
    /// A fresh-weight training job is running on a frozen ledger snapshot.
    Training {
        /// Identifier of the active training run.
        run_id: RunId,
        /// Number of consistent ledger entries included in the training snapshot.
        snapshot_size: usize,
    },
    /// A freshly trained candidate is being evaluated against the frozen benchmark gate.
    Benchmarking {
        /// Identifier of the active benchmark run.
        run_id: RunId,
        /// Candidate model awaiting gate approval.
        candidate: M,
    },
}

impl<M> ConsolidationPhase<M> {
    /// Human-readable phase name for structured transition diagnostics.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Training { .. } => "training",
            Self::Benchmarking { .. } => "benchmarking",
        }
    }
}

/// Configuration for [`BclrRuntime`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeConfig {
    /// Minimum unconsolidated consistent observations required to trigger slow-path training.
    pub min_pending_examples: NonZeroUsize,
    /// Online circuit-breaker threshold parameters.
    pub circuit_breaker: CircuitBreakerConfig,
}

/// Pure input events accepted by [`BclrRuntime::step`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event<K, L, M> {
    /// Ingest one external oracle observation (fast-path episodic update + ledger join).
    Observe(Observation<K, L>),
    /// Host idle signal asking whether pending supervision warrants slow-path consolidation.
    IdleTick,
    /// Host reports that fresh-weight training for `run_id` produced `candidate`.
    TrainingFinished {
        /// Active run identifier.
        run_id: RunId,
        /// Newly trained candidate model.
        candidate: M,
    },
    /// Host reports that training for `run_id` failed or was cancelled.
    TrainingFailed {
        /// Active run identifier.
        run_id: RunId,
    },
    /// Host reports the frozen benchmark verdict for `run_id`.
    BenchmarkFinished {
        /// Active run identifier.
        run_id: RunId,
        /// Pass or fail verdict from the frozen gate.
        verdict: GateVerdict,
    },
    /// Host reports whether an online proposal from the active model was accepted.
    OnlineFeedback {
        /// `true` when accepted; `false` when cancelled, rejected, or immediately undone.
        accepted: bool,
    },
}

/// Declarative host effects emitted by [`BclrRuntime::step`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Effect<K, L, M> {
    /// Atomically synchronize the fast-path episodic store with poison-free entries.
    SyncEpisodic(BTreeMap<K, L>),
    /// Launch a fresh-weight slow-path training run on `dataset`.
    StartTraining {
        /// Assigned run identifier.
        run_id: RunId,
        /// Snapshot of consistent `(key, label)` pairs.
        dataset: Vec<(K, L)>,
    },
    /// Evaluate `candidate` against `baseline` on the frozen benchmark gate.
    StartBenchmark {
        /// Active run identifier.
        run_id: RunId,
        /// Currently active baseline model.
        baseline: M,
        /// Freshly trained candidate model.
        candidate: M,
    },
    /// Activate a candidate model that passed every frozen gate.
    ActivateModel {
        /// Verified candidate model.
        model: M,
    },
    /// Roll back to `to` after the online circuit breaker tripped.
    RollbackModel {
        /// Prior known-good fallback model.
        to: M,
    },
}

/// Pure, effect-free Bounded Continual Learning state machine.
///
/// Ownership and effect boundary: callers feed [`Event`] values into
/// [`BclrRuntime::step`] and execute the returned [`Effect`] list through their own
/// [`crate::ports`] adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BclrRuntime<K, L, M> {
    config: RuntimeConfig,
    ledger: QuarantineLedger<K, L>,
    phase: ConsolidationPhase<M>,
    breaker: CircuitBreaker<M>,
    next_run_id: RunId,
}

impl<K, L, M> BclrRuntime<K, L, M> {
    /// Create a new BCLR runtime anchored on an immutable `baseline` model.
    pub const fn new(config: RuntimeConfig, baseline: M) -> Self {
        Self {
            config,
            ledger: QuarantineLedger::new(),
            phase: ConsolidationPhase::Idle,
            breaker: CircuitBreaker::new(config.circuit_breaker, baseline),
            next_run_id: RunId::new(1),
        }
    }

    /// Inspect the quarantine ledger.
    pub const fn ledger(&self) -> &QuarantineLedger<K, L> {
        &self.ledger
    }

    /// Inspect the current consolidation phase.
    pub const fn phase(&self) -> &ConsolidationPhase<M> {
        &self.phase
    }

    /// Inspect the online circuit breaker.
    pub const fn circuit_breaker(&self) -> &CircuitBreaker<M> {
        &self.breaker
    }

    /// Currently active model identifier.
    pub const fn active_model(&self) -> &M {
        self.breaker.active()
    }

    /// Semantic predicate: `true` when idle and enough consistent updates await consolidation.
    pub const fn is_ready_to_consolidate(&self) -> bool {
        matches!(self.phase, ConsolidationPhase::Idle)
            && self.ledger.unconsolidated_updates() >= self.config.min_pending_examples.get()
    }

    /// Advance the pure state machine by one [`Event`] and emit declarative [`Effect`]s.
    pub fn step(
        &mut self,
        event: Event<K, L, M>,
        sanitizer: &impl Sanitizer<K, L>,
        held_out: &impl HeldOutBoundary<K>,
    ) -> Result<Vec<Effect<K, L, M>>, BclrError>
    where
        K: Ord + Clone,
        L: PartialEq + Clone,
        M: Clone,
    {
        match event {
            Event::Observe(obs) => {
                let clean = sanitizer.sanitize(obs)?;
                if held_out.is_held_out(&clean.key) {
                    return Err(BclrError::HeldOutLeakage);
                }
                let _ = self.ledger.observe(clean.key, clean.label);
                Ok(vec![Effect::SyncEpisodic(
                    self.ledger.consistent_snapshot(),
                )])
            }
            Event::IdleTick => {
                if !self.is_ready_to_consolidate() {
                    return Ok(Vec::new());
                }
                let snapshot = self.ledger.consistent_snapshot();
                if snapshot.is_empty() {
                    return Ok(Vec::new());
                }
                let dataset: Vec<(K, L)> = snapshot.into_iter().collect();
                let run_id = self.next_run_id;
                self.next_run_id = run_id.next();
                self.phase = ConsolidationPhase::Training {
                    run_id,
                    snapshot_size: dataset.len(),
                };
                self.ledger.mark_consolidated();
                Ok(vec![Effect::StartTraining { run_id, dataset }])
            }
            Event::TrainingFinished { run_id, candidate } => {
                let expected = match self.phase {
                    ConsolidationPhase::Training { run_id: active, .. } => active,
                    _ => {
                        return Err(BclrError::InvalidTransition {
                            phase: self.phase.name(),
                            event: "training_finished",
                        });
                    }
                };
                if run_id != expected {
                    return Err(BclrError::RunIdMismatch {
                        expected,
                        actual: run_id,
                    });
                }
                let baseline = self.breaker.active().clone();
                self.phase = ConsolidationPhase::Benchmarking {
                    run_id,
                    candidate: candidate.clone(),
                };
                Ok(vec![Effect::StartBenchmark {
                    run_id,
                    baseline,
                    candidate,
                }])
            }
            Event::TrainingFailed { run_id } => {
                let expected = match self.phase {
                    ConsolidationPhase::Training { run_id: active, .. } => active,
                    _ => {
                        return Err(BclrError::InvalidTransition {
                            phase: self.phase.name(),
                            event: "training_failed",
                        });
                    }
                };
                if run_id != expected {
                    return Err(BclrError::RunIdMismatch {
                        expected,
                        actual: run_id,
                    });
                }
                self.phase = ConsolidationPhase::Idle;
                Ok(Vec::new())
            }
            Event::BenchmarkFinished { run_id, verdict } => {
                let candidate = match &self.phase {
                    ConsolidationPhase::Benchmarking {
                        run_id: active,
                        candidate,
                    } => {
                        if run_id != *active {
                            return Err(BclrError::RunIdMismatch {
                                expected: *active,
                                actual: run_id,
                            });
                        }
                        candidate.clone()
                    }
                    _ => {
                        return Err(BclrError::InvalidTransition {
                            phase: self.phase.name(),
                            event: "benchmark_finished",
                        });
                    }
                };
                self.phase = ConsolidationPhase::Idle;
                match verdict {
                    GateVerdict::Pass => {
                        self.breaker.promote(candidate.clone());
                        Ok(vec![Effect::ActivateModel { model: candidate }])
                    }
                    GateVerdict::Fail(_) => Ok(Vec::new()),
                }
            }
            Event::OnlineFeedback { accepted } => {
                if let Some(target) = self.breaker.record(accepted) {
                    Ok(vec![Effect::RollbackModel { to: target }])
                } else {
                    Ok(Vec::new())
                }
            }
        }
    }
}
