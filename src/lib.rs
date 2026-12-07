//! `bclr`: Bounded Continual Learning Runtime.
//!
//! Pure, zero-dependency, `#![no_std]` (`alloc`) abstractions for safe dual-speed
//! continual learning:
//! - [`ledger`]: poison-resistant join-semilattice quarantine ledger
//! - [`oracle`]: external oracle provenance, sanitization, and held-out leakage guard
//! - [`runtime`]: pure dual-speed consolidation and online circuit-breaker state machine
//! - [`ports`]: host adapter traits (`EpisodicStore`, `FreshTrainer`, `FrozenBenchmarkGate`, `ModelRegistry`)
//! - [`error`]: algebraic error types

#![no_std]
#![deny(missing_docs)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod error;
pub mod ledger;
pub mod oracle;
pub mod ports;
pub mod runtime;

pub use error::BclrError;
pub use ledger::{JoinSemilattice, QuarantineCell, QuarantineLedger};
pub use oracle::{HeldOutBoundary, Observation, OracleSource, Sanitizer};
pub use ports::{EpisodicStore, FreshTrainer, FrozenBenchmarkGate, ModelRegistry};
pub use runtime::{
    BclrRuntime, CircuitBreaker, CircuitBreakerConfig, ConsolidationPhase, Effect, Event,
    GateFailure, GateVerdict, RunId, RuntimeConfig,
};

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec::Vec;
    use core::num::{NonZeroU64, NonZeroUsize};

    use super::*;

    struct IdentitySanitizer;

    impl Sanitizer<String, String> for IdentitySanitizer {
        fn sanitize(
            &self,
            obs: Observation<String, String>,
        ) -> Result<Observation<String, String>, BclrError> {
            if obs.key.is_empty() {
                return Err(BclrError::SanitizationRejected("empty key"));
            }
            Ok(obs)
        }
    }

    struct FrozenSet {
        held_out_key: &'static str,
    }

    impl HeldOutBoundary<String> for FrozenSet {
        fn is_held_out(&self, key: &String) -> bool {
            key == self.held_out_key
        }
    }

    fn make_runtime() -> Result<BclrRuntime<String, String, &'static str>, BclrError> {
        let min_samples = NonZeroU64::new(4).ok_or(BclrError::InvalidConfig("min_samples"))?;
        let denom = NonZeroU64::new(100).ok_or(BclrError::InvalidConfig("denom"))?;
        let min_pending = NonZeroUsize::new(2).ok_or(BclrError::InvalidConfig("min_pending"))?;
        let cb = CircuitBreakerConfig::new(min_samples, 35, denom)?;
        Ok(BclrRuntime::new(
            RuntimeConfig {
                min_pending_examples: min_pending,
                circuit_breaker: cb,
            },
            "baseline-v1",
        ))
    }

    // Law: QuarantineCell::join is commutative, associative, and absorbs conflicts into Conflicted.
    #[test]
    fn quarantine_cell_satisfies_semilattice_laws() {
        let a = QuarantineCell::consistent("save-buffer");
        let b = QuarantineCell::consistent("save-buffer");
        let c = QuarantineCell::consistent("find-file");
        let top: QuarantineCell<&str> = QuarantineCell::Conflicted;

        // Commutativity
        assert_eq!(a.join(&b), b.join(&a));
        assert_eq!(a.join(&c), c.join(&a));
        assert_eq!(a.join(&top), top.join(&a));

        // Associativity
        assert_eq!(a.join(&b).join(&c), a.join(&b.join(&c)));
        assert_eq!(a.join(&c).join(&top), a.join(&c.join(&top)));

        // Absorbing top
        assert_eq!(a.join(&c), QuarantineCell::Conflicted);
        assert_eq!(top.join(&a), QuarantineCell::Conflicted);
        assert_eq!(top.join(&top), QuarantineCell::Conflicted);
    }

    #[test]
    fn conflicting_observations_are_expunged_from_consistent_snapshot() {
        let mut ledger = QuarantineLedger::new();
        ledger.observe("open notes", "find-file");
        assert_eq!(ledger.consistent_snapshot().len(), 1);

        ledger.observe("open notes", "kill-buffer");
        assert_eq!(ledger.conflicted_count(), 1);
        assert!(ledger.consistent_snapshot().is_empty());
    }

    #[test]
    fn held_out_boundary_prevents_benchmark_leakage() -> Result<(), BclrError> {
        let mut rt = make_runtime()?;
        let held = FrozenSet {
            held_out_key: "frozen prompt",
        };
        let err = rt.step(
            Event::Observe(Observation::new(
                String::from("frozen prompt"),
                String::from("save-buffer"),
                OracleSource::UserCorrection,
            )),
            &IdentitySanitizer,
            &held,
        );
        assert_eq!(err, Err(BclrError::HeldOutLeakage));
        assert!(rt.ledger().is_empty());
        Ok(())
    }

    #[test]
    fn full_dual_speed_consolidation_gate_and_circuit_breaker_rollback() -> Result<(), BclrError> {
        let mut rt = make_runtime()?;
        let held = FrozenSet {
            held_out_key: "never-leak",
        };

        // 1. Two external oracle observations sync episodic recall immediately.
        let e1 = rt.step(
            Event::Observe(Observation::new(
                String::from("preserve edits"),
                String::from("save-buffer"),
                OracleSource::UserCorrection,
            )),
            &IdentitySanitizer,
            &held,
        )?;
        assert_eq!(e1.len(), 1);
        assert!(!rt.is_ready_to_consolidate());

        let _ = rt.step(
            Event::Observe(Observation::new(
                String::from("split pane"),
                String::from("split-window-right"),
                OracleSource::TeacherDistillation,
            )),
            &IdentitySanitizer,
            &held,
        )?;
        assert!(rt.is_ready_to_consolidate());

        // 2. Idle tick triggers fresh-weight slow-path training.
        let train_effects = rt.step(Event::IdleTick, &IdentitySanitizer, &held)?;
        assert_eq!(train_effects.len(), 1);
        let run_id = match train_effects.first() {
            Some(Effect::StartTraining { run_id, dataset }) => {
                assert_eq!(dataset.len(), 2);
                *run_id
            }
            other => {
                return Err(BclrError::InvalidTransition {
                    phase: "test",
                    event: if other.is_some() {
                        "unexpected"
                    } else {
                        "empty"
                    },
                });
            }
        };

        // 3. Training finishes -> emits frozen benchmark gate check.
        let bench_effects = rt.step(
            Event::TrainingFinished {
                run_id,
                candidate: "candidate-v2",
            },
            &IdentitySanitizer,
            &held,
        )?;
        assert_eq!(
            bench_effects,
            alloc::vec![Effect::StartBenchmark {
                run_id,
                baseline: "baseline-v1",
                candidate: "candidate-v2",
            }]
        );

        // 4. Frozen benchmark passes -> activates candidate-v2 with baseline-v1 as fallback.
        let act_effects = rt.step(
            Event::BenchmarkFinished {
                run_id,
                verdict: GateVerdict::Pass,
            },
            &IdentitySanitizer,
            &held,
        )?;
        assert_eq!(
            act_effects,
            alloc::vec![Effect::ActivateModel {
                model: "candidate-v2",
            }]
        );
        assert_eq!(*rt.active_model(), "candidate-v2");

        // 5. Elevated online failures (2 / 4 = 50% > 35%) trip circuit breaker -> rollback.
        let mut rolled_back: Vec<Effect<String, String, &'static str>> = Vec::new();
        for accepted in [true, false, true, false] {
            let eff = rt.step(
                Event::OnlineFeedback { accepted },
                &IdentitySanitizer,
                &held,
            )?;
            rolled_back.extend(eff);
        }
        assert_eq!(
            rolled_back,
            alloc::vec![Effect::RollbackModel { to: "baseline-v1" }]
        );
        assert_eq!(*rt.active_model(), "baseline-v1");
        Ok(())
    }

    #[test]
    fn failed_benchmark_gate_discards_candidate_without_changing_active_model()
    -> Result<(), BclrError> {
        let mut rt = make_runtime()?;
        let held = FrozenSet {
            held_out_key: "frozen",
        };
        for key in ["k1", "k2"] {
            let _ = rt.step(
                Event::Observe(Observation::new(
                    String::from(key),
                    String::from("save-buffer"),
                    OracleSource::ExplicitLabel,
                )),
                &IdentitySanitizer,
                &held,
            )?;
        }
        let _ = rt.step(Event::IdleTick, &IdentitySanitizer, &held)?;
        let _ = rt.step(
            Event::TrainingFinished {
                run_id: RunId::new(1),
                candidate: "bad-candidate",
            },
            &IdentitySanitizer,
            &held,
        )?;
        let eff = rt.step(
            Event::BenchmarkFinished {
                run_id: RunId::new(1),
                verdict: GateVerdict::Fail(GateFailure::RegressionOnHeldOut),
            },
            &IdentitySanitizer,
            &held,
        )?;
        assert!(eff.is_empty());
        assert_eq!(*rt.active_model(), "baseline-v1");
        assert_eq!(*rt.phase(), ConsolidationPhase::Idle);
        Ok(())
    }
}
