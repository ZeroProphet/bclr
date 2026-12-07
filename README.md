# BCLR (Bounded Continual Learning Runtime)

`bclr` is a pure, zero-dependency, `#![no_std]` (`alloc`) Rust abstraction library for bounded continual learning.

It executes no I/O, spawns no threads, reads no wall clocks, and binds to no ML framework. Instead, it defines the minimal orthogonal algebra, pure state transitions, and host-adapter traits shared by safe self-adapting local models:

1. **Poison-resistant quarantine ledger (`ledger`)**: a join-semilattice (`Consistent | Conflicted`) that merges external oracle observations and absorbs contradictory labels into an isolated top element.
2. **External-oracle and leakage boundary (`oracle`)**: typed supervision provenance (excluding raw self-predictions by construction), sanitization hooks, and a held-out benchmark leakage guard.
3. **Dual-speed consolidation and circuit-breaker state machine (`runtime`)**: pure `step(event) -> Result<Vec<Effect>, BclrError>` transitions covering fast episodic updates, slow fresh-weight retraining, frozen-benchmark gating, and rational-threshold online rollback.
4. **Host adapter traits (`ports`)**: minimal traits (`EpisodicStore`, `FreshTrainer`, `FrozenBenchmarkGate`, `ModelRegistry`) implemented by concrete applications.

## Verify

```sh
cargo test
cargo clippy --all-targets -- -D warnings
cargo doc --no-deps
```
