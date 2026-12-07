# BCLR (Bounded Continual Learning Runtime)

`bclr` is a pure, zero-dependency, `#![no_std]` (`alloc`) Rust abstraction library for bounded continual learning.

It executes no I/O, spawns no threads, reads no wall clocks, and binds to no ML framework. Instead, it defines the minimal orthogonal algebra, pure state transitions, and host-adapter traits shared by safe self-adapting local models:

1. **Poison-resistant quarantine ledger (`ledger`)**: a join-semilattice (`Consistent | Conflicted`) that merges external oracle observations and absorbs contradictory labels into an isolated top element.
2. **External-oracle and leakage boundary (`oracle`)**: typed supervision provenance (excluding raw self-predictions by construction), sanitization hooks, and a held-out benchmark leakage guard.
3. **Dual-speed consolidation and circuit-breaker state machine (`runtime`)**: pure `step(event) -> Result<Vec<Effect>, BclrError>` transitions covering fast episodic updates, slow fresh-weight retraining, frozen-benchmark gating, and rational-threshold online rollback.
4. **Host adapter traits (`ports`)**: minimal traits (`EpisodicStore`, `FreshTrainer`, `FrozenBenchmarkGate`, `ModelRegistry`) implemented by concrete applications.

## C ABI / FFI (`crates/bclr-ffi`)

For multi-language hosts (C, C++, Python `ctypes`/`cffi`, Swift, Go `cgo`, Common Lisp `cffi`, Emacs Lisp, Node/Bun), `crates/bclr-ffi` builds both a dynamic library (`cdylib`) and static library (`staticlib`) with a zero-dependency C header at [`crates/bclr-ffi/include/bclr.h`](crates/bclr-ffi/include/bclr.h).

```sh
cargo build --release -p bclr-ffi
# Outputs target/release/libbclr_ffi.{dylib,so,dll,a}
```

## Verify

```sh
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo doc --workspace --no-deps
```
