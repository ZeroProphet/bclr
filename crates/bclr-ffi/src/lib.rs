//! C ABI / FFI bindings for `bclr` (Bounded Continual Learning Runtime).
//!
//! Isolates all `unsafe extern "C"` pointer boundaries here while keeping the
//! core `bclr` crate `#![no_std]` and `#![forbid(unsafe_code)]`.
//!
//! See `include/bclr.h` for the matching C header.

#![deny(missing_docs)]

use std::collections::BTreeSet;
use std::ffi::{CStr, CString, c_char, c_void};
use std::fmt::Write as _;
use std::num::{NonZeroU64, NonZeroUsize};

use bclr::{
    BclrError, BclrRuntime, CircuitBreakerConfig, ConsolidationPhase, Effect, Event, GateFailure,
    GateVerdict, HeldOutBoundary, Observation, OracleSource, RunId, RuntimeConfig, Sanitizer,
};

/// Status codes returned by all BCLR C ABI functions.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BclrStatus {
    /// Operation succeeded.
    Ok = 0,
    /// A required pointer argument was NULL.
    ErrNullPtr = 1,
    /// A C string argument was not valid UTF-8.
    ErrInvalidUtf8 = 2,
    /// Configuration parameters violated a domain invariant.
    ErrInvalidConfig = 3,
    /// An observation key overlapped the frozen held-out boundary.
    ErrHeldOutLeakage = 4,
    /// The sanitizer rejected the observation.
    ErrSanitizationRejected = 5,
    /// The event is illegal in the current consolidation phase.
    ErrInvalidTransition = 6,
    /// A completion event carried a mismatched `run_id`.
    ErrRunIdMismatch = 7,
    /// Internal serialization or C-string conversion failure.
    ErrInternal = 8,
}

/// External oracle provenance across the C ABI.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BclrOracleSource {
    /// Implicit user behavioral correction (refusal, cancellation, or undo).
    UserCorrection = 0,
    /// Verified supervision distilled from a teacher model or oracle.
    TeacherDistillation = 1,
    /// Explicit human-authored label.
    ExplicitLabel = 2,
}

impl From<BclrOracleSource> for OracleSource {
    fn from(value: BclrOracleSource) -> Self {
        match value {
            BclrOracleSource::UserCorrection => Self::UserCorrection,
            BclrOracleSource::TeacherDistillation => Self::TeacherDistillation,
            BclrOracleSource::ExplicitLabel => Self::ExplicitLabel,
        }
    }
}

/// Frozen benchmark gate verdict across the C ABI.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BclrGateVerdict {
    /// Candidate satisfied all frozen gates.
    Pass = 0,
    /// Candidate regressed on the held-out suite.
    FailRegression = 1,
    /// Candidate failed the isolated task execution suite.
    FailTaskSuite = 2,
    /// Candidate produced no eligible calibration checkpoint.
    FailCalibration = 3,
}

impl From<BclrGateVerdict> for GateVerdict {
    fn from(value: BclrGateVerdict) -> Self {
        match value {
            BclrGateVerdict::Pass => Self::Pass,
            BclrGateVerdict::FailRegression => Self::Fail(GateFailure::RegressionOnHeldOut),
            BclrGateVerdict::FailTaskSuite => Self::Fail(GateFailure::TaskSuiteFailed),
            BclrGateVerdict::FailCalibration => Self::Fail(GateFailure::CalibrationIneligible),
        }
    }
}

/// Slow-path consolidation phase across the C ABI.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BclrPhase {
    /// No background consolidation run is active.
    Idle = 0,
    /// Fresh-weight training is running.
    Training = 1,
    /// Candidate is being evaluated on frozen benchmarks.
    Benchmarking = 2,
}

/// Optional host callback returning `true` when `key` overlaps a frozen held-out benchmark.
pub type BclrHeldOutFn = extern "C" fn(key: *const c_char, user_data: *mut c_void) -> bool;

struct FfiSanitizer;

impl Sanitizer<String, String> for FfiSanitizer {
    fn sanitize(
        &self,
        obs: Observation<String, String>,
    ) -> Result<Observation<String, String>, BclrError> {
        let key = obs.key.trim();
        let label = obs.label.trim();
        if key.is_empty() || label.is_empty() {
            return Err(BclrError::SanitizationRejected(
                "key and label must be non-empty",
            ));
        }
        Ok(Observation::new(
            key.to_string(),
            label.to_string(),
            obs.source,
        ))
    }
}

struct FfiHeldOut {
    static_keys: BTreeSet<String>,
    callback: Option<BclrHeldOutFn>,
    user_data: *mut c_void,
}

impl HeldOutBoundary<String> for FfiHeldOut {
    fn is_held_out(&self, key: &String) -> bool {
        if self.static_keys.contains(key) {
            return true;
        }
        if let Some(cb) = self.callback
            && let Ok(c_key) = CString::new(key.as_str())
        {
            return cb(c_key.as_ptr(), self.user_data);
        }
        false
    }
}

/// Opaque handle owning a `BclrRuntime<String, String, String>` and held-out boundary.
pub struct BclrHandle {
    runtime: BclrRuntime<String, String, String>,
    held_out: FfiHeldOut,
}

fn map_error(err: &BclrError) -> BclrStatus {
    match err {
        BclrError::InvalidConfig(_) => BclrStatus::ErrInvalidConfig,
        BclrError::HeldOutLeakage => BclrStatus::ErrHeldOutLeakage,
        BclrError::SanitizationRejected(_) => BclrStatus::ErrSanitizationRejected,
        BclrError::InvalidTransition { .. } => BclrStatus::ErrInvalidTransition,
        BclrError::RunIdMismatch { .. } => BclrStatus::ErrRunIdMismatch,
    }
}

fn read_c_str(ptr: *const c_char) -> Result<String, BclrStatus> {
    if ptr.is_null() {
        return Err(BclrStatus::ErrNullPtr);
    }
    // SAFETY: Caller guarantees `ptr` is a valid, null-terminated C string.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    cstr.to_str()
        .map(str::to_owned)
        .map_err(|_| BclrStatus::ErrInvalidUtf8)
}

fn write_c_string_out(out: *mut *mut c_char, text: &str) -> BclrStatus {
    if out.is_null() {
        return BclrStatus::Ok;
    }
    let Ok(c_string) = CString::new(text) else {
        return BclrStatus::ErrInternal;
    };
    // SAFETY: Caller guarantees `out` is a valid writable pointer.
    unsafe {
        *out = c_string.into_raw();
    }
    BclrStatus::Ok
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn serialize_effects_json(effects: &[Effect<String, String, String>]) -> String {
    let mut out = String::from("[");
    for (idx, effect) in effects.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        match effect {
            Effect::SyncEpisodic(map) => {
                out.push_str("{\"effect\":\"sync_episodic\",\"entries\":{");
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    push_json_str(&mut out, k);
                    out.push(':');
                    push_json_str(&mut out, v);
                }
                out.push_str("}}");
            }
            Effect::StartTraining { run_id, dataset } => {
                let _ = write!(
                    out,
                    "{{\"effect\":\"start_training\",\"run_id\":{},\"dataset\":[",
                    run_id.as_u64()
                );
                for (i, (k, v)) in dataset.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('[');
                    push_json_str(&mut out, k);
                    out.push(',');
                    push_json_str(&mut out, v);
                    out.push(']');
                }
                out.push_str("]}");
            }
            Effect::StartBenchmark {
                run_id,
                baseline,
                candidate,
            } => {
                let _ = write!(
                    out,
                    "{{\"effect\":\"start_benchmark\",\"run_id\":{},\"baseline\":",
                    run_id.as_u64()
                );
                push_json_str(&mut out, baseline);
                out.push_str(",\"candidate\":");
                push_json_str(&mut out, candidate);
                out.push('}');
            }
            Effect::ActivateModel { model } => {
                out.push_str("{\"effect\":\"activate_model\",\"model\":");
                push_json_str(&mut out, model);
                out.push('}');
            }
            Effect::RollbackModel { to } => {
                out.push_str("{\"effect\":\"rollback_model\",\"to\":");
                push_json_str(&mut out, to);
                out.push('}');
            }
        }
    }
    out.push(']');
    out
}

fn step_and_emit(
    handle: *mut BclrHandle,
    event: Event<String, String, String>,
    out_effects_json: *mut *mut c_char,
) -> BclrStatus {
    if handle.is_null() {
        return BclrStatus::ErrNullPtr;
    }
    // SAFETY: Caller guarantees `handle` is a valid non-null pointer from `bclr_new`.
    let state = unsafe { &mut *handle };
    match state.runtime.step(event, &FfiSanitizer, &state.held_out) {
        Ok(effects) => {
            let json = serialize_effects_json(&effects);
            write_c_string_out(out_effects_json, &json)
        }
        Err(err) => map_error(&err),
    }
}

/// Create a new BCLR runtime handle anchored on `baseline_model`.
///
/// # Safety
/// - `baseline_model` must be a valid null-terminated UTF-8 C string.
/// - `out_handle` must be a valid non-null writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bclr_new(
    baseline_model: *const c_char,
    min_pending_examples: usize,
    cb_min_samples: u64,
    cb_max_error_numerator: u64,
    cb_max_error_denominator: u64,
    out_handle: *mut *mut BclrHandle,
) -> BclrStatus {
    if out_handle.is_null() {
        return BclrStatus::ErrNullPtr;
    }
    let baseline = match read_c_str(baseline_model) {
        Ok(s) if !s.trim().is_empty() => s,
        Ok(_) => return BclrStatus::ErrInvalidConfig,
        Err(status) => return status,
    };
    let Some(min_pending) = NonZeroUsize::new(min_pending_examples) else {
        return BclrStatus::ErrInvalidConfig;
    };
    let Some(min_samples) = NonZeroU64::new(cb_min_samples) else {
        return BclrStatus::ErrInvalidConfig;
    };
    let Some(denom) = NonZeroU64::new(cb_max_error_denominator) else {
        return BclrStatus::ErrInvalidConfig;
    };
    let cb = match CircuitBreakerConfig::new(min_samples, cb_max_error_numerator, denom) {
        Ok(cfg) => cfg,
        Err(err) => return map_error(&err),
    };

    let boxed = Box::new(BclrHandle {
        runtime: BclrRuntime::new(
            RuntimeConfig {
                min_pending_examples: min_pending,
                circuit_breaker: cb,
            },
            baseline,
        ),
        held_out: FfiHeldOut {
            static_keys: BTreeSet::new(),
            callback: None,
            user_data: std::ptr::null_mut(),
        },
    });
    // SAFETY: Caller guarantees `out_handle` is a valid writable pointer.
    unsafe {
        *out_handle = Box::into_raw(boxed);
    }
    BclrStatus::Ok
}

/// Destroy a handle created by [`bclr_new`]. Safe to call with `NULL`.
///
/// # Safety
/// `handle` must be either `NULL` or a pointer returned by [`bclr_new`] that has not
/// already been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bclr_free(handle: *mut BclrHandle) {
    if !handle.is_null() {
        // SAFETY: Pointer was allocated via `Box::into_raw` in `bclr_new`.
        let _ = unsafe { Box::from_raw(handle) };
    }
}

/// Free a UTF-8 C string returned by any `bclr_*` function. Safe to call with `NULL`.
///
/// # Safety
/// `ptr` must be either `NULL` or a pointer returned by this library that has not
/// already been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bclr_string_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        // SAFETY: Pointer was allocated via `CString::into_raw`.
        let _ = unsafe { CString::from_raw(ptr) };
    }
}

/// Register a static frozen held-out key to reject on ingestion.
///
/// # Safety
/// `handle` must be valid and `key` must be a valid null-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bclr_add_held_out_key(
    handle: *mut BclrHandle,
    key: *const c_char,
) -> BclrStatus {
    if handle.is_null() {
        return BclrStatus::ErrNullPtr;
    }
    let key_str = match read_c_str(key) {
        Ok(s) => s,
        Err(status) => return status,
    };
    // SAFETY: Caller guarantees `handle` is valid and uniquely borrowed.
    let state = unsafe { &mut *handle };
    state.held_out.static_keys.insert(key_str);
    BclrStatus::Ok
}

/// Register (or clear with `NULL`) a dynamic held-out boundary callback.
///
/// # Safety
/// `handle` must be valid; if `callback` is `Some`, `user_data` must remain valid for
/// the lifetime of subsequent `bclr_observe` calls.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bclr_set_held_out_callback(
    handle: *mut BclrHandle,
    callback: Option<BclrHeldOutFn>,
    user_data: *mut c_void,
) -> BclrStatus {
    if handle.is_null() {
        return BclrStatus::ErrNullPtr;
    }
    // SAFETY: Caller guarantees `handle` is valid and uniquely borrowed.
    let state = unsafe { &mut *handle };
    state.held_out.callback = callback;
    state.held_out.user_data = user_data;
    BclrStatus::Ok
}

/// Query the currently active model identifier.
///
/// # Safety
/// `handle` must be valid and `out_model` must be a valid non-null writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bclr_active_model(
    handle: *const BclrHandle,
    out_model: *mut *mut c_char,
) -> BclrStatus {
    if handle.is_null() || out_model.is_null() {
        return BclrStatus::ErrNullPtr;
    }
    // SAFETY: Caller guarantees `handle` is valid.
    let state = unsafe { &*handle };
    write_c_string_out(out_model, state.runtime.active_model())
}

/// Query the current consolidation phase.
///
/// # Safety
/// `handle` and `out_phase` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bclr_phase(
    handle: *const BclrHandle,
    out_phase: *mut BclrPhase,
) -> BclrStatus {
    if handle.is_null() || out_phase.is_null() {
        return BclrStatus::ErrNullPtr;
    }
    // SAFETY: Caller guarantees `handle` and `out_phase` are valid.
    let state = unsafe { &*handle };
    let phase = match state.runtime.phase() {
        ConsolidationPhase::Idle => BclrPhase::Idle,
        ConsolidationPhase::Training { .. } => BclrPhase::Training,
        ConsolidationPhase::Benchmarking { .. } => BclrPhase::Benchmarking,
    };
    // SAFETY: `out_phase` checked non-null above.
    unsafe {
        *out_phase = phase;
    }
    BclrStatus::Ok
}

/// Query whether enough unconsolidated examples are pending to trigger training.
///
/// # Safety
/// `handle` and `out_ready` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bclr_is_ready_to_consolidate(
    handle: *const BclrHandle,
    out_ready: *mut bool,
) -> BclrStatus {
    if handle.is_null() || out_ready.is_null() {
        return BclrStatus::ErrNullPtr;
    }
    // SAFETY: Caller guarantees `handle` and `out_ready` are valid.
    let state = unsafe { &*handle };
    unsafe {
        *out_ready = state.runtime.is_ready_to_consolidate();
    }
    BclrStatus::Ok
}

/// Query the count of keys currently quarantined in the `Conflicted` state.
///
/// # Safety
/// `handle` and `out_count` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bclr_conflicted_count(
    handle: *const BclrHandle,
    out_count: *mut usize,
) -> BclrStatus {
    if handle.is_null() || out_count.is_null() {
        return BclrStatus::ErrNullPtr;
    }
    // SAFETY: Caller guarantees `handle` and `out_count` are valid.
    let state = unsafe { &*handle };
    unsafe {
        *out_count = state.runtime.ledger().conflicted_count();
    }
    BclrStatus::Ok
}

/// Ingest one external oracle observation.
///
/// # Safety
/// `handle` must be valid; `key` and `label` must be valid UTF-8 C strings;
/// `out_effects_json` may be `NULL` or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bclr_observe(
    handle: *mut BclrHandle,
    key: *const c_char,
    label: *const c_char,
    source: BclrOracleSource,
    out_effects_json: *mut *mut c_char,
) -> BclrStatus {
    let key_str = match read_c_str(key) {
        Ok(s) => s,
        Err(status) => return status,
    };
    let label_str = match read_c_str(label) {
        Ok(s) => s,
        Err(status) => return status,
    };
    step_and_emit(
        handle,
        Event::Observe(Observation::new(key_str, label_str, source.into())),
        out_effects_json,
    )
}

/// Signal host idle time to check whether slow-path consolidation should start.
///
/// # Safety
/// `handle` must be valid; `out_effects_json` may be `NULL` or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bclr_idle_tick(
    handle: *mut BclrHandle,
    out_effects_json: *mut *mut c_char,
) -> BclrStatus {
    step_and_emit(handle, Event::IdleTick, out_effects_json)
}

/// Report that slow-path training for `run_id` produced `candidate_model`.
///
/// # Safety
/// `handle` must be valid; `candidate_model` must be a valid UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bclr_training_finished(
    handle: *mut BclrHandle,
    run_id: u64,
    candidate_model: *const c_char,
    out_effects_json: *mut *mut c_char,
) -> BclrStatus {
    let candidate = match read_c_str(candidate_model) {
        Ok(s) => s,
        Err(status) => return status,
    };
    step_and_emit(
        handle,
        Event::TrainingFinished {
            run_id: RunId::new(run_id),
            candidate,
        },
        out_effects_json,
    )
}

/// Report that slow-path training for `run_id` failed or was cancelled.
///
/// # Safety
/// `handle` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bclr_training_failed(
    handle: *mut BclrHandle,
    run_id: u64,
    out_effects_json: *mut *mut c_char,
) -> BclrStatus {
    step_and_emit(
        handle,
        Event::TrainingFailed {
            run_id: RunId::new(run_id),
        },
        out_effects_json,
    )
}

/// Report the frozen benchmark gate verdict for `run_id`.
///
/// # Safety
/// `handle` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bclr_benchmark_finished(
    handle: *mut BclrHandle,
    run_id: u64,
    verdict: BclrGateVerdict,
    out_effects_json: *mut *mut c_char,
) -> BclrStatus {
    step_and_emit(
        handle,
        Event::BenchmarkFinished {
            run_id: RunId::new(run_id),
            verdict: verdict.into(),
        },
        out_effects_json,
    )
}

/// Report one online feedback outcome (`accepted = true` or `false`).
///
/// # Safety
/// `handle` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bclr_online_feedback(
    handle: *mut BclrHandle,
    accepted: bool,
    out_effects_json: *mut *mut c_char,
) -> BclrStatus {
    step_and_emit(handle, Event::OnlineFeedback { accepted }, out_effects_json)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn take_owned(ptr: *mut c_char) -> Result<String, &'static str> {
        if ptr.is_null() {
            return Err("unexpected null string");
        }
        // SAFETY: `ptr` was allocated by this crate via `CString::into_raw`.
        let s = unsafe { CStr::from_ptr(ptr) }
            .to_str()
            .map(str::to_owned)
            .map_err(|_| "invalid utf-8")?;
        // SAFETY: Matches allocation above.
        unsafe { bclr_string_free(ptr) };
        Ok(s)
    }

    #[test]
    fn ffi_end_to_end_lifecycle_and_rollback() -> Result<(), &'static str> {
        let baseline = CString::new("baseline-v1").map_err(|_| "cstr")?;
        let mut handle: *mut BclrHandle = std::ptr::null_mut();

        // SAFETY: Valid C strings and pointers for test lifecycle.
        unsafe {
            assert_eq!(
                bclr_new(baseline.as_ptr(), 1, 2, 40, 100, &mut handle),
                BclrStatus::Ok
            );

            let frozen = CString::new("frozen-eval").map_err(|_| "cstr")?;
            assert_eq!(
                bclr_add_held_out_key(handle, frozen.as_ptr()),
                BclrStatus::Ok
            );

            let lbl = CString::new("save-buffer").map_err(|_| "cstr")?;
            assert_eq!(
                bclr_observe(
                    handle,
                    frozen.as_ptr(),
                    lbl.as_ptr(),
                    BclrOracleSource::UserCorrection,
                    std::ptr::null_mut(),
                ),
                BclrStatus::ErrHeldOutLeakage
            );

            let k = CString::new("preserve edits").map_err(|_| "cstr")?;
            let mut eff_ptr: *mut c_char = std::ptr::null_mut();
            assert_eq!(
                bclr_observe(
                    handle,
                    k.as_ptr(),
                    lbl.as_ptr(),
                    BclrOracleSource::UserCorrection,
                    &mut eff_ptr,
                ),
                BclrStatus::Ok
            );
            let obs_json = take_owned(eff_ptr)?;
            assert!(obs_json.contains("sync_episodic"));

            let mut train_ptr: *mut c_char = std::ptr::null_mut();
            assert_eq!(bclr_idle_tick(handle, &mut train_ptr), BclrStatus::Ok);
            let train_json = take_owned(train_ptr)?;
            assert!(train_json.contains("start_training"));

            let cand = CString::new("candidate-v2").map_err(|_| "cstr")?;
            let mut bench_ptr: *mut c_char = std::ptr::null_mut();
            assert_eq!(
                bclr_training_finished(handle, 1, cand.as_ptr(), &mut bench_ptr),
                BclrStatus::Ok
            );
            let bench_json = take_owned(bench_ptr)?;
            assert!(bench_json.contains("start_benchmark"));

            let mut act_ptr: *mut c_char = std::ptr::null_mut();
            assert_eq!(
                bclr_benchmark_finished(handle, 1, BclrGateVerdict::Pass, &mut act_ptr),
                BclrStatus::Ok
            );
            let act_json = take_owned(act_ptr)?;
            assert!(act_json.contains("activate_model"));

            let mut rb1: *mut c_char = std::ptr::null_mut();
            assert_eq!(
                bclr_online_feedback(handle, false, &mut rb1),
                BclrStatus::Ok
            );
            assert_eq!(take_owned(rb1)?, "[]");

            let mut rb2: *mut c_char = std::ptr::null_mut();
            assert_eq!(
                bclr_online_feedback(handle, false, &mut rb2),
                BclrStatus::Ok
            );
            let rb_json = take_owned(rb2)?;
            assert!(rb_json.contains("rollback_model"));
            assert!(rb_json.contains("baseline-v1"));

            bclr_free(handle);
        }
        Ok(())
    }
}
