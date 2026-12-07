#ifndef BCLR_H
#define BCLR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque handle to a BCLR runtime instance. */
typedef struct BclrHandle BclrHandle;

/** Status codes returned by all BCLR C ABI functions. */
typedef enum BclrStatus {
    BCLR_OK = 0,
    BCLR_ERR_NULL_PTR = 1,
    BCLR_ERR_INVALID_UTF8 = 2,
    BCLR_ERR_INVALID_CONFIG = 3,
    BCLR_ERR_HELD_OUT_LEAKAGE = 4,
    BCLR_ERR_SANITIZATION_REJECTED = 5,
    BCLR_ERR_INVALID_TRANSITION = 6,
    BCLR_ERR_RUN_ID_MISMATCH = 7,
    BCLR_ERR_INTERNAL = 8
} BclrStatus;

/** External oracle provenance (raw self-predictions are excluded by construction). */
typedef enum BclrOracleSource {
    BCLR_ORACLE_USER_CORRECTION = 0,
    BCLR_ORACLE_TEACHER_DISTILLATION = 1,
    BCLR_ORACLE_EXPLICIT_LABEL = 2
} BclrOracleSource;

/** Frozen benchmark gate verdict. */
typedef enum BclrGateVerdict {
    BCLR_GATE_PASS = 0,
    BCLR_GATE_FAIL_REGRESSION = 1,
    BCLR_GATE_FAIL_TASK_SUITE = 2,
    BCLR_GATE_FAIL_CALIBRATION = 3
} BclrGateVerdict;

/** Slow-path consolidation phase. */
typedef enum BclrPhase {
    BCLR_PHASE_IDLE = 0,
    BCLR_PHASE_TRAINING = 1,
    BCLR_PHASE_BENCHMARKING = 2
} BclrPhase;

/** Optional host predicate returning true if `key` overlaps a frozen held-out benchmark. */
typedef bool (*BclrHeldOutFn)(const char *key, void *user_data);

/** Create a new BCLR runtime anchored on `baseline_model`. */
BclrStatus bclr_new(
    const char *baseline_model,
    size_t min_pending_examples,
    uint64_t cb_min_samples,
    uint64_t cb_max_error_numerator,
    uint64_t cb_max_error_denominator,
    BclrHandle **out_handle
);

/** Destroy a handle created by `bclr_new`. Safe to call with NULL. */
void bclr_free(BclrHandle *handle);

/** Free a heap-allocated UTF-8 string returned by any `bclr_*` function. Safe with NULL. */
void bclr_string_free(char *ptr);

/** Register a static frozen held-out key to reject on ingestion. */
BclrStatus bclr_add_held_out_key(BclrHandle *handle, const char *key);

/** Register (or clear with NULL) a dynamic held-out boundary callback. */
BclrStatus bclr_set_held_out_callback(
    BclrHandle *handle,
    BclrHeldOutFn callback,
    void *user_data
);

/** Query the currently active model identifier (free `*out_model` with `bclr_string_free`). */
BclrStatus bclr_active_model(const BclrHandle *handle, char **out_model);

/** Query the current consolidation phase. */
BclrStatus bclr_phase(const BclrHandle *handle, BclrPhase *out_phase);

/** Query whether enough unconsolidated examples are pending to trigger training. */
BclrStatus bclr_is_ready_to_consolidate(const BclrHandle *handle, bool *out_ready);

/** Query the count of keys quarantined in the `Conflicted` state. */
BclrStatus bclr_conflicted_count(const BclrHandle *handle, size_t *out_count);

/**
 * Ingest one external oracle observation.
 * If `out_effects_json` is non-NULL, receives a UTF-8 JSON array of emitted effects
 * that must be freed with `bclr_string_free`.
 */
BclrStatus bclr_observe(
    BclrHandle *handle,
    const char *key,
    const char *label,
    BclrOracleSource source,
    char **out_effects_json
);

/** Signal host idle time to check whether slow-path consolidation should start. */
BclrStatus bclr_idle_tick(BclrHandle *handle, char **out_effects_json);

/** Report that slow-path training for `run_id` produced `candidate_model`. */
BclrStatus bclr_training_finished(
    BclrHandle *handle,
    uint64_t run_id,
    const char *candidate_model,
    char **out_effects_json
);

/** Report that slow-path training for `run_id` failed or was cancelled. */
BclrStatus bclr_training_failed(
    BclrHandle *handle,
    uint64_t run_id,
    char **out_effects_json
);

/** Report the frozen benchmark gate verdict for `run_id`. */
BclrStatus bclr_benchmark_finished(
    BclrHandle *handle,
    uint64_t run_id,
    BclrGateVerdict verdict,
    char **out_effects_json
);

/** Report one online feedback outcome (`accepted = true` or `false`). */
BclrStatus bclr_online_feedback(
    BclrHandle *handle,
    bool accepted,
    char **out_effects_json
);

#ifdef __cplusplus
}
#endif

#endif /* BCLR_H */
