#ifndef CAN_IPS_V2_LEVEL3_CROSS_ID_H
#define CAN_IPS_V2_LEVEL3_CROSS_ID_H

#include "ips_caches_c11.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define L3_MAX_PARTNERS   16u
#define L3_ATTN_HEADS     2u
#define L3_ATTN_DK        8u
#define L3_KEY_DIM        (L3_ATTN_HEADS * L3_ATTN_DK) /* 16 */
#define L3_OUT_DIM        5u
#define L3_FIFO_CAP       16u

#define L3_VAR_ATTN       0u
#define L3_VAR_ATTN_FIFO  1u
#define L3_VAR_LINEAR     2u

#define L3_ZONE_SAFE      0u
#define L3_ZONE_SOFT      1u

/* Causal snapshot of one CAN ID slot in PerIdKVCache (sole writer: Thread 2) */
typedef struct {
    uint64_t frame_seq;            /* strictly monotonic: seq > last_committed_seq */
    uint64_t ts_ns;                /* timestamp of confirmed benign frame */
    float    x_norm[8];            /* payload normalized with B1_fit stats */
    float    k_proj[L3_KEY_DIM];   /* precomputed key W_K * x_norm + b_K */
    uint8_t  valid;                /* 1 after first benign commit */
    uint8_t  _pad[7];
} PerIdKvEntry;

_Static_assert(sizeof(PerIdKvEntry) == 120u, "PerIdKvEntry must be 120 bytes");

typedef struct {
    PerIdKvEntry    buf[3];        /* 360 bytes */
    _Atomic uint8_t ready_idx;     /* bits [1:0]=published idx, bit 7=NEW_DATA */
    uint8_t         write_idx;     /* exclusive to Thread 2 */
    uint8_t         read_idx;      /* exclusive to Thread 1 */
    uint8_t         _pad[5];
} PerIdKvTripleBuf;

_Static_assert(sizeof(PerIdKvTripleBuf) == 368u, "PerIdKvTripleBuf must be 368 bytes");

/* Global FIFO-16 ring snapshot wrapped in SPSC Triple Buffer (for L3_ATTN_FIFO16 ablation) */
typedef struct {
    PerIdKvEntry entries[L3_FIFO_CAP];
    uint16_t     slot_ids[L3_FIFO_CAP];
    uint32_t     head;             /* index of next write (newest is (head - 1) & 15) */
    uint32_t     count;            /* 0..16 */
} L3Fifo16Snapshot;

typedef struct {
    L3Fifo16Snapshot buf[3];
    _Atomic uint8_t  ready_idx;
    uint8_t          write_idx;
    uint8_t          read_idx;
    uint8_t          _pad[5];
} L3Fifo16TripleBuf;

/* Immutable causal snapshot attached to Stage-2 jobs (Stage 2 NEVER re-reads PerIdKVCache!) */
typedef struct {
    uint64_t frame_seq;
    uint16_t can_id;
    uint8_t  l3_available;
    uint8_t  valid_partners_count;
    float    pred_l3[L3_OUT_DIM];
    float    r_l3_prefix;
} L3CausalSnapshot;

/* Static per-slot normalization & freshness ceiling (immutable after offline fit) */
typedef struct {
    float    mu[8];
    float    inv_std[8];
    uint64_t t_max_ns;
    uint8_t  stats_ready;
    uint8_t  _pad[7];
} L3SlotStats;

/* Static per-slot calibration parameters (immutable after B1_cal + Bloco 2) */
typedef struct {
    float   sigma_l3[L3_OUT_DIM];
    float   tau_l3_soft;
    float   tau_l3_s2;
    uint8_t calibrated;            /* 1 iff l3_active_mask != 0 */
    uint8_t l3_active_mask;        /* bitmask over D0..D4 */
    uint8_t _pad[2];
} L3IdCalParams;

/* Compact per-calibrated-ID Micro-Attention weights (~3.1 KB per calibrated ID) */
typedef struct {
    uint16_t partner_slots[L3_MAX_PARTNERS];
    uint8_t  num_partners;
    uint8_t  _pad[3];
    float    q[L3_ATTN_HEADS][L3_ATTN_DK];
    float    a_bias[L3_ATTN_HEADS][L3_MAX_PARTNERS];
    float    gamma[L3_ATTN_HEADS]; /* strictly >= 0 (softplus-parameterized) */
    float    head_gate[L3_OUT_DIM];/* sigmoid(theta_b) in (0, 1) */
    float    W_V[L3_MAX_PARTNERS][L3_OUT_DIM][8];
    float    b_V[L3_MAX_PARTNERS][L3_OUT_DIM];
} L3AttnIdWeights;

/* Compact per-calibrated-ID Sparse Linear/Ridge weights (~2.6 KB per calibrated ID) */
typedef struct {
    uint16_t partner_slots[L3_MAX_PARTNERS];
    uint8_t  num_partners;
    uint8_t  _pad[3];
    float    W[L3_OUT_DIM][L3_MAX_PARTNERS * 8u];
    float    b[L3_OUT_DIM];
} L3LinearIdWeights;

/* Phase A evaluation result (stored in Thread-1 private state before D4 arrives) */
typedef struct {
    uint8_t l3_available;
    uint8_t valid_partners_count;
    uint8_t _pad[2];
    float   pred_l3[L3_OUT_DIM];
} L3PhaseAResult;

/* Phase B1 evaluation result (after D4 arrives: O(1) residual check + immutable snapshot) */
typedef struct {
    uint8_t          l3_zone;      /* L3_ZONE_SAFE or L3_ZONE_SOFT (never HARD!) */
    uint8_t          l3_available;
    uint8_t          valid_partners_count;
    uint8_t          _pad;
    float            r_l3;
    L3CausalSnapshot snapshot;
} L3PhaseB1Result;

typedef struct {
    uint8_t            variant;
    uint8_t            _pad[3];
    float              eps_res;
    float              tau0_ms;    /* 10.0 ms nominal age bias scale */
    uint32_t           max_calibrated;
    uint32_t           num_calibrated;

    /* Lock-free PerIdKVCache: 128 slots, zero eviction for known IDs */
    PerIdKvTripleBuf  *kv_cache;   /* length IPS_MAX_CAN_ID_SLOTS (47.1 KB) */
    L3Fifo16TripleBuf *fifo16_tb;  /* allocated only when variant == L3_VAR_ATTN_FIFO */

    /* Strict single-writer blame-attribution mask:
     *   - suspect_masked: SOLE WRITER Thread 2 (release), SOLE READER Thread 1 (acquire)
     *   - t1_local_suspect_until_ns: PRIVATE to Thread 1 (covers T1->T2 ring micro-window) */
    _Atomic uint8_t   *suspect_masked;
    uint64_t          *t1_local_suspect_until_ns;

    /* Thread-2 private monotonic sequence table */
    uint64_t          *last_committed_seq;

    /* Static read-only metadata & compact calibrated weight tables */
    L3SlotStats       *slot_stats;
    L3IdCalParams     *cal_params;
    int16_t           *l3_slot_map; /* [128] -> 0..num_calibrated-1 or -1 */

    /* Shared key projection (used by L3_VAR_ATTN / L3_VAR_ATTN_FIFO in Thread 2 Phase C) */
    float              W_K[L3_KEY_DIM][8];
    float              b_K[L3_KEY_DIM];

    L3AttnIdWeights   *attn_weights;   /* length max_calibrated (if ATTN / ATTN_FIFO) */
    L3LinearIdWeights *linear_weights; /* length max_calibrated (if LINEAR) */
} Level3Engine;

Level3Engine *level3_create(uint8_t variant, uint32_t max_calibrated, float eps_res);
void level3_destroy(Level3Engine *eng);
void level3_reset_state(Level3Engine *eng);

/* Exact allocated C memory bytes and active weight bytes */
size_t level3_memory_bytes(const Level3Engine *eng);
size_t level3_active_weights_bytes(const Level3Engine *eng);

/* Offline configuration setters (called strictly before RT execution) */
void level3_set_slot_stats(
    Level3Engine *eng,
    int32_t       slot,
    const float   mu[8],
    const float   inv_std[8],
    uint64_t      t_max_ns
);

void level3_set_shared_key(
    Level3Engine *eng,
    const float  *W_K_16x8,
    const float  *b_K_16
);

void level3_set_id_cal(
    Level3Engine *eng,
    int32_t       slot,
    const float   sigma_l3[5],
    float         tau_l3_soft,
    float         tau_l3_s2,
    uint8_t       l3_active_mask
);

int32_t level3_set_attn_weights(
    Level3Engine   *eng,
    int32_t         slot,
    const uint16_t *partner_slots,
    uint8_t         num_partners,
    const float    *q_2x8,
    const float    *a_bias_2x16,
    const float    *gamma_2,
    const float    *head_gate_5,
    const float    *W_V_16x5x8,
    const float    *b_V_16x5
);

int32_t level3_set_linear_weights(
    Level3Engine   *eng,
    int32_t         slot,
    const uint16_t *partner_slots,
    uint8_t         num_partners,
    const float    *W_5x128,
    const float    *b_5
);

/* Thread 2 (sole writer): monotonic benign commit to PerIdKVCache (+ FIFO-16) and blame mask */
int level3_t2_commit_kv(
    Level3Engine  *eng,
    int32_t        slot,
    uint64_t       frame_seq,
    uint64_t       ts_ns,
    const uint8_t  payload_8[8],
    uint8_t        clear_suspect
);

void level3_t2_set_suspect_mask(Level3Engine *eng, int32_t slot, uint8_t masked);

/* Thread 1 private micro-window suspect mask (never touched by Thread 2/3) */
void level3_t1_set_local_suspect(Level3Engine *eng, int32_t slot, uint64_t until_ns);

/* Thread 1 RT Phase A (ID+DLC -> D4) & Phase B1 (after D4) */
L3PhaseAResult level3_eval_phase_a(
    Level3Engine *eng,
    int32_t       slot,
    uint64_t      seq_t,
    uint64_t      ts_ns
);

L3PhaseB1Result level3_eval_phase_b1(
    const Level3Engine   *eng,
    int32_t               slot,
    uint16_t              can_id,
    uint64_t              seq_t,
    const uint8_t         prefix_5[5],
    const L3PhaseAResult *phase_a_res
);

/* CLOCK_MONOTONIC_RAW nanosecond benchmarks covering complete Phase A, B1, and C paths */
uint64_t level3_bench_phase_a_ns(
    Level3Engine   *eng,
    const int16_t  *slots,
    const uint64_t *seqs,
    const uint64_t *ts_ns,
    int32_t         n_samples,
    uint64_t       *out_lat_ns
);

uint64_t level3_bench_phase_b1_ns(
    Level3Engine   *eng,
    const int16_t  *slots,
    const uint16_t *can_ids,
    const uint64_t *seqs,
    const uint64_t *ts_ns,
    const uint8_t  *prefixes_5,
    int32_t         n_samples,
    uint64_t       *out_lat_ns
);

uint64_t level3_bench_phase_c_ns(
    Level3Engine   *eng,
    const int16_t  *slots,
    const uint64_t *seqs,
    const uint64_t *ts_ns,
    const uint8_t  *payloads_8,
    int32_t         n_samples,
    uint64_t       *out_lat_ns
);

#ifdef __cplusplus
}
#endif

#endif /* CAN_IPS_V2_LEVEL3_CROSS_ID_H */
