#ifndef CAN_IPS_V2_LEVEL2_PREDICTOR_H
#define CAN_IPS_V2_LEVEL2_PREDICTOR_H

#include "ips_caches_c11.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define L2_HIST_K          4u
#define L2_IN_DIM          33u  /* 4 * 8 bytes + 1 log1p(dt_ms) */
#define L2_OUT_DIM         5u   /* Phase B1 predicted bytes D0..D4 */
#define L2_MLP_PERID_H     16u  /* 33 -> 16 (ReLU) -> 5 (629 params/ID) */
#define L2_MLP_SHARED_EMB  8u   /* 8-dim learned ID embedding */
#define L2_MLP_SHARED_IN   (L2_MLP_SHARED_EMB + L2_IN_DIM) /* 41 */
#define L2_MLP_SHARED_H    24u  /* 41 -> 24 (ReLU) -> 5 (2,157 params total) */

#define L2_VAR_AR_F32          0u
#define L2_VAR_AR_I16          1u
#define L2_VAR_MLP_PERID_F32   2u
#define L2_VAR_MLP_PERID_I16   3u
#define L2_VAR_MLP_SHARED_F32  4u

#define L2_ZONE_SAFE           0u
#define L2_ZONE_SOFT           1u

/* Per-ID AR(k=4) weights (float32: 170 floats = 680 bytes/ID -> 57.8 KB for 85 IDs) */
typedef struct {
    float W[L2_OUT_DIM][L2_IN_DIM]; /* 165 floats */
    float b[L2_OUT_DIM];            /*   5 floats */
} L2ArF32Weights;

/* Per-ID AR(k=4) weights (int16 symmetric per-row quantization: 165 int16 + 10 floats) */
typedef struct {
    int16_t W_q[L2_OUT_DIM][L2_IN_DIM];
    float   scale[L2_OUT_DIM];
    float   b[L2_OUT_DIM];
} L2ArI16Weights;

/* Per-ID Residual Micro-MLP 33 -> 16 (ReLU) -> 5 (629 floats = 2,516 bytes/ID -> 213.9 KB for 85 IDs) */
typedef struct {
    float W1[L2_MLP_PERID_H][L2_IN_DIM]; /* 528 floats */
    float b1[L2_MLP_PERID_H];            /*  16 floats */
    float W2[L2_OUT_DIM][L2_MLP_PERID_H];/*  80 floats */
    float b2[L2_OUT_DIM];                /*   5 floats */
} L2MlpPerIdF32Weights;

/* Per-ID Residual Micro-MLP int16 weights (~107 KB weights for 85 IDs) */
typedef struct {
    int16_t W1_q[L2_MLP_PERID_H][L2_IN_DIM];
    float   s1[L2_MLP_PERID_H];
    float   b1[L2_MLP_PERID_H];
    int16_t W2_q[L2_OUT_DIM][L2_MLP_PERID_H];
    float   s2[L2_OUT_DIM];
    float   b2[L2_OUT_DIM];
} L2MlpPerIdI16Weights;

/* Shared Residual Micro-MLP [Emb(8) || z_33] = 41 -> 24 (ReLU) -> 5 (2,157 floats = 8.63 KB total!) */
typedef struct {
    float emb[IPS_MAX_CAN_ID_SLOTS][L2_MLP_SHARED_EMB]; /* 1,024 floats */
    float W1[L2_MLP_SHARED_H][L2_MLP_SHARED_IN];        /*   984 floats */
    float b1[L2_MLP_SHARED_H];                          /*    24 floats */
    float W2[L2_OUT_DIM][L2_MLP_SHARED_H];              /*   120 floats */
    float b2[L2_OUT_DIM];                               /*     5 floats */
} L2MlpSharedF32Weights;

/* Optional full 8-byte AR(k=4) weights for Stage2_Temporal (Passo 2c) */
typedef struct {
    float W[8][L2_IN_DIM];
    float b[8];
} L2Ar8F32Weights;

/* Private Thread-2 causal 4-frame history ring per CAN ID (never read by Thread 1) */
typedef struct {
    uint8_t  hist[L2_HIST_K][8]; /* hist[0] = most recent committed frame */
    uint64_t last_ts_ns;
    uint32_t count;
} L2IdHistory;

typedef struct {
    float   sigma_res[L2_OUT_DIM]; /* Per-byte residual scale from Bloco 1 */
    float   tau_l2_soft;           /* Calibrated on Bloco 2 (anti-latch-up: routes to SOFT only!) */
    uint8_t trained;               /* 1 if ID has trained Level 2 weights */
    uint8_t active_mask;           /* Bitmask of predictable non-mux/non-noisy bytes (D0..D7) */
    uint8_t wrap_mask;             /* Bitmask of modulo-256 wrapping smooth bytes (D0..D7) */
    uint8_t _pad;
} L2IdCalParams;

typedef struct {
    uint8_t               variant;
    uint8_t               _pad[3];
    float                 eps_res;
    float                 global_tau_l2_soft;
    uint32_t              num_trained_ids;

    L2IdHistory          *histories;    /* Length IPS_MAX_CAN_ID_SLOTS (Thread 2 private) */
    L2IdCalParams        *cal_params;   /* Length IPS_MAX_CAN_ID_SLOTS */

    /* Variant-specific weight allocation (only the active variant is allocated) */
    L2ArF32Weights       *ar_f32;
    L2ArI16Weights       *ar_i16;
    L2MlpPerIdF32Weights *mlp_perid_f32;
    L2MlpPerIdI16Weights *mlp_perid_i16;
    L2MlpSharedF32Weights *mlp_shared_f32;

    /* Optional 8-byte AR(4) weights for Stage2_Temporal */
    L2Ar8F32Weights      *ar8_f32;
} Level2Engine;

typedef struct {
    uint8_t l2_zone;     /* L2_ZONE_SAFE or L2_ZONE_SOFT (Anti-Latch-Up: never HARD_BLOCK!) */
    uint8_t ready;       /* 1 if slot has >= 4 history frames & trained predictor */
    float   r_l2;        /* Max standardized residual across D0..D4 */
} Level2PhaseB1Result;

Level2Engine *level2_create(uint8_t variant, float eps_res);
void level2_destroy(Level2Engine *eng);
void level2_reset_histories(Level2Engine *eng);

/* Exact allocated memory bytes & active weight bytes for `n_active_ids` */
size_t level2_memory_bytes(const Level2Engine *eng);
size_t level2_active_weights_bytes(const Level2Engine *eng, uint32_t n_active_ids);

/* Load trained parameters per slot / shared */
void level2_set_id_cal(
    Level2Engine *eng,
    int32_t       slot,
    const float   sigma_res[5],
    float         tau_l2_soft
);

void level2_set_id_masks(
    Level2Engine *eng,
    int32_t       slot,
    uint8_t       active_mask,
    uint8_t       wrap_mask
);

void level2_set_ar_f32(
    Level2Engine *eng,
    int32_t       slot,
    const float  *W_5x33,
    const float  *b_5
);

void level2_set_ar_i16(
    Level2Engine  *eng,
    int32_t        slot,
    const int16_t *W_q_5x33,
    const float   *scale_5,
    const float   *b_5
);

void level2_set_mlp_perid_f32(
    Level2Engine *eng,
    int32_t       slot,
    const float  *W1_16x33,
    const float  *b1_16,
    const float  *W2_5x16,
    const float  *b2_5
);

void level2_set_mlp_perid_i16(
    Level2Engine  *eng,
    int32_t        slot,
    const int16_t *W1_q_16x33,
    const float   *s1_16,
    const float   *b1_16,
    const int16_t *W2_q_5x16,
    const float   *s2_5,
    const float   *b2_5
);

void level2_set_mlp_shared_f32(
    Level2Engine *eng,
    const float  *emb_128x8,
    const float  *W1_24x41,
    const float  *b1_24,
    const float  *W2_5x24,
    const float  *b2_5,
    const uint8_t *trained_mask_128
);

void level2_set_ar8_f32(
    Level2Engine *eng,
    int32_t       slot,
    const float  *W_8x33,
    const float  *b_8
);

/* Direct stateless prediction from explicit 32-byte (4x8) history + dt_ns */
void level2_predict_from_hist(
    const Level2Engine *eng,
    int32_t             slot,
    const uint8_t      *hist_32,
    uint64_t            dt_ns,
    float               out_pred_5[5]
);

int level2_predict_ar8_from_hist(
    const Level2Engine *eng,
    int32_t             slot,
    const uint8_t      *hist_32,
    uint64_t            dt_ns,
    float               out_pred_8[8]
);

/* Phase C (Thread 2 Sole Writer): commits approved frame monotonically to `caches`,
 * updates 4-frame history, pre-computes `pred_next[5]`, and publishes via Triple Buffer!
 * Returns 1 if committed, 0 if skipped (seq <= last_committed_seq). */
int level2_t2_commit_and_precompute(
    Level2Engine  *eng,
    IpsC11State   *caches,
    uint32_t       id_slot,
    uint64_t       frame_seq,
    uint64_t       ts_ns,
    const uint8_t  payload_8[8]
);

/* Phase B1 (Thread 1 Real-Time Path): O(1) residual check against pre-computed `pred_next[5]`. */
Level2PhaseB1Result level2_eval_phase_b1(
    const Level2Engine *eng,
    IpsC11State        *caches,
    int16_t             slot,
    uint8_t             g_eff,
    const uint8_t       d5[5]
);

/* Nanosecond C benchmarks (CLOCK_MONOTONIC_RAW) for Phase B1 and Phase C across 85-ID traffic */
uint64_t level2_bench_phase_b1_ns(
    const Level2Engine *eng,
    IpsC11State        *caches,
    const int16_t      *slots,
    const uint8_t      *payloads_5,
    int32_t             n_samples,
    uint64_t           *out_lat_ns
);

uint64_t level2_bench_phase_c_ns(
    Level2Engine   *eng,
    IpsC11State    *caches,
    const uint32_t *slots,
    const uint64_t *ts_ns_arr,
    const uint8_t  *payloads_8,
    int32_t         n_samples,
    uint64_t       *out_lat_ns
);

#ifdef __cplusplus
}
#endif

#endif /* CAN_IPS_V2_LEVEL2_PREDICTOR_H */
