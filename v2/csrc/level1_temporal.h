#ifndef CAN_IPS_V2_LEVEL1_TEMPORAL_H
#define CAN_IPS_V2_LEVEL1_TEMPORAL_H

#include "ips_caches_c11.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define L1_ZONE_SAFE          0u
#define L1_ZONE_SOFT          1u
#define L1_ZONE_HARD          2u

#define L1_MODE_OPEN_PNP      0u /* Unseen ID -> SOFT_SUSPECT (Plug-and-Play default) */
#define L1_MODE_PROVISIONED   1u /* Unseen ID -> HARD_BLOCK in Phase A (strict whitelist) */

typedef struct {
    double   mu_dt_ns;        /* Mean inter-arrival period from Bloco 1 */
    double   sigma_dt_ns;     /* Scale (std/MAD) of inter-arrival from Bloco 1 */
    float    sigma_delta[5];  /* Per-byte step scale |x_t - x_{t-1}| from Bloco 1 */
    float    sigma_ema[5];    /* Per-byte EMA residual scale |x_t - mu_ema| from Bloco 1 */
    float    tau_dt_soft;     /* Calibrated on Bloco 2 (Bonferroni alpha_soft / m) */
    float    tau_dt_hard;     /* Calibrated on Bloco 2 (Bonferroni alpha_hard / m) */
    float    tau_l1_soft;     /* Calibrated on Bloco 2 */
    float    tau_l1_hard;     /* Calibrated on Bloco 2 */
    uint8_t  calibrated;      /* 1 if ID has valid Bloco 1+2 statistics */
    uint8_t  _pad[3];
} Level1IdParams;

typedef struct {
    uint8_t        id_seen[256];              /* 2048-bit CAN ID bitmap (exact 256 bytes) */
    int16_t        id_to_slot[2048];          /* O(1) CAN ID -> slot [0..127], -1 if unseen */
    Level1IdParams params[IPS_MAX_CAN_ID_SLOTS];
    uint32_t       num_slots;
    uint8_t        id_mode;                   /* L1_MODE_OPEN_PNP or L1_MODE_PROVISIONED */
    uint8_t        g_max;                     /* Cap on gap_steps g_eff (default 2) */
    float          beta_ema;                  /* Weight on EMA term in R_L1 (default 0.5) */
    float          eps_payload;               /* Floor epsilon in R_L1 denominator (default 0.5) */
    float          global_tau_dt_soft;
    float          global_tau_dt_hard;
    float          global_tau_l1_soft;
    float          global_tau_l1_hard;
} Level1Engine;

typedef struct {
    uint8_t  id_is_seen;
    uint8_t  cadence_zone;    /* L1_ZONE_SAFE / SOFT / HARD */
    uint8_t  id_action_zone;  /* HARD if unseen in PROVISIONED, SOFT if unseen in OPEN, else SAFE */
    uint8_t  g_eff;           /* Real elapsed gap factor in [1..g_max] */
    int16_t  slot;
    float    r_dt;            /* Unilateral cadence anomaly score >= 0 */
} Level1PhaseAResult;

typedef struct {
    uint8_t  l1_zone;         /* L1_ZONE_SAFE / SOFT / HARD */
    uint8_t  warmed_up;
    float    r_l1;            /* Multi-scale derivative + EMA anomaly score >= 0 */
    float    r_deriv;
    float    r_ema;
} Level1PhaseB1Result;

Level1Engine *level1_create(uint8_t id_mode, uint8_t g_max, float beta_ema, float eps_payload);
void level1_destroy(Level1Engine *eng);
size_t level1_memory_bytes(const Level1Engine *eng);

/* Register a known CAN ID from Bloco 1 training (returns assigned slot [0..127] or -1 if full).
 * Capacity is checked BEFORE marking `id_seen` so overflow IDs never pollute Provisioned whitelist. */
int32_t level1_register_id_ex(
    Level1Engine *eng,
    uint16_t      can_id,
    double        mu_dt_ns,
    double        sigma_dt_ns,
    const float   sigma_delta[5],
    const float   sigma_ema[5],
    uint8_t       calibrated
);

int32_t level1_register_id(
    Level1Engine *eng,
    uint16_t      can_id,
    double        mu_dt_ns,
    double        sigma_dt_ns,
    const float   sigma_delta[5],
    const float   sigma_ema[5]
);

void level1_set_id_thresholds(
    Level1Engine *eng,
    int32_t       slot,
    float         tau_dt_soft,
    float         tau_dt_hard,
    float         tau_l1_soft,
    float         tau_l1_hard
);

void level1_set_global_thresholds(
    Level1Engine *eng,
    float         tau_dt_soft,
    float         tau_dt_hard,
    float         tau_l1_soft,
    float         tau_l1_hard
);

/* Fast O(1) ID bitmap check (256 bytes). */
int level1_is_id_seen(const Level1Engine *eng, uint16_t can_id);

/* Phase A (after bit 19): ID filter + cadence guard R_dt + real gap g_eff. */
Level1PhaseAResult level1_eval_phase_a(
    const Level1Engine *eng,
    IpsC11State        *caches,
    uint16_t            can_id,
    uint64_t            ts_ns
);

/* Phase B1 (after D4): causal derivative + EMA score R_L1 using g_eff from Phase A. */
Level1PhaseB1Result level1_eval_phase_b1(
    const Level1Engine *eng,
    IpsC11State        *caches,
    int16_t             slot,
    uint8_t             g_eff,
    const uint8_t       d5[5]
);

/* Nanosecond benchmark of full Level 1 (Phase A + Phase B1) in C via CLOCK_MONOTONIC_RAW. */
uint64_t level1_bench_ns(
    const Level1Engine *eng,
    IpsC11State        *caches,
    const uint16_t     *can_ids,
    const uint64_t     *ts_ns_arr,
    const uint8_t      *payloads_5,
    int32_t             n_samples,
    uint64_t           *out_lat_ns
);

#ifdef __cplusplus
}
#endif

#endif /* CAN_IPS_V2_LEVEL1_TEMPORAL_H */
