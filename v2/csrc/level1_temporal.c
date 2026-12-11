#define _POSIX_C_SOURCE 200809L

#include "level1_temporal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t l1_now_monotonic_raw_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

Level1Engine *level1_create(uint8_t id_mode, uint8_t g_max, float beta_ema, float eps_payload) {
    Level1Engine *eng = (Level1Engine *)calloc(1, sizeof(Level1Engine));
    if (!eng) return NULL;

    for (int i = 0; i < 2048; i++) {
        eng->id_to_slot[i] = -1;
    }
    eng->id_mode = id_mode;
    eng->g_max = (g_max >= 1u) ? g_max : 2u;
    eng->beta_ema = beta_ema;
    eng->eps_payload = (eps_payload > 0.0f) ? eps_payload : 0.5f;
    eng->global_tau_dt_soft = 3.0f;
    eng->global_tau_dt_hard = 5.0f;
    eng->global_tau_l1_soft = 6.0f;
    eng->global_tau_l1_hard = 12.0f;
    return eng;
}

void level1_destroy(Level1Engine *eng) {
    free(eng);
}

size_t level1_memory_bytes(const Level1Engine *eng) {
    return eng ? sizeof(Level1Engine) : 0u;
}

int32_t level1_register_id_ex(
    Level1Engine *eng,
    uint16_t      can_id,
    double        mu_dt_ns,
    double        sigma_dt_ns,
    const float   sigma_delta[5],
    const float   sigma_ema[5],
    uint8_t       calibrated
) {
    if (!eng) return -1;
    uint16_t id11 = (uint16_t)(can_id & 0x7FFu);

    int16_t slot = eng->id_to_slot[id11];
    if (slot < 0) {
        /* Check slot capacity BEFORE marking id_seen bitmap (never pollute Provisioned whitelist!) */
        if (eng->num_slots >= IPS_MAX_CAN_ID_SLOTS) {
            return -1;
        }
        slot = (int16_t)(eng->num_slots++);
        eng->id_to_slot[id11] = slot;
    }

    /* Mark in 256-byte bitmap only after a valid slot is guaranteed */
    eng->id_seen[id11 >> 3] |= (uint8_t)(1u << (id11 & 7u));

    Level1IdParams *p = &eng->params[slot];
    p->mu_dt_ns = mu_dt_ns;
    p->sigma_dt_ns = sigma_dt_ns;
    for (int b = 0; b < 5; b++) {
        p->sigma_delta[b] = sigma_delta[b];
        p->sigma_ema[b] = sigma_ema[b];
    }
    p->tau_dt_soft = eng->global_tau_dt_soft;
    p->tau_dt_hard = eng->global_tau_dt_hard;
    p->tau_l1_soft = eng->global_tau_l1_soft;
    p->tau_l1_hard = eng->global_tau_l1_hard;
    p->calibrated = calibrated ? 1u : 0u;
    return (int32_t)slot;
}

int32_t level1_register_id(
    Level1Engine *eng,
    uint16_t      can_id,
    double        mu_dt_ns,
    double        sigma_dt_ns,
    const float   sigma_delta[5],
    const float   sigma_ema[5]
) {
    return level1_register_id_ex(eng, can_id, mu_dt_ns, sigma_dt_ns, sigma_delta, sigma_ema, 1u);
}

void level1_set_id_thresholds(
    Level1Engine *eng,
    int32_t       slot,
    float         tau_dt_soft,
    float         tau_dt_hard,
    float         tau_l1_soft,
    float         tau_l1_hard
) {
    if (!eng || slot < 0 || (uint32_t)slot >= eng->num_slots) return;
    Level1IdParams *p = &eng->params[slot];
    p->tau_dt_soft = tau_dt_soft;
    p->tau_dt_hard = tau_dt_hard;
    p->tau_l1_soft = tau_l1_soft;
    p->tau_l1_hard = tau_l1_hard;
}

void level1_set_global_thresholds(
    Level1Engine *eng,
    float         tau_dt_soft,
    float         tau_dt_hard,
    float         tau_l1_soft,
    float         tau_l1_hard
) {
    if (!eng) return;
    eng->global_tau_dt_soft = tau_dt_soft;
    eng->global_tau_dt_hard = tau_dt_hard;
    eng->global_tau_l1_soft = tau_l1_soft;
    eng->global_tau_l1_hard = tau_l1_hard;
}

int level1_is_id_seen(const Level1Engine *eng, uint16_t can_id) {
    uint16_t id11 = (uint16_t)(can_id & 0x7FFu);
    return (eng->id_seen[id11 >> 3] & (uint8_t)(1u << (id11 & 7u))) ? 1 : 0;
}

Level1PhaseAResult level1_eval_phase_a(
    const Level1Engine *eng,
    IpsC11State        *caches,
    uint16_t            can_id,
    uint64_t            ts_ns
) {
    Level1PhaseAResult out;
    memset(&out, 0, sizeof(out));
    out.g_eff = 1u;
    out.slot = -1;

    uint16_t id11 = (uint16_t)(can_id & 0x7FFu);
    int seen = (eng->id_seen[id11 >> 3] & (uint8_t)(1u << (id11 & 7u))) ? 1 : 0;
    out.id_is_seen = (uint8_t)seen;

    if (!seen) {
        out.id_action_zone = (eng->id_mode == L1_MODE_PROVISIONED) ? L1_ZONE_HARD : L1_ZONE_SOFT;
        return out;
    }

    int16_t slot = eng->id_to_slot[id11];
    out.slot = slot;
    if (slot < 0 || !caches) return out;

    const Level1IdParams *p = &eng->params[slot];
    const CanIdTemporalState *snap = ips_c11_t1_read_temporal(caches, (uint32_t)slot);
    if (!p->calibrated || !snap || snap->warmup_count < 2u || p->mu_dt_ns <= 0.0) {
        return out;
    }

    double dt_ns = (ts_ns >= snap->last_valid_ns) ? (double)(ts_ns - snap->last_valid_ns) : 0.0;

    /* Unilateral cadence guard R_dt >= 0 (penalizes only accelerated inter-arrivals dt < mu_dt) */
    double eps_dt = 50000.0; /* 50 us floor */
    double rel_eps = 0.05 * p->mu_dt_ns;
    if (rel_eps > eps_dt) eps_dt = rel_eps;

    double raw = (p->mu_dt_ns - dt_ns) / (p->sigma_dt_ns + eps_dt);
    float r_dt = (raw > 0.0) ? (float)raw : 0.0f;
    out.r_dt = r_dt;

    if (r_dt >= p->tau_dt_hard) {
        out.cadence_zone = L1_ZONE_HARD;
    } else if (r_dt >= p->tau_dt_soft) {
        out.cadence_zone = L1_ZONE_SOFT;
    } else {
        out.cadence_zone = L1_ZONE_SAFE;
    }

    /* Real elapsed gap factor g_eff in [1..g_max] (decoupled from pending_s2_count!) */
    if (dt_ns > 1.5 * p->mu_dt_ns) {
        double ratio = dt_ns / p->mu_dt_ns;
        uint32_t g = (uint32_t)llround(ratio);
        if (g < 1u) g = 1u;
        if (g > (uint32_t)eng->g_max) g = (uint32_t)eng->g_max;
        out.g_eff = (uint8_t)g;
    } else {
        out.g_eff = 1u;
    }

    return out;
}

Level1PhaseB1Result level1_eval_phase_b1(
    const Level1Engine *eng,
    IpsC11State        *caches,
    int16_t             slot,
    uint8_t             g_eff,
    const uint8_t       d5[5]
) {
    Level1PhaseB1Result out;
    memset(&out, 0, sizeof(out));

    if (slot < 0 || !caches || (uint32_t)slot >= eng->num_slots) {
        return out;
    }

    const Level1IdParams *p = &eng->params[slot];
    const CanIdTemporalState *snap = ips_c11_t1_read_temporal(caches, (uint32_t)slot);
    if (!p->calibrated || !snap || snap->warmup_count < 2u) {
        return out;
    }

    out.warmed_up = 1u;
    float sqrt_g = (g_eff <= 1u) ? 1.0f : sqrtf((float)g_eff);
    float eps = eng->eps_payload;

    float max_deriv = 0.0f;
    float sum_ema = 0.0f;
    for (int b = 0; b < 5; b++) {
        float x = (float)d5[b];
        float prev = (float)snap->last_payload[b];
        float d_abs = fabsf(x - prev);
        float z_d = d_abs / (sqrt_g * p->sigma_delta[b] + eps);
        if (z_d > max_deriv) max_deriv = z_d;

        float ema = (float)snap->ema_q8[b] * (1.0f / 256.0f);
        float e_abs = fabsf(x - ema);
        sum_ema += e_abs / (p->sigma_ema[b] + eps);
    }

    float r_ema = 0.2f * sum_ema;
    float r_l1 = max_deriv + eng->beta_ema * r_ema;
    out.r_deriv = max_deriv;
    out.r_ema = r_ema;
    out.r_l1 = r_l1;

    if (r_l1 >= p->tau_l1_hard) {
        out.l1_zone = L1_ZONE_HARD;
    } else if (r_l1 >= p->tau_l1_soft) {
        out.l1_zone = L1_ZONE_SOFT;
    } else {
        out.l1_zone = L1_ZONE_SAFE;
    }

    return out;
}

uint64_t level1_bench_ns(
    const Level1Engine *eng,
    IpsC11State        *caches,
    const uint16_t     *can_ids,
    const uint64_t     *ts_ns_arr,
    const uint8_t      *payloads_5,
    int32_t             n_samples,
    uint64_t           *out_lat_ns
) {
    volatile uint64_t sink = 0u;
    for (int32_t i = 0; i < n_samples; i++) {
        uint16_t cid = can_ids[i];
        uint64_t ts = ts_ns_arr[i];
        const uint8_t *p5 = payloads_5 + (size_t)i * 5u;

        uint64_t t0 = l1_now_monotonic_raw_ns();
        Level1PhaseAResult ra = level1_eval_phase_a(eng, caches, cid, ts);
        Level1PhaseB1Result rb = level1_eval_phase_b1(eng, caches, ra.slot, ra.g_eff, p5);
        uint64_t t1 = l1_now_monotonic_raw_ns();

        out_lat_ns[i] = t1 - t0;
        sink += (uint64_t)(ra.cadence_zone + rb.l1_zone + ra.id_action_zone);
    }
    return (uint64_t)sink;
}
