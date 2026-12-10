#define _POSIX_C_SOURCE 200809L

#include "level2_predictor.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t l2_now_monotonic_raw_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void *l2_alloc64(size_t bytes) {
    size_t padded = ((bytes + 63u) / 64u) * 64u;
    if (padded == 0u) padded = 64u;
    void *p = aligned_alloc(64, padded);
    if (p) memset(p, 0, padded);
    return p;
}

static inline float clamp255(float v) {
    if (v < 0.0f) return 0.0f;
    if (v > 255.0f) return 255.0f;
    return v;
}

static inline float clamp01(float v) {
    if (v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

static inline float wrap256_f(float v) {
    float p = fmodf(v, 256.0f);
    if (p < 0.0f) p += 256.0f;
    return p;
}

static inline float decode_pred_byte(float y_norm, uint8_t prev_b, uint8_t is_wrap) {
    if (is_wrap) {
        float delta = (y_norm - 0.5f) * 256.0f;
        return wrap256_f((float)prev_b + delta);
    }
    return clamp01(y_norm) * 255.0f;
}

static inline void build_feature_z33(
    const uint8_t *hist_32,
    uint64_t       dt_ns,
    uint8_t        wrap_mask,
    float          z[L2_IN_DIM]
) {
    const float inv255 = 1.0f / 255.0f;
    if (wrap_mask == 0u) {
        for (int i = 0; i < 32; i++) {
            z[i] = (float)hist_32[i] * inv255;
        }
    } else {
        const float inv256 = 1.0f / 256.0f;
        for (int k = 0; k < 4; k++) {
            for (int b = 0; b < 8; b++) {
                if (wrap_mask & (uint8_t)(1u << b)) {
                    int d = (int)hist_32[k * 8 + b] - (int)hist_32[b];
                    if (d >= 128) d -= 256;
                    else if (d < -128) d += 256;
                    z[k * 8 + b] = 0.5f + (float)d * inv256;
                } else {
                    z[k * 8 + b] = (float)hist_32[k * 8 + b] * inv255;
                }
            }
        }
    }
    float dt_ms = (float)((double)dt_ns * 1e-6);
    if (dt_ms < 0.0f) dt_ms = 0.0f;
    z[32] = log1pf(dt_ms);
}

Level2Engine *level2_create(uint8_t variant, float eps_res) {
    Level2Engine *eng = (Level2Engine *)calloc(1, sizeof(Level2Engine));
    if (!eng) return NULL;

    eng->variant = variant;
    eng->eps_res = (eps_res > 0.0f) ? eps_res : 0.5f;
    eng->global_tau_l2_soft = 6.0f;

    eng->histories = (L2IdHistory *)l2_alloc64(IPS_MAX_CAN_ID_SLOTS * sizeof(L2IdHistory));
    eng->cal_params = (L2IdCalParams *)l2_alloc64(IPS_MAX_CAN_ID_SLOTS * sizeof(L2IdCalParams));
    if (!eng->histories || !eng->cal_params) {
        level2_destroy(eng);
        return NULL;
    }

    for (uint32_t i = 0; i < IPS_MAX_CAN_ID_SLOTS; i++) {
        eng->cal_params[i].tau_l2_soft = eng->global_tau_l2_soft;
        eng->cal_params[i].active_mask = 0xFFu;
        eng->cal_params[i].wrap_mask = 0x00u;
        for (int b = 0; b < 5; b++) eng->cal_params[i].sigma_res[b] = 1.0f;
    }

    int ok = 1;
    if (variant == L2_VAR_AR_F32) {
        eng->ar_f32 = (L2ArF32Weights *)l2_alloc64(IPS_MAX_CAN_ID_SLOTS * sizeof(L2ArF32Weights));
        ok = (eng->ar_f32 != NULL);
    } else if (variant == L2_VAR_AR_I16) {
        eng->ar_i16 = (L2ArI16Weights *)l2_alloc64(IPS_MAX_CAN_ID_SLOTS * sizeof(L2ArI16Weights));
        ok = (eng->ar_i16 != NULL);
    } else if (variant == L2_VAR_MLP_PERID_F32) {
        eng->mlp_perid_f32 = (L2MlpPerIdF32Weights *)l2_alloc64(IPS_MAX_CAN_ID_SLOTS * sizeof(L2MlpPerIdF32Weights));
        ok = (eng->mlp_perid_f32 != NULL);
    } else if (variant == L2_VAR_MLP_PERID_I16) {
        eng->mlp_perid_i16 = (L2MlpPerIdI16Weights *)l2_alloc64(IPS_MAX_CAN_ID_SLOTS * sizeof(L2MlpPerIdI16Weights));
        ok = (eng->mlp_perid_i16 != NULL);
    } else if (variant == L2_VAR_MLP_SHARED_F32) {
        eng->mlp_shared_f32 = (L2MlpSharedF32Weights *)l2_alloc64(sizeof(L2MlpSharedF32Weights));
        ok = (eng->mlp_shared_f32 != NULL);
    } else {
        ok = 0;
    }

    if (!ok) {
        level2_destroy(eng);
        return NULL;
    }
    return eng;
}

void level2_destroy(Level2Engine *eng) {
    if (!eng) return;
    free(eng->histories);
    free(eng->cal_params);
    free(eng->ar_f32);
    free(eng->ar_i16);
    free(eng->mlp_perid_f32);
    free(eng->mlp_perid_i16);
    free(eng->mlp_shared_f32);
    free(eng->ar8_f32);
    free(eng);
}

void level2_reset_histories(Level2Engine *eng) {
    if (!eng || !eng->histories) return;
    memset(eng->histories, 0, IPS_MAX_CAN_ID_SLOTS * sizeof(L2IdHistory));
}

size_t level2_memory_bytes(const Level2Engine *eng) {
    if (!eng) return 0u;
    size_t tot = sizeof(Level2Engine)
               + IPS_MAX_CAN_ID_SLOTS * sizeof(L2IdHistory)
               + IPS_MAX_CAN_ID_SLOTS * sizeof(L2IdCalParams);
    if (eng->ar_f32) tot += IPS_MAX_CAN_ID_SLOTS * sizeof(L2ArF32Weights);
    if (eng->ar_i16) tot += IPS_MAX_CAN_ID_SLOTS * sizeof(L2ArI16Weights);
    if (eng->mlp_perid_f32) tot += IPS_MAX_CAN_ID_SLOTS * sizeof(L2MlpPerIdF32Weights);
    if (eng->mlp_perid_i16) tot += IPS_MAX_CAN_ID_SLOTS * sizeof(L2MlpPerIdI16Weights);
    if (eng->mlp_shared_f32) tot += sizeof(L2MlpSharedF32Weights);
    if (eng->ar8_f32) tot += IPS_MAX_CAN_ID_SLOTS * sizeof(L2Ar8F32Weights);
    return tot;
}

size_t level2_active_weights_bytes(const Level2Engine *eng, uint32_t n_active_ids) {
    if (!eng) return 0u;
    switch (eng->variant) {
        case L2_VAR_AR_F32:         return (size_t)n_active_ids * sizeof(L2ArF32Weights);
        case L2_VAR_AR_I16:         return (size_t)n_active_ids * sizeof(L2ArI16Weights);
        case L2_VAR_MLP_PERID_F32:  return (size_t)n_active_ids * sizeof(L2MlpPerIdF32Weights);
        case L2_VAR_MLP_PERID_I16:  return (size_t)n_active_ids * sizeof(L2MlpPerIdI16Weights);
        case L2_VAR_MLP_SHARED_F32: return sizeof(L2MlpSharedF32Weights);
        default:                    return 0u;
    }
}

void level2_set_id_cal(
    Level2Engine *eng,
    int32_t       slot,
    const float   sigma_res[5],
    float         tau_l2_soft
) {
    if (!eng || slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS) return;
    for (int b = 0; b < 5; b++) {
        eng->cal_params[slot].sigma_res[b] = sigma_res[b];
    }
    eng->cal_params[slot].tau_l2_soft = tau_l2_soft;
}

void level2_set_id_masks(
    Level2Engine *eng,
    int32_t       slot,
    uint8_t       active_mask,
    uint8_t       wrap_mask
) {
    if (!eng || slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS) return;
    eng->cal_params[slot].active_mask = active_mask;
    eng->cal_params[slot].wrap_mask = wrap_mask;
}

void level2_set_ar_f32(Level2Engine *eng, int32_t slot, const float *W_5x33, const float *b_5) {
    if (!eng || !eng->ar_f32 || slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS) return;
    memcpy(eng->ar_f32[slot].W, W_5x33, sizeof(eng->ar_f32[slot].W));
    memcpy(eng->ar_f32[slot].b, b_5, sizeof(eng->ar_f32[slot].b));
    if (!eng->cal_params[slot].trained) {
        eng->cal_params[slot].trained = 1u;
        eng->num_trained_ids++;
    }
}

void level2_set_ar_i16(
    Level2Engine  *eng,
    int32_t        slot,
    const int16_t *W_q_5x33,
    const float   *scale_5,
    const float   *b_5
) {
    if (!eng || !eng->ar_i16 || slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS) return;
    memcpy(eng->ar_i16[slot].W_q, W_q_5x33, sizeof(eng->ar_i16[slot].W_q));
    memcpy(eng->ar_i16[slot].scale, scale_5, sizeof(eng->ar_i16[slot].scale));
    memcpy(eng->ar_i16[slot].b, b_5, sizeof(eng->ar_i16[slot].b));
    if (!eng->cal_params[slot].trained) {
        eng->cal_params[slot].trained = 1u;
        eng->num_trained_ids++;
    }
}

void level2_set_mlp_perid_f32(
    Level2Engine *eng,
    int32_t       slot,
    const float  *W1_16x33,
    const float  *b1_16,
    const float  *W2_5x16,
    const float  *b2_5
) {
    if (!eng || !eng->mlp_perid_f32 || slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS) return;
    memcpy(eng->mlp_perid_f32[slot].W1, W1_16x33, sizeof(eng->mlp_perid_f32[slot].W1));
    memcpy(eng->mlp_perid_f32[slot].b1, b1_16, sizeof(eng->mlp_perid_f32[slot].b1));
    memcpy(eng->mlp_perid_f32[slot].W2, W2_5x16, sizeof(eng->mlp_perid_f32[slot].W2));
    memcpy(eng->mlp_perid_f32[slot].b2, b2_5, sizeof(eng->mlp_perid_f32[slot].b2));
    if (!eng->cal_params[slot].trained) {
        eng->cal_params[slot].trained = 1u;
        eng->num_trained_ids++;
    }
}

void level2_set_mlp_perid_i16(
    Level2Engine  *eng,
    int32_t        slot,
    const int16_t *W1_q_16x33,
    const float   *s1_16,
    const float   *b1_16,
    const int16_t *W2_q_5x16,
    const float   *s2_5,
    const float   *b2_5
) {
    if (!eng || !eng->mlp_perid_i16 || slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS) return;
    memcpy(eng->mlp_perid_i16[slot].W1_q, W1_q_16x33, sizeof(eng->mlp_perid_i16[slot].W1_q));
    memcpy(eng->mlp_perid_i16[slot].s1, s1_16, sizeof(eng->mlp_perid_i16[slot].s1));
    memcpy(eng->mlp_perid_i16[slot].b1, b1_16, sizeof(eng->mlp_perid_i16[slot].b1));
    memcpy(eng->mlp_perid_i16[slot].W2_q, W2_q_5x16, sizeof(eng->mlp_perid_i16[slot].W2_q));
    memcpy(eng->mlp_perid_i16[slot].s2, s2_5, sizeof(eng->mlp_perid_i16[slot].s2));
    memcpy(eng->mlp_perid_i16[slot].b2, b2_5, sizeof(eng->mlp_perid_i16[slot].b2));
    if (!eng->cal_params[slot].trained) {
        eng->cal_params[slot].trained = 1u;
        eng->num_trained_ids++;
    }
}

void level2_set_mlp_shared_f32(
    Level2Engine  *eng,
    const float   *emb_128x8,
    const float   *W1_24x41,
    const float   *b1_24,
    const float   *W2_5x24,
    const float   *b2_5,
    const uint8_t *trained_mask_128
) {
    if (!eng || !eng->mlp_shared_f32) return;
    memcpy(eng->mlp_shared_f32->emb, emb_128x8, sizeof(eng->mlp_shared_f32->emb));
    memcpy(eng->mlp_shared_f32->W1, W1_24x41, sizeof(eng->mlp_shared_f32->W1));
    memcpy(eng->mlp_shared_f32->b1, b1_24, sizeof(eng->mlp_shared_f32->b1));
    memcpy(eng->mlp_shared_f32->W2, W2_5x24, sizeof(eng->mlp_shared_f32->W2));
    memcpy(eng->mlp_shared_f32->b2, b2_5, sizeof(eng->mlp_shared_f32->b2));
    eng->num_trained_ids = 0u;
    for (uint32_t i = 0; i < IPS_MAX_CAN_ID_SLOTS; i++) {
        eng->cal_params[i].trained = trained_mask_128[i] ? 1u : 0u;
        if (eng->cal_params[i].trained) eng->num_trained_ids++;
    }
}

void level2_set_ar8_f32(Level2Engine *eng, int32_t slot, const float *W_8x33, const float *b_8) {
    if (!eng || slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS) return;
    if (!eng->ar8_f32) {
        eng->ar8_f32 = (L2Ar8F32Weights *)l2_alloc64(IPS_MAX_CAN_ID_SLOTS * sizeof(L2Ar8F32Weights));
        if (!eng->ar8_f32) return;
    }
    memcpy(eng->ar8_f32[slot].W, W_8x33, sizeof(eng->ar8_f32[slot].W));
    memcpy(eng->ar8_f32[slot].b, b_8, sizeof(eng->ar8_f32[slot].b));
}

/* ============================================================================
 * Forward Inference Kernels (Called in Phase C by Thread 2 — Off Critical Path)
 * ============================================================================ */

void level2_predict_from_hist(
    const Level2Engine *eng,
    int32_t             slot,
    const uint8_t      *hist_32,
    uint64_t            dt_ns,
    float               out_pred_5[5]
) {
    if (!eng || slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS || !eng->cal_params[slot].trained) {
        for (int b = 0; b < 5; b++) out_pred_5[b] = (float)hist_32[b];
        return;
    }

    uint8_t wm = eng->cal_params[slot].wrap_mask;
    float z[L2_IN_DIM];
    build_feature_z33(hist_32, dt_ns, wm, z);

    if (eng->variant == L2_VAR_AR_F32) {
        const L2ArF32Weights *w = &eng->ar_f32[slot];
        for (int o = 0; o < 5; o++) {
            float acc = w->b[o];
            const float *row = w->W[o];
            for (int j = 0; j < 33; j++) {
                acc += row[j] * z[j];
            }
            out_pred_5[o] = decode_pred_byte(acc, hist_32[o], (uint8_t)((wm >> o) & 1u));
        }
        return;
    }

    if (eng->variant == L2_VAR_AR_I16) {
        const L2ArI16Weights *w = &eng->ar_i16[slot];
        for (int o = 0; o < 5; o++) {
            float acc = 0.0f;
            const int16_t *row = w->W_q[o];
            for (int j = 0; j < 33; j++) {
                acc += (float)row[j] * z[j];
            }
            float y_norm = w->b[o] + acc * w->scale[o];
            out_pred_5[o] = decode_pred_byte(y_norm, hist_32[o], (uint8_t)((wm >> o) & 1u));
        }
        return;
    }

    if (eng->variant == L2_VAR_MLP_PERID_F32) {
        const L2MlpPerIdF32Weights *w = &eng->mlp_perid_f32[slot];
        float h[L2_MLP_PERID_H];
        for (int i = 0; i < (int)L2_MLP_PERID_H; i++) {
            float acc = w->b1[i];
            const float *row = w->W1[i];
            for (int j = 0; j < 33; j++) acc += row[j] * z[j];
            h[i] = (acc > 0.0f) ? acc : 0.0f; /* ReLU */
        }
        for (int o = 0; o < 5; o++) {
            float acc = w->b2[o];
            const float *row = w->W2[o];
            for (int i = 0; i < (int)L2_MLP_PERID_H; i++) acc += row[i] * h[i];
            /* Residual around last normalized byte z[o] (0.5 for wrap bytes) */
            out_pred_5[o] = decode_pred_byte(z[o] + acc, hist_32[o], (uint8_t)((wm >> o) & 1u));
        }
        return;
    }

    if (eng->variant == L2_VAR_MLP_PERID_I16) {
        const L2MlpPerIdI16Weights *w = &eng->mlp_perid_i16[slot];
        float h[L2_MLP_PERID_H];
        for (int i = 0; i < (int)L2_MLP_PERID_H; i++) {
            float acc = 0.0f;
            const int16_t *row = w->W1_q[i];
            for (int j = 0; j < 33; j++) acc += (float)row[j] * z[j];
            float v = w->b1[i] + acc * w->s1[i];
            h[i] = (v > 0.0f) ? v : 0.0f;
        }
        for (int o = 0; o < 5; o++) {
            float acc = 0.0f;
            const int16_t *row = w->W2_q[o];
            for (int i = 0; i < (int)L2_MLP_PERID_H; i++) acc += (float)row[i] * h[i];
            float delta = w->b2[o] + acc * w->s2[o];
            out_pred_5[o] = decode_pred_byte(z[o] + delta, hist_32[o], (uint8_t)((wm >> o) & 1u));
        }
        return;
    }

    if (eng->variant == L2_VAR_MLP_SHARED_F32) {
        const L2MlpSharedF32Weights *w = eng->mlp_shared_f32;
        float x_in[L2_MLP_SHARED_IN];
        memcpy(x_in, w->emb[slot], L2_MLP_SHARED_EMB * sizeof(float));
        memcpy(x_in + L2_MLP_SHARED_EMB, z, L2_IN_DIM * sizeof(float));

        float h[L2_MLP_SHARED_H];
        for (int i = 0; i < (int)L2_MLP_SHARED_H; i++) {
            float acc = w->b1[i];
            const float *row = w->W1[i];
            for (int j = 0; j < (int)L2_MLP_SHARED_IN; j++) acc += row[j] * x_in[j];
            h[i] = (acc > 0.0f) ? acc : 0.0f;
        }
        for (int o = 0; o < 5; o++) {
            float acc = w->b2[o];
            const float *row = w->W2[o];
            for (int i = 0; i < (int)L2_MLP_SHARED_H; i++) acc += row[i] * h[i];
            out_pred_5[o] = decode_pred_byte(z[o] + acc, hist_32[o], (uint8_t)((wm >> o) & 1u));
        }
    }
}

int level2_predict_ar8_from_hist(
    const Level2Engine *eng,
    int32_t             slot,
    const uint8_t      *hist_32,
    uint64_t            dt_ns,
    float               out_pred_8[8]
) {
    if (!eng || !eng->ar8_f32 || slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS || !eng->cal_params[slot].trained) {
        return 0;
    }
    uint8_t wm = eng->cal_params[slot].wrap_mask;
    float z[L2_IN_DIM];
    build_feature_z33(hist_32, dt_ns, wm, z);
    const L2Ar8F32Weights *w = &eng->ar8_f32[slot];
    for (int o = 0; o < 8; o++) {
        float acc = w->b[o];
        const float *row = w->W[o];
        for (int j = 0; j < 33; j++) acc += row[j] * z[j];
        out_pred_8[o] = decode_pred_byte(acc, hist_32[o], (uint8_t)((wm >> o) & 1u));
    }
    return 1;
}

/* ============================================================================
 * Phase C (Thread 2 Sole Writer) & Phase B1 (Thread 1 Real-Time Path)
 * ============================================================================ */

int level2_t2_commit_and_precompute(
    Level2Engine  *eng,
    IpsC11State   *caches,
    uint32_t       id_slot,
    uint64_t       frame_seq,
    uint64_t       ts_ns,
    const uint8_t  payload_8[8]
) {
    if (!eng || !caches || id_slot >= caches->max_id_slots) return 0;

    CanIdTemporalState *auth = &caches->authoritative_state[id_slot];
    if (frame_seq <= auth->last_committed_seq) {
        caches->late_s2_state_skips++;
        return 0;
    }

    /* Update Thread-2-private 4-frame history ring */
    L2IdHistory *h = &eng->histories[id_slot];
    uint64_t dt_ns = (h->count > 0u && ts_ns >= h->last_ts_ns) ? (ts_ns - h->last_ts_ns) : 0ULL;
    for (int k = (int)L2_HIST_K - 1; k > 0; k--) {
        memcpy(h->hist[k], h->hist[k - 1], 8u);
    }
    memcpy(h->hist[0], payload_8, 8u);
    h->last_ts_ns = ts_ns;
    if (h->count < 0xFFFFFFFFu) h->count++;

    /* Update incremental EMA/dt fields on authoritative_state (same math as ips_c11_t2_commit_temporal) */
    if (auth->warmup_count == 0u) {
        for (int b = 0; b < 5; b++) auth->ema_q8[b] = (uint16_t)((uint16_t)payload_8[b] << 8);
        auth->dt_mean_ns = 0u;
        auth->dt_std_ns = 0u;
    } else {
        uint64_t dt = (ts_ns >= auth->last_valid_ns) ? (ts_ns - auth->last_valid_ns) : 0ULL;
        uint32_t dt32 = (dt > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)dt;
        if (auth->warmup_count == 1u) {
            auth->dt_mean_ns = dt32;
            auth->dt_std_ns = dt32 / 4u;
        } else {
            int64_t diff = (int64_t)dt32 - (int64_t)auth->dt_mean_ns;
            auth->dt_mean_ns = (uint32_t)((int64_t)auth->dt_mean_ns + (diff >> 4));
            uint32_t abs_d = (uint32_t)(diff < 0 ? -diff : diff);
            int64_t sdiff = (int64_t)abs_d - (int64_t)auth->dt_std_ns;
            auth->dt_std_ns = (uint32_t)((int64_t)auth->dt_std_ns + (sdiff >> 4));
        }
        for (int b = 0; b < 5; b++) {
            int32_t x_q8 = (int32_t)((uint32_t)payload_8[b] << 8);
            int32_t cur = (int32_t)auth->ema_q8[b];
            auth->ema_q8[b] = (uint16_t)(cur + ((x_q8 - cur) >> 4));
        }
    }

    auth->last_committed_seq = frame_seq;
    auth->last_valid_ns = ts_ns;
    memcpy(auth->last_payload, payload_8, 8u);
    if (auth->warmup_count < 0xFFFFu) auth->warmup_count++;

    /* Pre-compute next 5-byte prediction off the critical path when >= 4 history frames exist */
    if (h->count >= L2_HIST_K && eng->cal_params[id_slot].trained) {
        level2_predict_from_hist(eng, (int32_t)id_slot, &h->hist[0][0], dt_ns, auth->pred_next);
    } else {
        for (int b = 0; b < 5; b++) auth->pred_next[b] = (float)payload_8[b];
    }

    /* Publish complete snapshot (including pred_next[5]) via SPSC Triple Buffer */
    CanIdTripleBuf *tb = &caches->triple_bufs[id_slot];
    tb->buf[tb->write_idx] = *auth;
    uint8_t prev = atomic_exchange_explicit(
        &tb->ready_idx,
        (uint8_t)(tb->write_idx | 0x80u),
        memory_order_acq_rel
    );
    tb->write_idx = (uint8_t)(prev & 0x03u);
    return 1;
}

Level2PhaseB1Result level2_eval_phase_b1(
    const Level2Engine *eng,
    IpsC11State        *caches,
    int16_t             slot,
    uint8_t             g_eff,
    const uint8_t       d5[5]
) {
    Level2PhaseB1Result out;
    out.l2_zone = L2_ZONE_SAFE;
    out.ready = 0u;
    out.r_l2 = 0.0f;

    if (!eng || !caches || slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS) return out;
    const L2IdCalParams *cp = &eng->cal_params[slot];
    if (!cp->trained) return out;
    uint8_t am = cp->active_mask;
    if ((am & 0x1Fu) == 0u) return out;
    uint8_t wm = cp->wrap_mask;

    const CanIdTemporalState *snap = ips_c11_t1_read_temporal(caches, (uint32_t)slot);
    if (!snap || snap->warmup_count < (uint16_t)L2_HIST_K) return out;

    out.ready = 1u;
    float sqrt_g = (g_eff <= 1u) ? 1.0f : sqrtf((float)g_eff);
    float eps = eng->eps_res;
    float max_r = 0.0f;
    for (int b = 0; b < 5; b++) {
        if (!(am & (uint8_t)(1u << b))) continue;
        float err = fabsf((float)d5[b] - snap->pred_next[b]);
        if (wm & (uint8_t)(1u << b)) {
            float c = 256.0f - err;
            if (c < err) err = c;
        }
        float r = err / (sqrt_g * cp->sigma_res[b] + eps);
        if (r > max_r) max_r = r;
    }
    out.r_l2 = max_r;
    /* Anti-Latch-Up Invariant: stateful predictor routes ONLY to SOFT_SUSPECT */
    if (max_r >= cp->tau_l2_soft) {
        out.l2_zone = L2_ZONE_SOFT;
    }
    return out;
}

/* ============================================================================
 * Nanosecond Benchmarks (Phase B1 & Phase C across realistic 85-ID traffic)
 * ============================================================================ */

uint64_t level2_bench_phase_b1_ns(
    const Level2Engine *eng,
    IpsC11State        *caches,
    const int16_t      *slots,
    const uint8_t      *payloads_5,
    int32_t             n_samples,
    uint64_t           *out_lat_ns
) {
    volatile uint64_t sink = 0u;
    for (int32_t i = 0; i < n_samples; i++) {
        int16_t sl = slots[i];
        const uint8_t *p5 = payloads_5 + (size_t)i * 5u;
        uint64_t t0 = l2_now_monotonic_raw_ns();
        Level2PhaseB1Result r = level2_eval_phase_b1(eng, caches, sl, 1u, p5);
        uint64_t t1 = l2_now_monotonic_raw_ns();
        out_lat_ns[i] = t1 - t0;
        sink += (uint64_t)r.l2_zone + (r.r_l2 > 1.0f ? 1u : 0u);
    }
    return (uint64_t)sink;
}

uint64_t level2_bench_phase_c_ns(
    Level2Engine   *eng,
    IpsC11State    *caches,
    const uint32_t *slots,
    const uint64_t *ts_ns_arr,
    const uint8_t  *payloads_8,
    int32_t         n_samples,
    uint64_t       *out_lat_ns
) {
    volatile uint64_t committed = 0u;
    uint64_t seq = 1000000000ULL;
    for (int32_t i = 0; i < n_samples; i++) {
        uint32_t sl = slots[i];
        uint64_t ts = ts_ns_arr[i];
        const uint8_t *p8 = payloads_8 + (size_t)i * 8u;
        seq++;
        uint64_t t0 = l2_now_monotonic_raw_ns();
        int ok = level2_t2_commit_and_precompute(eng, caches, sl, seq, ts, p8);
        uint64_t t1 = l2_now_monotonic_raw_ns();
        out_lat_ns[i] = t1 - t0;
        committed += (uint64_t)ok;
    }
    return (uint64_t)committed;
}
