#define _POSIX_C_SOURCE 200809L

#include "level3_cross_id.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t l3_now_monotonic_raw_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void *l3_alloc_zero(size_t bytes) {
    if (bytes == 0u) bytes = 64u;
    void *p = calloc(1u, bytes);
    return p;
}

static inline const PerIdKvEntry *kv_t1_acquire(PerIdKvTripleBuf *tb) {
    uint8_t r = atomic_load_explicit(&tb->ready_idx, memory_order_acquire);
    if (r & 0x80u) {
        uint8_t prev = atomic_exchange_explicit(
            &tb->ready_idx,
            (uint8_t)(tb->read_idx & 0x03u),
            memory_order_acq_rel
        );
        tb->read_idx = (uint8_t)(prev & 0x03u);
    }
    return &tb->buf[tb->read_idx];
}

static inline const L3Fifo16Snapshot *fifo_t1_acquire(L3Fifo16TripleBuf *tb) {
    uint8_t r = atomic_load_explicit(&tb->ready_idx, memory_order_acquire);
    if (r & 0x80u) {
        uint8_t prev = atomic_exchange_explicit(
            &tb->ready_idx,
            (uint8_t)(tb->read_idx & 0x03u),
            memory_order_acq_rel
        );
        tb->read_idx = (uint8_t)(prev & 0x03u);
    }
    return &tb->buf[tb->read_idx];
}

Level3Engine *level3_create(uint8_t variant, uint32_t max_calibrated, float eps_res) {
    Level3Engine *eng = (Level3Engine *)l3_alloc_zero(sizeof(Level3Engine));
    if (!eng) return NULL;

    eng->variant = variant;
    eng->eps_res = (eps_res > 0.0f) ? eps_res : 0.5f;
    eng->tau0_ms = 10.0f;
    eng->max_calibrated = (max_calibrated > 0u && max_calibrated <= IPS_MAX_CAN_ID_SLOTS)
        ? max_calibrated
        : 32u;
    eng->num_calibrated = 0u;

    eng->kv_cache = (PerIdKvTripleBuf *)l3_alloc_zero(
        sizeof(PerIdKvTripleBuf) * IPS_MAX_CAN_ID_SLOTS
    );
    eng->suspect_masked = (_Atomic uint8_t *)l3_alloc_zero(
        sizeof(_Atomic uint8_t) * IPS_MAX_CAN_ID_SLOTS
    );
    eng->t1_local_suspect_until_ns = (uint64_t *)l3_alloc_zero(
        sizeof(uint64_t) * IPS_MAX_CAN_ID_SLOTS
    );
    eng->last_committed_seq = (uint64_t *)l3_alloc_zero(
        sizeof(uint64_t) * IPS_MAX_CAN_ID_SLOTS
    );
    eng->slot_stats = (L3SlotStats *)l3_alloc_zero(
        sizeof(L3SlotStats) * IPS_MAX_CAN_ID_SLOTS
    );
    eng->cal_params = (L3IdCalParams *)l3_alloc_zero(
        sizeof(L3IdCalParams) * IPS_MAX_CAN_ID_SLOTS
    );
    eng->l3_slot_map = (int16_t *)l3_alloc_zero(
        sizeof(int16_t) * IPS_MAX_CAN_ID_SLOTS
    );

    if (!eng->kv_cache || !eng->suspect_masked || !eng->t1_local_suspect_until_ns ||
        !eng->last_committed_seq || !eng->slot_stats || !eng->cal_params || !eng->l3_slot_map) {
        level3_destroy(eng);
        return NULL;
    }

    if (variant == L3_VAR_ATTN_FIFO) {
        eng->fifo16_tb = (L3Fifo16TripleBuf *)l3_alloc_zero(sizeof(L3Fifo16TripleBuf));
        if (!eng->fifo16_tb) {
            level3_destroy(eng);
            return NULL;
        }
    }

    if (variant == L3_VAR_ATTN || variant == L3_VAR_ATTN_FIFO) {
        eng->attn_weights = (L3AttnIdWeights *)l3_alloc_zero(
            sizeof(L3AttnIdWeights) * eng->max_calibrated
        );
        if (!eng->attn_weights) {
            level3_destroy(eng);
            return NULL;
        }
    } else if (variant == L3_VAR_LINEAR) {
        eng->linear_weights = (L3LinearIdWeights *)l3_alloc_zero(
            sizeof(L3LinearIdWeights) * eng->max_calibrated
        );
        if (!eng->linear_weights) {
            level3_destroy(eng);
            return NULL;
        }
    }

    for (uint32_t s = 0u; s < IPS_MAX_CAN_ID_SLOTS; s++) {
        eng->l3_slot_map[s] = -1;
        eng->slot_stats[s].t_max_ns = 500000000ULL;
        for (int b = 0; b < 8; b++) {
            eng->slot_stats[s].inv_std[b] = 1.0f;
        }
    }

    level3_reset_state(eng);
    return eng;
}

void level3_destroy(Level3Engine *eng) {
    if (!eng) return;
    free(eng->kv_cache);
    free(eng->fifo16_tb);
    free(eng->suspect_masked);
    free(eng->t1_local_suspect_until_ns);
    free(eng->last_committed_seq);
    free(eng->slot_stats);
    free(eng->cal_params);
    free(eng->l3_slot_map);
    free(eng->attn_weights);
    free(eng->linear_weights);
    free(eng);
}

void level3_reset_state(Level3Engine *eng) {
    if (!eng) return;
    for (uint32_t s = 0u; s < IPS_MAX_CAN_ID_SLOTS; s++) {
        memset(&eng->kv_cache[s].buf, 0, sizeof(eng->kv_cache[s].buf));
        atomic_init(&eng->kv_cache[s].ready_idx, 1u);
        eng->kv_cache[s].write_idx = 0u;
        eng->kv_cache[s].read_idx = 2u;

        atomic_init(&eng->suspect_masked[s], 0u);
        eng->t1_local_suspect_until_ns[s] = 0ULL;
        eng->last_committed_seq[s] = 0ULL;
    }
    if (eng->fifo16_tb) {
        memset(&eng->fifo16_tb->buf, 0, sizeof(eng->fifo16_tb->buf));
        atomic_init(&eng->fifo16_tb->ready_idx, 1u);
        eng->fifo16_tb->write_idx = 0u;
        eng->fifo16_tb->read_idx = 2u;
    }
}

size_t level3_memory_bytes(const Level3Engine *eng) {
    if (!eng) return 0u;
    size_t tot = sizeof(Level3Engine);
    tot += sizeof(PerIdKvTripleBuf) * IPS_MAX_CAN_ID_SLOTS;
    tot += sizeof(_Atomic uint8_t) * IPS_MAX_CAN_ID_SLOTS;
    tot += sizeof(uint64_t) * IPS_MAX_CAN_ID_SLOTS; /* t1_local_suspect_until_ns */
    tot += sizeof(uint64_t) * IPS_MAX_CAN_ID_SLOTS; /* last_committed_seq */
    tot += sizeof(L3SlotStats) * IPS_MAX_CAN_ID_SLOTS;
    tot += sizeof(L3IdCalParams) * IPS_MAX_CAN_ID_SLOTS;
    tot += sizeof(int16_t) * IPS_MAX_CAN_ID_SLOTS;
    if (eng->fifo16_tb) {
        tot += sizeof(L3Fifo16TripleBuf);
    }
    if (eng->attn_weights) {
        tot += sizeof(L3AttnIdWeights) * eng->max_calibrated;
    }
    if (eng->linear_weights) {
        tot += sizeof(L3LinearIdWeights) * eng->max_calibrated;
    }
    return tot;
}

size_t level3_active_weights_bytes(const Level3Engine *eng) {
    if (!eng) return 0u;
    size_t tot = 0u;
    if (eng->attn_weights) {
        tot += sizeof(eng->W_K) + sizeof(eng->b_K);
        tot += sizeof(L3AttnIdWeights) * eng->num_calibrated;
    } else if (eng->linear_weights) {
        tot += sizeof(L3LinearIdWeights) * eng->num_calibrated;
    }
    return tot;
}

void level3_set_slot_stats(
    Level3Engine *eng,
    int32_t       slot,
    const float   mu[8],
    const float   inv_std[8],
    uint64_t      t_max_ns
) {
    if (!eng || slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS) return;
    L3SlotStats *st = &eng->slot_stats[slot];
    memcpy(st->mu, mu, sizeof(float) * 8u);
    memcpy(st->inv_std, inv_std, sizeof(float) * 8u);
    st->t_max_ns = t_max_ns;
    st->stats_ready = 1u;
}

void level3_set_shared_key(
    Level3Engine *eng,
    const float  *W_K_16x8,
    const float  *b_K_16
) {
    if (!eng || !W_K_16x8 || !b_K_16) return;
    memcpy(eng->W_K, W_K_16x8, sizeof(float) * L3_KEY_DIM * 8u);
    memcpy(eng->b_K, b_K_16, sizeof(float) * L3_KEY_DIM);
}

void level3_set_id_cal(
    Level3Engine *eng,
    int32_t       slot,
    const float   sigma_l3[5],
    float         tau_l3_soft,
    float         tau_l3_s2,
    uint8_t       l3_active_mask
) {
    if (!eng || slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS) return;
    L3IdCalParams *cp = &eng->cal_params[slot];
    memcpy(cp->sigma_l3, sigma_l3, sizeof(float) * L3_OUT_DIM);
    cp->tau_l3_soft = tau_l3_soft;
    cp->tau_l3_s2 = tau_l3_s2;
    cp->l3_active_mask = (uint8_t)(l3_active_mask & 0x1Fu);
    cp->calibrated = (cp->l3_active_mask != 0u) ? 1u : 0u;
}

static int32_t alloc_or_get_cal_idx(Level3Engine *eng, int32_t slot) {
    if (!eng || slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS) return -1;
    int16_t existing = eng->l3_slot_map[slot];
    if (existing >= 0) return (int32_t)existing;
    if (eng->num_calibrated >= eng->max_calibrated) return -1;
    int32_t idx = (int32_t)eng->num_calibrated;
    eng->num_calibrated++;
    eng->l3_slot_map[slot] = (int16_t)idx;
    return idx;
}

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
) {
    if (!eng || !eng->attn_weights || num_partners > L3_MAX_PARTNERS) return -1;
    int32_t idx = alloc_or_get_cal_idx(eng, slot);
    if (idx < 0) return -1;
    L3AttnIdWeights *w = &eng->attn_weights[idx];
    memset(w, 0, sizeof(*w));
    w->num_partners = num_partners;
    if (num_partners > 0u) {
        memcpy(w->partner_slots, partner_slots, sizeof(uint16_t) * num_partners);
    }
    memcpy(w->q, q_2x8, sizeof(w->q));
    memcpy(w->a_bias, a_bias_2x16, sizeof(w->a_bias));
    memcpy(w->gamma, gamma_2, sizeof(w->gamma));
    memcpy(w->head_gate, head_gate_5, sizeof(w->head_gate));
    memcpy(w->W_V, W_V_16x5x8, sizeof(w->W_V));
    memcpy(w->b_V, b_V_16x5, sizeof(w->b_V));
    return idx;
}

int32_t level3_set_linear_weights(
    Level3Engine   *eng,
    int32_t         slot,
    const uint16_t *partner_slots,
    uint8_t         num_partners,
    const float    *W_5x128,
    const float    *b_5
) {
    if (!eng || !eng->linear_weights || num_partners > L3_MAX_PARTNERS) return -1;
    int32_t idx = alloc_or_get_cal_idx(eng, slot);
    if (idx < 0) return -1;
    L3LinearIdWeights *w = &eng->linear_weights[idx];
    memset(w, 0, sizeof(*w));
    w->num_partners = num_partners;
    if (num_partners > 0u) {
        memcpy(w->partner_slots, partner_slots, sizeof(uint16_t) * num_partners);
    }
    memcpy(w->W, W_5x128, sizeof(w->W));
    memcpy(w->b, b_5, sizeof(w->b));
    return idx;
}

/* ============================================================================
 * Thread 2 (Sole Writer): Monotonic Benign KV Commit & Blame-Isolation Mask
 * ============================================================================ */

int level3_t2_commit_kv(
    Level3Engine  *eng,
    int32_t        slot,
    uint64_t       frame_seq,
    uint64_t       ts_ns,
    const uint8_t  payload_8[8],
    uint8_t        clear_suspect
) {
    if (!eng || slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS) return 0;

    /* Strict monotonic ordering: late Stage-2 approvals NEVER roll back PerIdKVCache! */
    if (frame_seq <= eng->last_committed_seq[slot]) {
        return 0;
    }
    eng->last_committed_seq[slot] = frame_seq;

    const L3SlotStats *st = &eng->slot_stats[slot];
    PerIdKvTripleBuf *tb = &eng->kv_cache[slot];
    PerIdKvEntry *dst = &tb->buf[tb->write_idx];

    dst->frame_seq = frame_seq;
    dst->ts_ns = ts_ns;
    dst->valid = 1u;
    for (int b = 0; b < 8; b++) {
        dst->x_norm[b] = ((float)payload_8[b] - st->mu[b]) * st->inv_std[b];
    }

    /* Precompute shared key projection k_proj = W_K * x_norm + b_K outside Phase A */
    if (eng->variant == L3_VAR_ATTN || eng->variant == L3_VAR_ATTN_FIFO) {
        for (uint32_t d = 0u; d < L3_KEY_DIM; d++) {
            float acc = eng->b_K[d];
            const float *row = eng->W_K[d];
            for (int b = 0; b < 8; b++) {
                acc += row[b] * dst->x_norm[b];
            }
            dst->k_proj[d] = acc;
        }
    } else {
        memset(dst->k_proj, 0, sizeof(dst->k_proj));
    }

    /* Copy before publishing if FIFO-16 ablation is active */
    PerIdKvEntry fifo_copy;
    if (eng->fifo16_tb) {
        fifo_copy = *dst;
    }

    /* Publish slot atomically to Thread 1 */
    uint8_t prev = atomic_exchange_explicit(
        &tb->ready_idx,
        (uint8_t)(tb->write_idx | 0x80u),
        memory_order_acq_rel
    );
    tb->write_idx = (uint8_t)(prev & 0x03u);

    /* Update global FIFO-16 triple buffer if in FIFO-16 ablation mode */
    if (eng->fifo16_tb) {
        L3Fifo16TripleBuf *ftb = eng->fifo16_tb;
        uint8_t pub_idx = (uint8_t)(atomic_load_explicit(&ftb->ready_idx, memory_order_relaxed) & 0x03u);
        L3Fifo16Snapshot *fdst = &ftb->buf[ftb->write_idx];
        *fdst = ftb->buf[pub_idx];
        uint32_t pos = fdst->head & (L3_FIFO_CAP - 1u);
        fdst->entries[pos] = fifo_copy;
        fdst->slot_ids[pos] = (uint16_t)slot;
        fdst->head = (fdst->head + 1u) & (L3_FIFO_CAP - 1u);
        if (fdst->count < L3_FIFO_CAP) {
            fdst->count++;
        }
        uint8_t fprev = atomic_exchange_explicit(
            &ftb->ready_idx,
            (uint8_t)(ftb->write_idx | 0x80u),
            memory_order_acq_rel
        );
        ftb->write_idx = (uint8_t)(fprev & 0x03u);
    }

    if (clear_suspect) {
        atomic_store_explicit(&eng->suspect_masked[slot], 0u, memory_order_release);
    }
    return 1;
}

void level3_t2_set_suspect_mask(Level3Engine *eng, int32_t slot, uint8_t masked) {
    if (!eng || slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS) return;
    atomic_store_explicit(&eng->suspect_masked[slot], masked ? 1u : 0u, memory_order_release);
}

void level3_t1_set_local_suspect(Level3Engine *eng, int32_t slot, uint64_t until_ns) {
    if (!eng || slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS) return;
    eng->t1_local_suspect_until_ns[slot] = until_ns;
}

/* ============================================================================
 * Thread 1 RT Phase A (ID+DLC -> D4) & Phase B1 (after D4)
 * ============================================================================ */

static inline int l3_partner_entry_is_valid(
    const Level3Engine *eng,
    uint16_t            m,
    const PerIdKvEntry *e,
    uint64_t            seq_t,
    uint64_t            ts_ns,
    float              *out_age_ms
) {
    if (!e || e->valid == 0u) return 0;
    if (atomic_load_explicit(&eng->suspect_masked[m], memory_order_acquire) != 0u) return 0;
    if (ts_ns <= eng->t1_local_suspect_until_ns[m]) return 0;
    if (e->frame_seq >= seq_t) return 0;
    if (ts_ns < e->ts_ns) return 0;
    uint64_t age_ns = ts_ns - e->ts_ns;
    if (age_ns > eng->slot_stats[m].t_max_ns) return 0;
    *out_age_ms = (float)age_ns * 1e-6f;
    return 1;
}

L3PhaseAResult level3_eval_phase_a(
    Level3Engine *eng,
    int32_t       slot,
    uint64_t      seq_t,
    uint64_t      ts_ns
) {
    L3PhaseAResult out;
    memset(&out, 0, sizeof(out));
    if (!eng || slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS) return out;

    const L3IdCalParams *cp = &eng->cal_params[slot];
    int16_t cal_idx = eng->l3_slot_map[slot];
    if (!cp->calibrated || cal_idx < 0) return out;

    if (eng->variant == L3_VAR_LINEAR) {
        const L3LinearIdWeights *w = &eng->linear_weights[cal_idx];
        const PerIdKvEntry *entries[L3_MAX_PARTNERS];
        uint8_t valid_mask[L3_MAX_PARTNERS];
        uint8_t valid_count = 0u;
        const uint8_t np = w->num_partners;

        for (uint8_t p = 0u; p < np; p++) {
            uint16_t m = w->partner_slots[p];
            const PerIdKvEntry *e = kv_t1_acquire(&eng->kv_cache[m]);
            float age_ms = 0.0f;
            if (l3_partner_entry_is_valid(eng, m, e, seq_t, ts_ns, &age_ms)) {
                entries[p] = e;
                valid_mask[p] = 1u;
                valid_count++;
            } else {
                entries[p] = NULL;
                valid_mask[p] = 0u;
            }
        }
        if (valid_count == 0u) return out;

        for (uint32_t b = 0u; b < L3_OUT_DIM; b++) {
            float acc = w->b[b];
            const float *row = w->W[b];
            for (uint8_t p = 0u; p < np; p++) {
                if (!valid_mask[p]) continue; /* Bloco-1 mean imputation = 0.0 */
                const float *x = entries[p]->x_norm;
                const float *wp = row + (size_t)p * 8u;
                for (int j = 0; j < 8; j++) {
                    acc += wp[j] * x[j];
                }
            }
            out.pred_l3[b] = acc;
        }
        out.l3_available = 1u;
        out.valid_partners_count = valid_count;
        return out;
    }

    /* Micro-Attention (L3_VAR_ATTN or L3_VAR_ATTN_FIFO) */
    const L3AttnIdWeights *w = &eng->attn_weights[cal_idx];
    const PerIdKvEntry *entries[L3_MAX_PARTNERS];
    float age_ms_arr[L3_MAX_PARTNERS];
    uint8_t valid_mask[L3_MAX_PARTNERS];
    uint8_t valid_count = 0u;
    const uint8_t np = w->num_partners;

    const L3Fifo16Snapshot *fifo_snap = NULL;
    if (eng->variant == L3_VAR_ATTN_FIFO && eng->fifo16_tb) {
        fifo_snap = fifo_t1_acquire(eng->fifo16_tb);
    }

    for (uint8_t p = 0u; p < np; p++) {
        uint16_t m = w->partner_slots[p];
        const PerIdKvEntry *e = NULL;
        if (fifo_snap != NULL) {
            /* Scan newest-to-oldest in global FIFO-16 ring for partner slot m */
            uint32_t cnt = fifo_snap->count;
            for (uint32_t step = 0u; step < cnt; step++) {
                uint32_t idx = (fifo_snap->head + L3_FIFO_CAP - 1u - step) & (L3_FIFO_CAP - 1u);
                if (fifo_snap->slot_ids[idx] == m && fifo_snap->entries[idx].frame_seq < seq_t) {
                    e = &fifo_snap->entries[idx];
                    break;
                }
            }
        } else {
            e = kv_t1_acquire(&eng->kv_cache[m]);
        }

        float age_ms = 0.0f;
        if (l3_partner_entry_is_valid(eng, m, e, seq_t, ts_ns, &age_ms)) {
            entries[p] = e;
            age_ms_arr[p] = age_ms;
            valid_mask[p] = 1u;
            valid_count++;
        } else {
            entries[p] = NULL;
            age_ms_arr[p] = 0.0f;
            valid_mask[p] = 0u;
        }
    }

    /* Deterministic valid_count == 0 fallback: NEVER run softmax (zero NaN risk!) */
    if (valid_count == 0u) return out;

    const float inv_sqrt_dk = 0.35355339059f; /* 1 / sqrt(8) */
    const float inv_tau0 = 1.0f / eng->tau0_ms;

    /* Precompute log1p(age / tau0) once per valid partner */
    float log_age[L3_MAX_PARTNERS];
    for (uint8_t p = 0u; p < np; p++) {
        if (valid_mask[p]) {
            log_age[p] = log1pf(age_ms_arr[p] * inv_tau0);
        } else {
            log_age[p] = 0.0f;
        }
    }

    /* Compute softmax attention weights for both heads */
    float alpha[L3_ATTN_HEADS][L3_MAX_PARTNERS];
    for (uint32_t h = 0u; h < L3_ATTN_HEADS; h++) {
        float logits[L3_MAX_PARTNERS];
        float max_e = -1e30f;
        const float *qh = w->q[h];
        const float g_h = w->gamma[h];
        const uint32_t k_off = h * L3_ATTN_DK;

        for (uint8_t p = 0u; p < np; p++) {
            if (!valid_mask[p]) {
                logits[p] = -1e30f;
                continue;
            }
            const float *km = entries[p]->k_proj + k_off;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < L3_ATTN_DK; d++) {
                dot += qh[d] * km[d];
            }
            float e_val = dot * inv_sqrt_dk + w->a_bias[h][p] - g_h * log_age[p];
            logits[p] = e_val;
            if (e_val > max_e) max_e = e_val;
        }

        float sum_exp = 0.0f;
        for (uint8_t p = 0u; p < np; p++) {
            if (!valid_mask[p]) {
                alpha[h][p] = 0.0f;
                continue;
            }
            float ex = expf(logits[p] - max_e);
            alpha[h][p] = ex;
            sum_exp += ex;
        }
        float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        for (uint8_t p = 0u; p < np; p++) {
            alpha[h][p] *= inv_sum;
        }
    }

    /* Partner-calibrated value projections and head-gated aggregation */
    float y_h0[L3_OUT_DIM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float y_h1[L3_OUT_DIM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint8_t p = 0u; p < np; p++) {
        if (!valid_mask[p]) continue;
        const float a0 = alpha[0][p];
        const float a1 = alpha[1][p];
        const float *x = entries[p]->x_norm;
        for (uint32_t b = 0u; b < L3_OUT_DIM; b++) {
            const float *wv = w->W_V[p][b];
            float vp = w->b_V[p][b];
            for (int j = 0; j < 8; j++) {
                vp += wv[j] * x[j];
            }
            y_h0[b] += a0 * vp;
            y_h1[b] += a1 * vp;
        }
    }

    for (uint32_t b = 0u; b < L3_OUT_DIM; b++) {
        float g = w->head_gate[b];
        out.pred_l3[b] = g * y_h0[b] + (1.0f - g) * y_h1[b];
    }
    out.l3_available = 1u;
    out.valid_partners_count = valid_count;
    return out;
}

L3PhaseB1Result level3_eval_phase_b1(
    const Level3Engine   *eng,
    int32_t               slot,
    uint16_t              can_id,
    uint64_t              seq_t,
    const uint8_t         prefix_5[5],
    const L3PhaseAResult *phase_a_res
) {
    L3PhaseB1Result out;
    memset(&out, 0, sizeof(out));
    out.snapshot.frame_seq = seq_t;
    out.snapshot.can_id = can_id;

    if (!eng || !phase_a_res || !phase_a_res->l3_available ||
        slot < 0 || (uint32_t)slot >= IPS_MAX_CAN_ID_SLOTS) {
        return out;
    }

    const L3IdCalParams *cp = &eng->cal_params[slot];
    if (!cp->calibrated || cp->l3_active_mask == 0u) return out;

    float max_r = 0.0f;
    for (uint32_t b = 0u; b < L3_OUT_DIM; b++) {
        out.snapshot.pred_l3[b] = phase_a_res->pred_l3[b];
        if ((cp->l3_active_mask & (uint8_t)(1u << b)) == 0u) continue;
        float err = fabsf((float)prefix_5[b] - phase_a_res->pred_l3[b]);
        float r = err / (cp->sigma_l3[b] + eng->eps_res);
        if (r > max_r) max_r = r;
    }

    out.l3_available = 1u;
    out.valid_partners_count = phase_a_res->valid_partners_count;
    out.r_l3 = max_r;
    out.l3_zone = (max_r > cp->tau_l3_soft) ? L3_ZONE_SOFT : L3_ZONE_SAFE;

    out.snapshot.l3_available = 1u;
    out.snapshot.valid_partners_count = phase_a_res->valid_partners_count;
    out.snapshot.r_l3_prefix = max_r;
    return out;
}

/* ============================================================================
 * CLOCK_MONOTONIC_RAW Nanosecond Benchmarks (Complete Phase A, B1, and C Paths)
 * ============================================================================ */

uint64_t level3_bench_phase_a_ns(
    Level3Engine   *eng,
    const int16_t  *slots,
    const uint64_t *seqs,
    const uint64_t *ts_ns,
    int32_t         n_samples,
    uint64_t       *out_lat_ns
) {
    volatile float sink = 0.0f;
    for (int32_t i = 0; i < n_samples; i++) {
        int32_t sl = (int32_t)slots[i];
        uint64_t sq = seqs[i];
        uint64_t tn = ts_ns[i];
        uint64_t t0 = l3_now_monotonic_raw_ns();
        L3PhaseAResult r = level3_eval_phase_a(eng, sl, sq, tn);
        uint64_t t1 = l3_now_monotonic_raw_ns();
        out_lat_ns[i] = t1 - t0;
        sink += r.pred_l3[0] + (float)r.l3_available;
    }
    return (uint64_t)(sink > 0.0f ? sink : -sink);
}

uint64_t level3_bench_phase_b1_ns(
    Level3Engine   *eng,
    const int16_t  *slots,
    const uint16_t *can_ids,
    const uint64_t *seqs,
    const uint64_t *ts_ns,
    const uint8_t  *prefixes_5,
    int32_t         n_samples,
    uint64_t       *out_lat_ns
) {
    volatile float sink = 0.0f;
    for (int32_t i = 0; i < n_samples; i++) {
        int32_t sl = (int32_t)slots[i];
        L3PhaseAResult a_res = level3_eval_phase_a(eng, sl, seqs[i], ts_ns[i]);
        const uint8_t *p5 = prefixes_5 + (size_t)i * 5u;
        uint64_t t0 = l3_now_monotonic_raw_ns();
        L3PhaseB1Result b1 = level3_eval_phase_b1(eng, sl, can_ids[i], seqs[i], p5, &a_res);
        uint64_t t1 = l3_now_monotonic_raw_ns();
        out_lat_ns[i] = t1 - t0;
        sink += b1.r_l3 + (float)b1.l3_zone;
    }
    return (uint64_t)(sink > 0.0f ? sink : -sink);
}

uint64_t level3_bench_phase_c_ns(
    Level3Engine   *eng,
    const int16_t  *slots,
    const uint64_t *seqs,
    const uint64_t *ts_ns,
    const uint8_t  *payloads_8,
    int32_t         n_samples,
    uint64_t       *out_lat_ns
) {
    volatile uint64_t sink = 0u;
    for (int32_t i = 0; i < n_samples; i++) {
        int32_t sl = (int32_t)slots[i];
        const uint8_t *p8 = payloads_8 + (size_t)i * 8u;
        uint64_t t0 = l3_now_monotonic_raw_ns();
        int ok = level3_t2_commit_kv(eng, sl, seqs[i], ts_ns[i], p8, 1u);
        uint64_t t1 = l3_now_monotonic_raw_ns();
        out_lat_ns[i] = t1 - t0;
        sink += (uint64_t)ok;
    }
    return (uint64_t)sink;
}
