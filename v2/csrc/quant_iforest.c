#define _POSIX_C_SOURCE 200809L

#include "quant_iforest.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t now_monotonic_raw_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

QuantIForestModel *quant_iforest_create(
    int32_t            n_trees,
    int32_t            n_features,
    const uint32_t    *tree_offsets,
    const QuantIFNode *nodes,
    uint32_t           total_nodes,
    uint32_t           thresh_depth_sum_q8,
    double             c_max,
    double             offset
) {
    if (n_trees <= 0 || n_features <= 0 || total_nodes == 0 || !tree_offsets || !nodes) {
        return NULL;
    }

    QuantIForestModel *m = (QuantIForestModel *)calloc(1, sizeof(QuantIForestModel));
    if (!m) return NULL;

    m->n_trees = n_trees;
    m->n_features = n_features;
    m->total_nodes = total_nodes;
    m->thresh_depth_sum_q8 = thresh_depth_sum_q8;
    m->c_max = c_max;
    m->offset = offset;

    /* 64-byte aligned allocations for cache-line locality */
    size_t off_bytes = (size_t)n_trees * sizeof(uint32_t);
    size_t node_bytes = (size_t)total_nodes * sizeof(QuantIFNode);
    size_t off_alloc = ((off_bytes + 63u) / 64u) * 64u;
    size_t node_alloc = ((node_bytes + 63u) / 64u) * 64u;

    m->tree_offsets = (uint32_t *)aligned_alloc(64, off_alloc);
    m->nodes = (QuantIFNode *)aligned_alloc(64, node_alloc);

    if (!m->tree_offsets || !m->nodes) {
        free(m->tree_offsets);
        free(m->nodes);
        free(m);
        return NULL;
    }

    memcpy(m->tree_offsets, tree_offsets, off_bytes);
    memcpy(m->nodes, nodes, node_bytes);
    return m;
}

void quant_iforest_free(QuantIForestModel *m) {
    if (!m) return;
    free(m->tree_offsets);
    free(m->nodes);
    free(m);
}

size_t quant_iforest_memory_bytes(const QuantIForestModel *m) {
    if (!m) return 0;
    return sizeof(QuantIForestModel)
         + (size_t)m->n_trees * sizeof(uint32_t)
         + (size_t)m->total_nodes * sizeof(QuantIFNode);
}

uint32_t quant_iforest_depth_sum_q8_one(const QuantIForestModel *m, const uint8_t *x_u8) {
    uint32_t depth_sum_q8 = 0u;
    const int32_t n_trees = m->n_trees;
    const uint32_t *tree_offsets = m->tree_offsets;
    const QuantIFNode *all_nodes = m->nodes;

    for (int32_t t = 0; t < n_trees; t++) {
        const QuantIFNode *tree = all_nodes + tree_offsets[t];
        uint16_t idx = 0u;
        for (;;) {
            const QuantIFNode nd = tree[idx];
            if (nd.left == QUANT_IF_LEAF_SENTINEL) {
                depth_sum_q8 += (uint32_t)nd.right;
                break;
            }
            /* Branchless selection (compiles to cmov/csel on x86-64/ARM64) */
            idx = (x_u8[nd.feature] <= nd.thresh) ? nd.left : nd.right;
        }
    }
    return depth_sum_q8;
}

int32_t quant_iforest_margin_q8_one(const QuantIForestModel *m, const uint8_t *x_u8) {
    uint32_t d = quant_iforest_depth_sum_q8_one(m, x_u8);
    return (int32_t)d - (int32_t)m->thresh_depth_sum_q8;
}

int32_t quant_iforest_predict_one(const QuantIForestModel *m, const uint8_t *x_u8) {
    uint32_t d = quant_iforest_depth_sum_q8_one(m, x_u8);
    return (d < m->thresh_depth_sum_q8) ? 1 : 0;
}

void quant_iforest_eval_batch(
    const QuantIForestModel *m,
    const uint8_t           *X_u8,
    int32_t                  n_samples,
    uint32_t                *out_depth_sum_q8,
    int32_t                 *out_pred
) {
    const int32_t nf = m->n_features;
    const uint32_t thresh = m->thresh_depth_sum_q8;
    for (int32_t i = 0; i < n_samples; i++) {
        uint32_t d = quant_iforest_depth_sum_q8_one(m, X_u8 + (size_t)i * (size_t)nf);
        if (out_depth_sum_q8) out_depth_sum_q8[i] = d;
        if (out_pred) out_pred[i] = (d < thresh) ? 1 : 0;
    }
}

void quant_iforest_leaf_ids_batch(
    const QuantIForestModel *m,
    const uint8_t           *X_u8,
    int32_t                  n_samples,
    uint16_t                *out_leaf_ids
) {
    const int32_t n_trees = m->n_trees;
    const int32_t nf = m->n_features;
    const uint32_t *tree_offsets = m->tree_offsets;
    const QuantIFNode *all_nodes = m->nodes;

    for (int32_t i = 0; i < n_samples; i++) {
        const uint8_t *x = X_u8 + (size_t)i * (size_t)nf;
        uint16_t *row_out = out_leaf_ids + (size_t)i * (size_t)n_trees;
        for (int32_t t = 0; t < n_trees; t++) {
            const QuantIFNode *tree = all_nodes + tree_offsets[t];
            uint16_t idx = 0u;
            for (;;) {
                const QuantIFNode nd = tree[idx];
                if (nd.left == QUANT_IF_LEAF_SENTINEL) {
                    row_out[t] = idx;
                    break;
                }
                idx = (x[nd.feature] <= nd.thresh) ? nd.left : nd.right;
            }
        }
    }
}

double quant_iforest_reconstruct_decision(const QuantIForestModel *m, uint32_t depth_sum_q8) {
    double denom = (double)m->n_trees * m->c_max;
    if (denom <= 0.0) return -0.5 - m->offset;
    double depth_sum = (double)depth_sum_q8 / (double)QUANT_IF_DEPTH_SCALE;
    double score = -exp2(-depth_sum / denom);
    return score - m->offset;
}

uint32_t quant_iforest_tau_to_depth_q8(const QuantIForestModel *m, double tau) {
    /* decision(x) < tau  <=>  -exp2(-D / denom) - offset < tau
     *                    <=>  exp2(-D / denom) > -(offset + tau)
     *                    <=>  D < -denom * log2(-(offset + tau)) */
    double target_pos = -(m->offset + tau);
    if (target_pos <= 0.0) {
        return UINT32_MAX;
    }
    if (target_pos >= 1.0) {
        return 0u;
    }
    double denom = (double)m->n_trees * m->c_max;
    double d_exact = -denom * log2(target_pos);
    if (d_exact <= 0.0) return 0u;
    double scaled = d_exact * (double)QUANT_IF_DEPTH_SCALE;
    if (scaled >= (double)UINT32_MAX) return UINT32_MAX;
    return (uint32_t)llround(scaled);
}

uint64_t quant_iforest_bench_ns(
    const QuantIForestModel *m,
    const uint8_t           *X_u8,
    int32_t                  n_samples,
    int32_t                  warmup,
    uint64_t                *out_lat_ns
) {
    const int32_t nf = m->n_features;
    volatile uint64_t sink = 0u;

    for (int32_t i = 0; i < warmup; i++) {
        int32_t idx = i % n_samples;
        sink += (uint64_t)quant_iforest_predict_one(m, X_u8 + (size_t)idx * (size_t)nf);
    }

    for (int32_t i = 0; i < n_samples; i++) {
        const uint8_t *x = X_u8 + (size_t)i * (size_t)nf;
        uint64_t t0 = now_monotonic_raw_ns();
        int32_t pred = quant_iforest_predict_one(m, x);
        uint64_t t1 = now_monotonic_raw_ns();
        out_lat_ns[i] = t1 - t0;
        sink += (uint64_t)pred;
    }
    return (uint64_t)sink;
}

uint64_t quant_iforest_bench_throughput_ns(
    const QuantIForestModel *m,
    const uint8_t           *X_u8,
    int32_t                  n_samples,
    int32_t                  reps,
    uint64_t                *out_sink
) {
    const int32_t nf = m->n_features;
    volatile uint64_t sink = 0u;

    uint64_t t0 = now_monotonic_raw_ns();
    for (int32_t r = 0; r < reps; r++) {
        for (int32_t i = 0; i < n_samples; i++) {
            sink += (uint64_t)quant_iforest_predict_one(m, X_u8 + (size_t)i * (size_t)nf);
        }
    }
    uint64_t t1 = now_monotonic_raw_ns();
    if (out_sink) *out_sink = (uint64_t)sink;
    return t1 - t0;
}

void quant_iforest_measure_timer_overhead_ns(int32_t n_samples, uint64_t *out_ns) {
    for (int32_t i = 0; i < n_samples; i++) {
        uint64_t t0 = now_monotonic_raw_ns();
        uint64_t t1 = now_monotonic_raw_ns();
        out_ns[i] = t1 - t0;
    }
}

uint64_t bench_v1_iforest_ns(
    v1_decision_fn_t fn,
    const void      *model_handle,
    const float     *X_f32,
    int32_t          n_features,
    int32_t          n_samples,
    int32_t          warmup,
    uint64_t        *out_lat_ns
) {
    volatile uint64_t sink = 0u;
    for (int32_t i = 0; i < warmup; i++) {
        int32_t idx = i % n_samples;
        double d = fn(model_handle, X_f32 + (size_t)idx * (size_t)n_features);
        sink += (d < -1e-12) ? 1u : 0u;
    }
    for (int32_t i = 0; i < n_samples; i++) {
        const float *x = X_f32 + (size_t)i * (size_t)n_features;
        uint64_t t0 = now_monotonic_raw_ns();
        double d = fn(model_handle, x);
        uint64_t t1 = now_monotonic_raw_ns();
        out_lat_ns[i] = t1 - t0;
        sink += (d < -1e-12) ? 1u : 0u;
    }
    return (uint64_t)sink;
}

uint64_t bench_v1_iforest_throughput_ns(
    v1_decision_fn_t fn,
    const void      *model_handle,
    const float     *X_f32,
    int32_t          n_features,
    int32_t          n_samples,
    int32_t          reps,
    double          *out_sink
) {
    volatile double sink = 0.0;
    uint64_t t0 = now_monotonic_raw_ns();
    for (int32_t r = 0; r < reps; r++) {
        for (int32_t i = 0; i < n_samples; i++) {
            sink += fn(model_handle, X_f32 + (size_t)i * (size_t)n_features);
        }
    }
    uint64_t t1 = now_monotonic_raw_ns();
    if (out_sink) *out_sink = (double)sink;
    return t1 - t0;
}
