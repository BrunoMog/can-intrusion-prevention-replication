#ifndef CAN_IPS_V2_QUANT_IFOREST_H
#define CAN_IPS_V2_QUANT_IFOREST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Sentinel in QuantIFNode.left indicating a leaf node.
 * Supports up to 65,534 nodes per individual tree (max_samples <= 32,767). */
#define QUANT_IF_LEAF_SENTINEL ((uint16_t)0xFFFFu)

/* Fixed-point scale for leaf depths: Q8.8 (1.0 == 256). */
#define QUANT_IF_DEPTH_SHIFT 8u
#define QUANT_IF_DEPTH_SCALE 256u

/* Compact 8-byte AoS tree node (8 nodes per 64-byte cache line, single 64-bit load).
 * - Internal node: left != 0xFFFFu; left/right are tree-relative node indices;
 *                  feature in [0..n_features-1]; thresh in [0..255] exact uint8_t split.
 * - Leaf node:     left == 0xFFFFu; right holds leaf_depth in Q8.8 fixed-point (uint16_t). */
typedef struct {
    uint16_t left;
    uint16_t right;
    uint8_t  feature;
    uint8_t  thresh;
    uint16_t _pad;
} QuantIFNode;

_Static_assert(sizeof(QuantIFNode) == 8, "QuantIFNode must be exactly 8 bytes");

typedef struct {
    int32_t      n_trees;
    int32_t      n_features;
    uint32_t     total_nodes;
    uint32_t     thresh_depth_sum_q8; /* Pre-inverted threshold: anomaly iff depth_sum_q8 < thresh */
    double       c_max;               /* Stored only for offline score reconstruction / verification */
    double       offset;              /* Stored only for offline score reconstruction / verification */
    uint32_t    *tree_offsets;        /* Length: n_trees */
    QuantIFNode *nodes;               /* Contiguous array of length total_nodes */
} QuantIForestModel;

/* Allocate and initialize a QuantIForestModel from packed node arrays. */
QuantIForestModel *quant_iforest_create(
    int32_t            n_trees,
    int32_t            n_features,
    const uint32_t    *tree_offsets,
    const QuantIFNode *nodes,
    uint32_t           total_nodes,
    uint32_t           thresh_depth_sum_q8,
    double             c_max,
    double             offset
);

void quant_iforest_free(QuantIForestModel *m);

/* Exact heap footprint of the model (struct + tree_offsets + nodes) in bytes. */
size_t quant_iforest_memory_bytes(const QuantIForestModel *m);

/* Hot-path integer-only path-length sum in Q8.8 fixed-point (zero float, zero exp2). */
uint32_t quant_iforest_depth_sum_q8_one(const QuantIForestModel *m, const uint8_t *x_u8);

/* Signed normality margin in Q8.8: < 0 => ANOMALY, >= 0 => NORMAL (monotonic with decision_function). */
int32_t quant_iforest_margin_q8_one(const QuantIForestModel *m, const uint8_t *x_u8);

/* Binary prediction: 1 => ANOMALY, 0 => NORMAL. */
int32_t quant_iforest_predict_one(const QuantIForestModel *m, const uint8_t *x_u8);

/* Batch evaluation writing depth_sum_q8 and binary predictions (0/1). */
void quant_iforest_eval_batch(
    const QuantIForestModel *m,
    const uint8_t           *X_u8,
    int32_t                  n_samples,
    uint32_t                *out_depth_sum_q8,
    int32_t                 *out_pred
);

/* Diagnostic (Part 1 verification): records the tree-relative leaf index reached in each tree. */
void quant_iforest_leaf_ids_batch(
    const QuantIForestModel *m,
    const uint8_t           *X_u8,
    int32_t                  n_samples,
    uint16_t                *out_leaf_ids /* shape: [n_samples * n_trees] */
);

/* Offline score reconstruction (Part 2 verification only — NOT used in RT hot path). */
double quant_iforest_reconstruct_decision(const QuantIForestModel *m, uint32_t depth_sum_q8);

/* Convert a target decision_function threshold tau into an integer Q8.8 depth-sum threshold. */
uint32_t quant_iforest_tau_to_depth_q8(const QuantIForestModel *m, double tau);

/* Nanosecond C-level per-frame latency benchmark using CLOCK_MONOTONIC_RAW.
 * Runs `warmup` frames, then times `n_samples` individual frames into `out_lat_ns`.
 * Returns checksum (prevents dead-code elimination). */
uint64_t quant_iforest_bench_ns(
    const QuantIForestModel *m,
    const uint8_t           *X_u8,
    int32_t                  n_samples,
    int32_t                  warmup,
    uint64_t                *out_lat_ns
);

/* Measures amortized latency over `reps` passes of `n_samples` frames (eliminating per-call timer noise).
 * Returns total elapsed nanoseconds across (reps * n_samples) frames; writes checksum to *out_sink. */
uint64_t quant_iforest_bench_throughput_ns(
    const QuantIForestModel *m,
    const uint8_t           *X_u8,
    int32_t                  n_samples,
    int32_t                  reps,
    uint64_t                *out_sink
);

/* Measures CLOCK_MONOTONIC_RAW empty-call overhead in nanoseconds (median/samples). */
void quant_iforest_measure_timer_overhead_ns(int32_t n_samples, uint64_t *out_ns);

/* Generic C benchmark harness for v1.0 `iforest_decision_one(const void*, const float*)`
 * so v1.0 float64 and v2.0 quantized C are measured identically inside C with zero ctypes overhead. */
typedef double (*v1_decision_fn_t)(const void *model_handle, const float *x_f32);

uint64_t bench_v1_iforest_ns(
    v1_decision_fn_t fn,
    const void      *model_handle,
    const float     *X_f32,
    int32_t          n_features,
    int32_t          n_samples,
    int32_t          warmup,
    uint64_t        *out_lat_ns
);

uint64_t bench_v1_iforest_throughput_ns(
    v1_decision_fn_t fn,
    const void      *model_handle,
    const float     *X_f32,
    int32_t          n_features,
    int32_t          n_samples,
    int32_t          reps,
    double          *out_sink
);

#ifdef __cplusplus
}
#endif

#endif /* CAN_IPS_V2_QUANT_IFOREST_H */
