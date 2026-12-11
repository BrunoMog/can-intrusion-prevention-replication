"""Level 0 Quantized IsolationForest (uint8_t splits + Q8.8 leaves) Python/ctypes wrapper.

Exports any fitted `sklearn.ensemble.IsolationForest` trained on normalized CAN bytes
`float32(byte / 255.0)` into the compact 8-byte-per-node `QuantIForestModel` C engine:
  - Internal split thresholds: 100% exact `uint8_t` mapping matching `(double)float32(b/255.0) <= thresh`
  - Leaf depths: Q8.8 fixed-point (`uint16_t`, scale 256) with pre-inverted integer threshold (no `exp2()`)
  - Native C `CLOCK_MONOTONIC_RAW` nanosecond benchmarking (zero ctypes overhead)
"""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest

V2_DIR = os.path.dirname(os.path.abspath(__file__))
_SO_PATH = os.path.join(V2_DIR, "libquant_iforest.so")
_C_SRC = os.path.join(V2_DIR, "csrc", "quant_iforest.c")
_C_HDR = os.path.join(V2_DIR, "csrc", "quant_iforest.h")

QUANT_IF_LEAF_SENTINEL = 0xFFFF
QUANT_IF_DEPTH_SCALE = 256

# Exact values seen by sklearn after `(byte_array / 255.0).astype(np.float32)` promoted to float64
_EXACT_BYTE_F64 = (np.arange(256, dtype=np.float64) / 255.0).astype(np.float32).astype(np.float64)

_NODE_DTYPE = np.dtype(
    [
        ("left", np.uint16),
        ("right", np.uint16),
        ("feature", np.uint8),
        ("thresh", np.uint8),
        ("_pad", np.uint16),
    ],
    align=True,
)
assert _NODE_DTYPE.itemsize == 8, f"Expected 8-byte QuantIFNode, got {_NODE_DTYPE.itemsize}"

_LIB: Optional[ctypes.CDLL] = None


def average_path_length(n_samples_leaf: np.ndarray) -> np.ndarray:
    """Closed-form Liu et al. (2008) c(n) matching scikit-learn."""
    arr = np.asarray(n_samples_leaf, dtype=np.float64)
    shape = arr.shape
    flat = np.atleast_1d(arr).astype(np.float64, copy=False)
    out = np.zeros(flat.shape, dtype=np.float64)
    mask_2 = flat == 2.0
    mask_gt2 = flat > 2.0
    out[mask_2] = 1.0
    out[mask_gt2] = (
        2.0 * (np.log(flat[mask_gt2] - 1.0) + np.euler_gamma)
        - 2.0 * (flat[mask_gt2] - 1.0) / flat[mask_gt2]
    )
    return out.reshape(shape)


def _compute_node_depths(children_left: np.ndarray, children_right: np.ndarray) -> np.ndarray:
    depths = np.zeros(len(children_left), dtype=np.int32)
    stack = [(0, 0)]
    while stack:
        node, d = stack.pop()
        depths[node] = d
        left = int(children_left[node])
        if left != -1:
            stack.append((left, d + 1))
            stack.append((int(children_right[node]), d + 1))
    return depths


def _ensure_library() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    needs_build = (
        not os.path.exists(_SO_PATH)
        or os.path.getmtime(_C_SRC) > os.path.getmtime(_SO_PATH)
        or os.path.getmtime(_C_HDR) > os.path.getmtime(_SO_PATH)
    )
    if needs_build:
        subprocess.run(["make", "-C", V2_DIR], check=True)

    lib = ctypes.CDLL(_SO_PATH)
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    f32_p = ctypes.POINTER(ctypes.c_float)
    f64_p = ctypes.POINTER(ctypes.c_double)

    lib.quant_iforest_create.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        u32_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.quant_iforest_create.restype = ctypes.c_void_p

    lib.quant_iforest_free.argtypes = [ctypes.c_void_p]
    lib.quant_iforest_free.restype = None

    lib.quant_iforest_memory_bytes.argtypes = [ctypes.c_void_p]
    lib.quant_iforest_memory_bytes.restype = ctypes.c_size_t

    lib.quant_iforest_depth_sum_q8_one.argtypes = [ctypes.c_void_p, u8_p]
    lib.quant_iforest_depth_sum_q8_one.restype = ctypes.c_uint32

    lib.quant_iforest_margin_q8_one.argtypes = [ctypes.c_void_p, u8_p]
    lib.quant_iforest_margin_q8_one.restype = ctypes.c_int32

    lib.quant_iforest_predict_one.argtypes = [ctypes.c_void_p, u8_p]
    lib.quant_iforest_predict_one.restype = ctypes.c_int32

    lib.quant_iforest_eval_batch.argtypes = [
        ctypes.c_void_p,
        u8_p,
        ctypes.c_int32,
        u32_p,
        i32_p,
    ]
    lib.quant_iforest_eval_batch.restype = None

    lib.quant_iforest_leaf_ids_batch.argtypes = [
        ctypes.c_void_p,
        u8_p,
        ctypes.c_int32,
        u16_p,
    ]
    lib.quant_iforest_leaf_ids_batch.restype = None

    lib.quant_iforest_reconstruct_decision.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.quant_iforest_reconstruct_decision.restype = ctypes.c_double

    lib.quant_iforest_tau_to_depth_q8.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.quant_iforest_tau_to_depth_q8.restype = ctypes.c_uint32

    lib.quant_iforest_bench_ns.argtypes = [
        ctypes.c_void_p,
        u8_p,
        ctypes.c_int32,
        ctypes.c_int32,
        u64_p,
    ]
    lib.quant_iforest_bench_ns.restype = ctypes.c_uint64

    lib.quant_iforest_bench_throughput_ns.argtypes = [
        ctypes.c_void_p,
        u8_p,
        ctypes.c_int32,
        ctypes.c_int32,
        u64_p,
    ]
    lib.quant_iforest_bench_throughput_ns.restype = ctypes.c_uint64

    lib.quant_iforest_measure_timer_overhead_ns.argtypes = [ctypes.c_int32, u64_p]
    lib.quant_iforest_measure_timer_overhead_ns.restype = None

    lib.bench_v1_iforest_ns.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        f32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        u64_p,
    ]
    lib.bench_v1_iforest_ns.restype = ctypes.c_uint64

    lib.bench_v1_iforest_throughput_ns.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        f32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        f64_p,
    ]
    lib.bench_v1_iforest_throughput_ns.restype = ctypes.c_uint64

    _LIB = lib
    return lib


class QuantIsolationForest:
    """Quantized C IsolationForest (uint8_t exact splits + Q8.8 fixed-point leaves)."""

    def __init__(
        self,
        clf: IsolationForest,
        input_dtype: str = "float32",
    ) -> None:
        self._lib = _ensure_library()
        self.n_features = int(clf.n_features_in_)
        self.n_trees = len(clf.estimators_)
        self.c_max = float(average_path_length(np.array([clf.max_samples_]))[0])
        self.offset = float(clf.offset_)

        if input_dtype == "float32":
            grid = _EXACT_BYTE_F64
        elif input_dtype == "float64":
            grid = np.arange(256, dtype=np.float64) / 255.0
        else:
            raise ValueError(f"Unsupported input_dtype: {input_dtype}")

        offsets: List[int] = []
        node_chunks: List[np.ndarray] = []
        cursor = 0
        max_leaf_depth = 0.0
        dead_left_nodes = 0

        for est, est_features in zip(clf.estimators_, clf.estimators_features_):
            tree = est.tree_
            n_nodes = int(tree.node_count)
            if n_nodes >= QUANT_IF_LEAF_SENTINEL:
                raise ValueError(
                    f"Tree has {n_nodes} nodes, exceeding uint16_t tree-relative limit ({QUANT_IF_LEAF_SENTINEL - 1})."
                )
            offsets.append(cursor)

            raw_cl = tree.children_left.astype(np.int32)
            raw_cr = tree.children_right.astype(np.int32)
            raw_f = tree.feature.astype(np.int32)
            raw_thr = tree.threshold.astype(np.float64)
            f_map = np.asarray(est_features, dtype=np.int32)

            node_depths = _compute_node_depths(raw_cl, raw_cr).astype(np.float64)
            c_leaf = average_path_length(tree.n_node_samples).astype(np.float64)
            eff_depth = node_depths + c_leaf

            chunk = np.zeros(n_nodes, dtype=_NODE_DTYPE)
            is_leaf = raw_cl == -1

            # Leaf nodes
            leaf_d = eff_depth[is_leaf]
            if len(leaf_d) > 0:
                max_leaf_depth = max(max_leaf_depth, float(np.max(leaf_d)))
            leaf_q8 = np.rint(leaf_d * QUANT_IF_DEPTH_SCALE)
            if np.any(leaf_q8 < 0) or np.any(leaf_q8 > 65535):
                raise OverflowError(f"Leaf depth Q8.8 overflow: max={max_leaf_depth}")
            chunk["left"][is_leaf] = QUANT_IF_LEAF_SENTINEL
            chunk["right"][is_leaf] = leaf_q8.astype(np.uint16)

            # Internal nodes: exact discrete mapping against grid[0..255]
            int_idx = np.flatnonzero(~is_leaf)
            if len(int_idx) > 0:
                thr_int = raw_thr[int_idx]
                q = np.searchsorted(grid, thr_int, side="right") - 1
                # Handle theoretical synthetic case thr < grid[0] (always goes right)
                always_right = q < 0
                if np.any(always_right):
                    dead_left_nodes += int(np.sum(always_right))
                    cl_sel = np.where(always_right, raw_cr[int_idx], raw_cl[int_idx])
                    q_sel = np.where(always_right, 0, q)
                else:
                    cl_sel = raw_cl[int_idx]
                    q_sel = q

                remapped_f = f_map[raw_f[int_idx]]
                if np.any(remapped_f < 0) or np.any(remapped_f > 255):
                    raise ValueError(f"Feature index out of uint8_t range: {remapped_f}")

                chunk["left"][int_idx] = cl_sel.astype(np.uint16)
                chunk["right"][int_idx] = raw_cr[int_idx].astype(np.uint16)
                chunk["feature"][int_idx] = remapped_f.astype(np.uint8)
                chunk["thresh"][int_idx] = q_sel.astype(np.uint8)

            node_chunks.append(chunk)
            cursor += n_nodes

        self.total_nodes = cursor
        self.max_leaf_depth = max_leaf_depth
        self.dead_left_nodes = dead_left_nodes

        self._tree_offsets = np.ascontiguousarray(offsets, dtype=np.uint32)
        self._nodes = np.ascontiguousarray(np.concatenate(node_chunks), dtype=_NODE_DTYPE)

        # Pre-inverted integer threshold corresponding to decision_function(x) < 0.0
        denom = float(self.n_trees) * self.c_max
        d_thresh_exact = -denom * math.log2(-self.offset)
        self.thresh_depth_sum_q8 = int(round(d_thresh_exact * QUANT_IF_DEPTH_SCALE))

        self._handle = self._lib.quant_iforest_create(
            ctypes.c_int32(self.n_trees),
            ctypes.c_int32(self.n_features),
            self._tree_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            self._nodes.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_uint32(self.total_nodes),
            ctypes.c_uint32(self.thresh_depth_sum_q8),
            ctypes.c_double(self.c_max),
            ctypes.c_double(self.offset),
        )
        if not self._handle:
            raise MemoryError("Failed to allocate QuantIForestModel")

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib is not None:
            lib.quant_iforest_free(handle)
            self._handle = None

    @property
    def memory_bytes(self) -> int:
        return int(self._lib.quant_iforest_memory_bytes(self._handle))

    def eval_batch(self, X_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X_c = np.ascontiguousarray(X_u8, dtype=np.uint8)
        assert X_c.ndim == 2 and X_c.shape[1] == self.n_features
        n = X_c.shape[0]
        depth_sum_q8 = np.empty(n, dtype=np.uint32)
        preds = np.empty(n, dtype=np.int32)
        self._lib.quant_iforest_eval_batch(
            self._handle,
            X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(n),
            depth_sum_q8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            preds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return depth_sum_q8, preds

    def leaf_ids_batch(self, X_u8: np.ndarray) -> np.ndarray:
        X_c = np.ascontiguousarray(X_u8, dtype=np.uint8)
        assert X_c.ndim == 2 and X_c.shape[1] == self.n_features
        n = X_c.shape[0]
        out = np.empty((n, self.n_trees), dtype=np.uint16)
        self._lib.quant_iforest_leaf_ids_batch(
            self._handle,
            X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(n),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        return out

    def reconstruct_decisions(self, depth_sum_q8: np.ndarray) -> np.ndarray:
        denom = float(self.n_trees) * self.c_max
        d_float = depth_sum_q8.astype(np.float64) / float(QUANT_IF_DEPTH_SCALE)
        return -np.exp2(-d_float / denom) - self.offset

    def tau_to_depth_q8(self, tau: float) -> int:
        return int(self._lib.quant_iforest_tau_to_depth_q8(self._handle, ctypes.c_double(tau)))

    def bench_ns(self, X_u8: np.ndarray, warmup: int = 2000) -> Tuple[np.ndarray, int]:
        X_c = np.ascontiguousarray(X_u8, dtype=np.uint8)
        n = X_c.shape[0]
        lat_ns = np.empty(n, dtype=np.uint64)
        sink = int(
            self._lib.quant_iforest_bench_ns(
                self._handle,
                X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int32(n),
                ctypes.c_int32(warmup),
                lat_ns.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            )
        )
        return lat_ns, sink

    def bench_throughput_ns(self, X_u8: np.ndarray, reps: int = 5) -> Tuple[float, int]:
        X_c = np.ascontiguousarray(X_u8, dtype=np.uint8)
        n = X_c.shape[0]
        sink = ctypes.c_uint64(0)
        total_ns = int(
            self._lib.quant_iforest_bench_throughput_ns(
                self._handle,
                X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int32(n),
                ctypes.c_int32(reps),
                ctypes.byref(sink),
            )
        )
        ns_per_frame = total_ns / float(n * reps)
        return ns_per_frame, int(sink.value)


def measure_timer_overhead_ns(n_samples: int = 50000) -> Dict[str, float]:
    lib = _ensure_library()
    out = np.empty(n_samples, dtype=np.uint64)
    lib.quant_iforest_measure_timer_overhead_ns(
        ctypes.c_int32(n_samples),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    return {
        "p50_ns": float(np.percentile(out, 50)),
        "p95_ns": float(np.percentile(out, 95)),
        "p99_ns": float(np.percentile(out, 99)),
        "mean_ns": float(np.mean(out)),
    }


def bench_v1_fast_iforest_c(
    v1_fast_model: object,
    X_f32: np.ndarray,
    warmup: int = 2000,
    reps: int = 5,
) -> Tuple[np.ndarray, float, int]:
    """Benchmark v1.0 `poc_ips/fast_iforest.c` directly from C via function pointer."""
    lib = _ensure_library()
    fn_addr = ctypes.cast(v1_fast_model._lib.iforest_decision_one, ctypes.c_void_p)
    handle = ctypes.c_void_p(v1_fast_model._handle)
    X_c = np.ascontiguousarray(X_f32, dtype=np.float32)
    n, nf = X_c.shape

    lat_ns = np.empty(n, dtype=np.uint64)
    sink = int(
        lib.bench_v1_iforest_ns(
            fn_addr,
            handle,
            X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int32(nf),
            ctypes.c_int32(n),
            ctypes.c_int32(warmup),
            lat_ns.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
    )
    tp_sink = ctypes.c_double(0.0)
    total_ns = int(
        lib.bench_v1_iforest_throughput_ns(
            fn_addr,
            handle,
            X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int32(nf),
            ctypes.c_int32(n),
            ctypes.c_int32(reps),
            ctypes.byref(tp_sink),
        )
    )
    ns_per_frame = total_ns / float(n * reps)
    return lat_ns, ns_per_frame, sink
