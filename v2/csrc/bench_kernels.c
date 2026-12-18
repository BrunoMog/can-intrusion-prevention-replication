#define _GNU_SOURCE

#include "ips_caches_c11.h"
#include "level1_temporal.h"
#include "level2_predictor.h"
#include "level3_cross_id.h"
#include "quant_iforest.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>

#ifndef IPS_BUILD_PROFILE
#define IPS_BUILD_PROFILE "unknown"
#endif

#ifndef IPS_BUILD_CFLAGS
#define IPS_BUILD_CFLAGS "unknown"
#endif

#define BENCH_SEED              0xC4A195002026ULL
#define BENCH_NOW_NS            1000000000ULL
#define BENCH_TTL_FAR_NS        (1ULL << 60)
#define BENCH_L3_TMAX_NS        (1ULL << 50)
#define BENCH_READER_SEQ_CEIL   (1ULL << 50)
#define BENCH_READER_TS_CEIL    (1ULL << 50)

#define ALLOW_POOL_SIZE         128
#define BLOCK_FULL_POOL_SIZE    64
#define TRAFFIC_POOL_SIZE       4096
#define L1_NUM_IDS              46
#define L2_NUM_TRAINED          42
#define L3_NUM_CALIBRATED       8
#define L3_NUM_PARTNERS         16
#define QUOTA_REFRESH_BLOCK     16384
#define PROGRESS_SUBWINDOWS     20
#define PROGRESS_MIN_ITERS_SW   250

#define CHECK_PTHREAD(call) do { \
    int _pt_rc = (call); \
    if (_pt_rc != 0) { \
        fprintf(stderr, "Fatal pthread error in %s: %s (%d)\n", #call, strerror(_pt_rc), _pt_rc); \
        exit(1); \
    } \
} while (0)

#define CHECK_BARRIER_WAIT(bp) do { \
    int _bw_rc = pthread_barrier_wait(bp); \
    if (_bw_rc != 0 && _bw_rc != PTHREAD_BARRIER_SERIAL_THREAD) { \
        fprintf(stderr, "Fatal pthread_barrier_wait error: %s (%d)\n", strerror(_bw_rc), _bw_rc); \
        exit(1); \
    } \
} while (0)

/* CAN 2.0A 500 kbps timing envelopes (aligned with v2/sim_can_v2.py) */
#define ENV_WIRE_PHASE_A_NS     80000ULL
#define ENV_HW0_PHASE_A_NS      70000ULL
#define ENV_HW2_PHASE_A_NS      68000ULL
#define ENV_HW10_PHASE_A_NS     60000ULL

#define ENV_WIRE_D4_NS          86000ULL
#define ENV_HW0_D4_NS           86000ULL
#define ENV_HW2_D4_NS           84000ULL
#define ENV_HW10_D4_NS          76000ULL

#define ENV_WIRE_D7_NS          38000ULL
#define ENV_HW0_D7_NS           38000ULL
#define ENV_HW2_D7_NS           36000ULL
#define ENV_HW10_D7_NS          28000ULL

typedef struct {
    int   n_samples;
    int   warmup;
    int   batch_size;
    int   batches;
    int   integrity_iters;
    int   core_t1_req;       /* -1 = auto */
    int   core_t2_req;       /* -1 = auto */
    int   mlock_req;
    int   rt_fifo_req;
    int   allow_single_core; /* 0 = strict >= 2 distinct CPUs (default) */
    const char *output_path;
} BenchConfig;

typedef struct {
    int      total;
    int      with_progress;
    uint64_t commits_min;
    uint64_t commits_max;
    uint64_t commits_total;
} SubwindowProgress;

typedef struct {
    uint32_t regions_touched;
    uint64_t bytes_touched;
} PrefaultTracker;

typedef struct {
    double mean_ns;
    double p50_ns;
    double p95_ns;
    double p99_ns;
    double p99_9_ns;
    double max_ns;
} LatencyStats;

typedef struct {
    uint64_t wire_raw;
    uint64_t code_hw_0us;
    uint64_t code_hw_2us;
    uint64_t code_hw_10us;
} EnvelopeMisses;

typedef struct {
    uint16_t can_id;
    uint8_t  d8[8];
} CanKey8;

/* ============================================================================
 * Utilities: PRNG, Timing, Sorting, Prefault, System Introspection
 * ============================================================================ */

static inline uint64_t sm64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t now_monotonic_raw_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static size_t align64(size_t bytes) {
    size_t p = ((bytes + 63u) / 64u) * 64u;
    return p ? p : 64u;
}

static void prefault_rw(PrefaultTracker *pt, void *ptr, size_t bytes, size_t page_sz) {
    if (!ptr || bytes == 0u) return;
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    for (size_t off = 0; off < bytes; off += page_sz) {
        uint8_t v = p[off];
        p[off] = v;
    }
    uint8_t last = p[bytes - 1u];
    p[bytes - 1u] = last;
    if (pt) {
        pt->regions_touched++;
        pt->bytes_touched += (uint64_t)bytes;
    }
}

/* Read-only prefault for single-threaded setup over zero-initialized regions containing _Atomic fields. */
static volatile uint64_t g_prefault_ro_sink = 0ULL;
static void prefault_ro(PrefaultTracker *pt, const void *ptr, size_t bytes, size_t page_sz) {
    if (!ptr || bytes == 0u) return;
    const volatile uint8_t *p = (const volatile uint8_t *)ptr;
    uint64_t acc = 0ULL;
    for (size_t off = 0; off < bytes; off += page_sz) {
        acc += p[off];
    }
    acc += p[bytes - 1u];
    g_prefault_ro_sink ^= acc;
    if (pt) {
        pt->regions_touched++;
        pt->bytes_touched += (uint64_t)bytes;
    }
}

static void prefault_cache_table(PrefaultTracker *pt, IpsCacheTable *tbl, size_t page_sz) {
    if (!tbl || tbl->num_sets == 0u) return;
    size_t n_slots = (size_t)tbl->num_sets * (size_t)IPS_CACHE_WAYS;
    prefault_ro(pt, tbl->slots, n_slots * sizeof(IpsAtomicSlot32), page_sz);
    prefault_ro(pt, tbl->ref_bits, n_slots * sizeof(_Atomic uint8_t), page_sz);
    prefault_ro(pt, tbl->uses_rem, n_slots * sizeof(_Atomic uint32_t), page_sz);
    prefault_rw(pt, tbl->clock_hands, (size_t)tbl->num_sets * sizeof(uint8_t), page_sz);
}

static void prefault_spsc_ring(PrefaultTracker *pt, IpsSpscRing *r, size_t page_sz) {
    if (!r || !r->items || r->cap == 0u || r->elem_size == 0u) return;
    prefault_rw(pt, r->items, (size_t)r->cap * r->elem_size, page_sz);
}

static void sw_init(SubwindowProgress *sw, int total_iters, int *out_idx, int *out_next_end) {
    memset(sw, 0, sizeof(*sw));
    int by_size = total_iters / PROGRESS_MIN_ITERS_SW;
    if (by_size < 1) by_size = 1;
    sw->total = (by_size < PROGRESS_SUBWINDOWS) ? by_size : PROGRESS_SUBWINDOWS;
    sw->commits_min = UINT64_MAX;
    *out_idx = 0;
    *out_next_end = (int)(((int64_t)1 * (int64_t)total_iters) / (int64_t)sw->total);
    if (*out_next_end < 1 && total_iters > 0) *out_next_end = 1;
}

static inline void sw_record_tick(
    SubwindowProgress      *sw,
    int                     completed_iters,
    int                     total_iters,
    int                    *sw_idx,
    int                    *sw_next_end,
    uint64_t         *sw_prev_c,
    _Atomic uint64_t *writer_commits
) {
    while (*sw_idx < sw->total && completed_iters >= *sw_next_end) {
        uint64_t cur_c = atomic_load_explicit(writer_commits, memory_order_acquire);
        uint64_t dc = cur_c - *sw_prev_c;
        *sw_prev_c = cur_c;
        if (dc > 0ULL) sw->with_progress++;
        if (dc < sw->commits_min) sw->commits_min = dc;
        if (dc > sw->commits_max) sw->commits_max = dc;
        (*sw_idx)++;
        if (*sw_idx < sw->total) {
            *sw_next_end = (int)(((int64_t)(*sw_idx + 1) * (int64_t)total_iters) / (int64_t)sw->total);
        }
    }
}

static void sw_finalize(SubwindowProgress *sw, uint64_t total_commits) {
    sw->commits_total = total_commits;
    if (sw->commits_min == UINT64_MAX) sw->commits_min = 0ULL;
}

static void read_cache_set_seq_vers(const IpsCacheTable *tbl, uint32_t set_idx, uint32_t out_v[IPS_CACHE_WAYS]) {
    size_t base = (size_t)set_idx * (size_t)IPS_CACHE_WAYS;
    for (uint32_t w = 0u; w < IPS_CACHE_WAYS; w++) {
        out_v[w] = atomic_load_explicit(&tbl->slots[base + w].seq_ver, memory_order_acquire);
    }
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double percentile_sorted(const double *sorted, size_t n, double q) {
    if (n == 0u) return 0.0;
    if (n == 1u) return sorted[0];
    double pos = q * (double)(n - 1u);
    size_t lo = (size_t)pos;
    size_t hi = lo + 1u;
    if (hi >= n) return sorted[n - 1u];
    double frac = pos - (double)lo;
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

static LatencyStats compute_stats(double *samples, size_t n) {
    LatencyStats st;
    memset(&st, 0, sizeof(st));
    if (n == 0u) return st;
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) sum += samples[i];
    st.mean_ns = sum / (double)n;
    qsort(samples, n, sizeof(double), cmp_double_asc);
    st.p50_ns = percentile_sorted(samples, n, 0.50);
    st.p95_ns = percentile_sorted(samples, n, 0.95);
    st.p99_ns = percentile_sorted(samples, n, 0.99);
    st.p99_9_ns = percentile_sorted(samples, n, 0.999);
    st.max_ns = samples[n - 1u];
    return st;
}

static EnvelopeMisses count_misses(
    const double *samples,
    size_t        n,
    uint64_t      b_wire,
    uint64_t      b_hw0,
    uint64_t      b_hw2,
    uint64_t      b_hw10
) {
    EnvelopeMisses m;
    memset(&m, 0, sizeof(m));
    for (size_t i = 0; i < n; i++) {
        double v = samples[i];
        if (v > (double)b_wire) m.wire_raw++;
        if (v > (double)b_hw0)  m.code_hw_0us++;
        if (v > (double)b_hw2)  m.code_hw_2us++;
        if (v > (double)b_hw10) m.code_hw_10us++;
    }
    return m;
}

static void json_escape_print(FILE *f, const char *s) {
    fputc('"', f);
    for (const char *p = s; p && *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (c == '"' || c == '\\') {
            fputc('\\', f);
            fputc((int)c, f);
        } else if (c == '\n') {
            fputs("\\n", f);
        } else if (c == '\r') {
            fputs("\\r", f);
        } else if (c == '\t') {
            fputs("\\t", f);
        } else if (c < 0x20u) {
            fprintf(f, "\\u%04x", (unsigned int)c);
        } else {
            fputc((int)c, f);
        }
    }
    fputc('"', f);
}

static const char *arch_macro_name(void) {
#if defined(__aarch64__)
    return "aarch64";
#elif defined(__x86_64__)
    return "x86_64";
#elif defined(__arm__)
    return "arm";
#else
    return "unknown";
#endif
}

static void format_compiler_version(char *buf, size_t cap) {
#if defined(__clang__)
    snprintf(buf, cap, "clang %d.%d.%d", __clang_major__, __clang_minor__, __clang_patchlevel__);
#elif defined(__GNUC__)
    snprintf(buf, cap, "gcc %d.%d.%d", __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
#else
    snprintf(buf, cap, "unknown");
#endif
}

static void trim_ws(char *s) {
    size_t len = strlen(s);
    while (len > 0u && (s[len - 1u] == '\n' || s[len - 1u] == '\r' || s[len - 1u] == ' ' || s[len - 1u] == '\t')) {
        s[--len] = '\0';
    }
    char *start = s;
    while (*start == ' ' || *start == '\t') start++;
    if (start != s) memmove(s, start, strlen(start) + 1u);
}

static void read_cpu_info(char *impl, size_t impl_cap, char *part, size_t part_cap, char *model, size_t model_cap) {
    snprintf(impl, impl_cap, "unknown");
    snprintf(part, part_cap, "unknown");
    snprintf(model, model_cap, "unknown");

    FILE *f = fopen("/proc/cpuinfo", "r");
    if (f) {
        char line[512];
        while (fgets(line, sizeof(line), f)) {
            char *colon = strchr(line, ':');
            if (!colon) continue;
            *colon = '\0';
            char *key = line;
            char *val = colon + 1;
            trim_ws(key);
            trim_ws(val);
            if (strcmp(key, "CPU implementer") == 0 && strcmp(impl, "unknown") == 0) {
                snprintf(impl, impl_cap, "%s", val);
            } else if (strcmp(key, "CPU part") == 0 && strcmp(part, "unknown") == 0) {
                snprintf(part, part_cap, "%s", val);
            } else if (strcmp(key, "model name") == 0 && strcmp(model, "unknown") == 0) {
                snprintf(model, model_cap, "%s", val);
            } else if (strcmp(key, "vendor_id") == 0 && strcmp(impl, "unknown") == 0) {
                snprintf(impl, impl_cap, "%s", val);
            }
        }
        fclose(f);
    }

    if (strcmp(model, "unknown") == 0) {
        if (strcmp(impl, "0x41") == 0) {
            if (strcmp(part, "0xd08") == 0) snprintf(model, model_cap, "Cortex-A72");
            else if (strcmp(part, "0xd49") == 0) snprintf(model, model_cap, "Neoverse-N2");
            else if (strcmp(part, "0xd40") == 0) snprintf(model, model_cap, "Neoverse-N1");
            else if (strcmp(part, "0xd0b") == 0) snprintf(model, model_cap, "Cortex-A76");
            else if (strcmp(part, "0xd07") == 0) snprintf(model, model_cap, "Cortex-A57");
            else if (strcmp(part, "0xd05") == 0) snprintf(model, model_cap, "Cortex-A55");
            else if (strcmp(part, "0xd03") == 0) snprintf(model, model_cap, "Cortex-A53");
        }
    }
    if (strcmp(model, "unknown") == 0) {
        FILE *dt = fopen("/proc/device-tree/model", "r");
        if (dt) {
            if (fgets(model, (int)model_cap, dt)) {
                trim_ws(model);
            }
            fclose(dt);
        }
    }
}

static void read_proc_mem_bytes(uint64_t *out_rss, uint64_t *out_hwm) {
    *out_rss = 0ULL;
    *out_hwm = 0ULL;
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        unsigned long long kb = 0ULL;
        if (sscanf(line, "VmRSS: %llu kB", &kb) == 1) {
            *out_rss = (uint64_t)kb * 1024ULL;
        } else if (sscanf(line, "VmHWM: %llu kB", &kb) == 1) {
            *out_hwm = (uint64_t)kb * 1024ULL;
        }
    }
    fclose(f);
}

static const char *sched_policy_name(int pol) {
    switch (pol) {
        case SCHED_OTHER: return "SCHED_OTHER";
        case SCHED_FIFO:  return "SCHED_FIFO";
        case SCHED_RR:    return "SCHED_RR";
#ifdef SCHED_BATCH
        case SCHED_BATCH: return "SCHED_BATCH";
#endif
#ifdef SCHED_IDLE
        case SCHED_IDLE:  return "SCHED_IDLE";
#endif
        default:          return "UNKNOWN";
    }
}

static int parse_int_range(const char *str, int min_v, int max_v, int *out) {
    if (!str || !*str) return 0;
    char *end = NULL;
    errno = 0;
    long v = strtol(str, &end, 10);
    if (errno != 0 || end == str || *end != '\0') return 0;
    if (v < (long)min_v || v > (long)max_v) return 0;
    *out = (int)v;
    return 1;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s [options]\n"
        "  --samples N          Individual samples per benchmark [100..1000000] (default 50000)\n"
        "  --warmup W           Warmup iterations [0..1000000] (default 5000)\n"
        "  --batch-size K       Calls per batch for microkernels [16..4096] (default 256)\n"
        "  --batches B          Independent batches per microkernel [50..50000] (default 2000)\n"
        "  --integrity-iters I  Concurrent 2T integrity checks [100..10000000] (default 200000)\n"
        "  --core-t1 SPEC       CPU ID for Thread 1 (reader) or 'auto' (default auto)\n"
        "  --core-t2 SPEC       CPU ID for Thread 2 (writer) or 'auto' (default auto)\n"
        "  --mlock 0|1          Attempt mlockall after prefault (default 0)\n"
        "  --rt-fifo PRIO       Attempt SCHED_FIFO priority [0..99] on T1 (default 0)\n"
        "  --allow-single-core  Allow running with < 2 CPUs (smoke tests only; disables distinct-core gate)\n"
        "  --output PATH        Write JSON report to PATH (default stdout)\n",
        prog
    );
}

/* ============================================================================
 * Memory Accounting (Allocated vs Logical)
 * ============================================================================ */

static size_t qif_allocated_bytes(const QuantIForestModel *m) {
    if (!m) return 0u;
    return sizeof(QuantIForestModel)
         + align64((size_t)m->n_trees * sizeof(uint32_t))
         + align64((size_t)m->total_nodes * sizeof(QuantIFNode));
}

static size_t cache_table_allocated_bytes(const IpsCacheTable *tbl) {
    size_t n_slots = (size_t)tbl->num_sets * IPS_CACHE_WAYS;
    return align64(n_slots * sizeof(IpsAtomicSlot32))
         + align64(n_slots * sizeof(_Atomic uint8_t))
         + align64(n_slots * sizeof(_Atomic uint32_t))
         + (size_t)tbl->num_sets * sizeof(uint8_t);
}

static size_t ips_c11_allocated_bytes(const IpsC11State *st) {
    if (!st) return 0u;
    return sizeof(IpsC11State)
         + cache_table_allocated_bytes(&st->cache2_allow)
         + cache_table_allocated_bytes(&st->cache2_block_prefix)
         + cache_table_allocated_bytes(&st->cache2_block_full)
         + cache_table_allocated_bytes(&st->cache1_quarantine)
         + align64((size_t)st->max_id_slots * sizeof(CanIdTemporalState))
         + align64((size_t)st->max_id_slots * sizeof(CanIdTripleBuf))
         + align64((size_t)st->ring_t1_to_t2.cap * st->ring_t1_to_t2.elem_size)
         + align64((size_t)st->ring_t2_to_t3.cap * st->ring_t2_to_t3.elem_size)
         + align64((size_t)st->ring_t3_to_t2.cap * st->ring_t3_to_t2.elem_size);
}

static size_t level2_allocated_bytes(const Level2Engine *eng) {
    if (!eng) return 0u;
    size_t tot = sizeof(Level2Engine)
               + align64(IPS_MAX_CAN_ID_SLOTS * sizeof(L2IdHistory))
               + align64(IPS_MAX_CAN_ID_SLOTS * sizeof(L2IdCalParams));
    if (eng->ar_f32) tot += align64(IPS_MAX_CAN_ID_SLOTS * sizeof(L2ArF32Weights));
    if (eng->ar_i16) tot += align64(IPS_MAX_CAN_ID_SLOTS * sizeof(L2ArI16Weights));
    if (eng->mlp_perid_f32) tot += align64(IPS_MAX_CAN_ID_SLOTS * sizeof(L2MlpPerIdF32Weights));
    if (eng->mlp_perid_i16) tot += align64(IPS_MAX_CAN_ID_SLOTS * sizeof(L2MlpPerIdI16Weights));
    if (eng->mlp_shared_f32) tot += align64(sizeof(L2MlpSharedF32Weights));
    if (eng->ar8_f32) tot += align64(IPS_MAX_CAN_ID_SLOTS * sizeof(L2Ar8F32Weights));
    return tot;
}

/* ============================================================================
 * Deterministic Fixture Builders
 * ============================================================================ */

static QuantIForestModel *build_synthetic_iforest(int32_t n_trees, int32_t depth, uint64_t seed) {
    uint32_t nodes_per_tree = (1u << (uint32_t)(depth + 1)) - 1u;
    uint32_t internal_count = (1u << (uint32_t)depth) - 1u;
    uint32_t total_nodes = (uint32_t)n_trees * nodes_per_tree;

    uint32_t *offsets = (uint32_t *)malloc((size_t)n_trees * sizeof(uint32_t));
    QuantIFNode *nodes = (QuantIFNode *)calloc((size_t)total_nodes, sizeof(QuantIFNode));
    if (!offsets || !nodes) {
        free(offsets);
        free(nodes);
        return NULL;
    }

    uint64_t rng = seed;
    for (int32_t t = 0; t < n_trees; t++) {
        uint32_t base = (uint32_t)t * nodes_per_tree;
        offsets[t] = base;
        for (uint32_t i = 0u; i < nodes_per_tree; i++) {
            QuantIFNode *nd = &nodes[base + i];
            if (i < internal_count) {
                nd->left = (uint16_t)(2u * i + 1u);
                nd->right = (uint16_t)(2u * i + 2u);
                nd->feature = (uint8_t)(sm64_next(&rng) % 5u);
                nd->thresh = (uint8_t)(32u + (sm64_next(&rng) % 193u));
                nd->_pad = 0u;
            } else {
                nd->left = QUANT_IF_LEAF_SENTINEL;
                nd->right = (uint16_t)((uint32_t)depth << QUANT_IF_DEPTH_SHIFT);
                nd->feature = 0u;
                nd->thresh = 0u;
                nd->_pad = 0u;
            }
        }
    }

    uint32_t thresh_q8 = (uint32_t)n_trees * ((uint32_t)(depth - 1) << QUANT_IF_DEPTH_SHIFT);
    QuantIForestModel *m = quant_iforest_create(
        n_trees, 5, offsets, nodes, total_nodes, thresh_q8, 12.0, -0.5
    );
    free(offsets);
    free(nodes);
    return m;
}

static void setup_l1_engine(Level1Engine *eng) {
    float sd[5] = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f};
    float se[5] = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f};
    for (int s = 0; s < L1_NUM_IDS; s++) {
        int32_t slot = level1_register_id(eng, (uint16_t)(0x100 + s), 10000000.0, 100000.0, sd, se);
        if (slot >= 0) {
            level1_set_id_thresholds(eng, slot, 5.0f, 10.0f, 100.0f, 200.0f);
        }
    }
}

static void setup_l2_engine(Level2Engine *eng, uint64_t seed) {
    uint64_t rng = seed;
    int16_t W_q[L2_OUT_DIM * L2_IN_DIM];
    float scale[L2_OUT_DIM];
    float b[L2_OUT_DIM];
    float sigma_res[L2_OUT_DIM] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};

    for (int s = 0; s < L2_NUM_TRAINED; s++) {
        for (size_t i = 0; i < L2_OUT_DIM * L2_IN_DIM; i++) {
            int32_t v = (int32_t)(sm64_next(&rng) % 2001ULL) - 1000;
            if (v == 0) v = 17;
            W_q[i] = (int16_t)v;
        }
        for (size_t o = 0; o < L2_OUT_DIM; o++) {
            scale[o] = 0.0005f;
            b[o] = 0.25f;
        }
        level2_set_id_cal(eng, s, sigma_res, 100.0f);
        level2_set_id_masks(eng, s, 0x1Fu, 0x00u);
        level2_set_ar_i16(eng, s, W_q, scale, b);
    }
}

static void setup_l3_engine(Level3Engine *eng, uint64_t seed) {
    uint64_t rng = seed;
    float mu[8] = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f, 70.0f, 80.0f};
    float inv_std[8] = {0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
    for (int s = 0; s < L1_NUM_IDS; s++) {
        level3_set_slot_stats(eng, s, mu, inv_std, BENCH_L3_TMAX_NS);
    }

    float W_K[L3_KEY_DIM * 8];
    float b_K[L3_KEY_DIM];
    for (size_t i = 0; i < L3_KEY_DIM * 8; i++) {
        W_K[i] = 0.02f * (float)((int)(sm64_next(&rng) % 11ULL) - 5);
    }
    for (size_t i = 0; i < L3_KEY_DIM; i++) {
        b_K[i] = 0.01f * (float)(i + 1u);
    }
    level3_set_shared_key(eng, W_K, b_K);

    uint16_t partners[L3_NUM_PARTNERS];
    for (int p = 0; p < L3_NUM_PARTNERS; p++) {
        partners[p] = (uint16_t)(16 + p);
    }
    float sig[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};

    if (eng->variant == L3_VAR_ATTN || eng->variant == L3_VAR_ATTN_FIFO) {
        float q[2 * 8], a_b[2 * 16], gam[2] = {0.3f, 0.5f}, hg[5] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
        float W_V[16 * 5 * 8], b_V[16 * 5];
        for (size_t i = 0; i < 16; i++) q[i] = 0.1f + 0.01f * (float)i;
        for (size_t i = 0; i < 32; i++) a_b[i] = 0.01f * (float)(i % 4u);
        memset(W_V, 0, sizeof(W_V));
        memset(b_V, 0, sizeof(b_V));
        for (int p = 0; p < L3_NUM_PARTNERS; p++) {
            for (int b = 0; b < 5; b++) {
                W_V[(p * 5 + b) * 8 + b] = 1.0f;
                b_V[p * 5 + b] = mu[b];
            }
        }
        for (int s = 0; s < L3_NUM_CALIBRATED; s++) {
            level3_set_attn_weights(eng, s, partners, L3_NUM_PARTNERS, q, a_b, gam, hg, W_V, b_V);
            level3_set_id_cal(eng, s, sig, 100.0f, 100.0f, 0x1Fu);
        }
    } else {
        float W[5 * 128], b[5];
        memset(W, 0, sizeof(W));
        for (int o = 0; o < 5; o++) {
            b[o] = mu[o];
            for (int p = 0; p < L3_NUM_PARTNERS; p++) {
                W[o * 128 + p * 8 + o] = 0.5f;
            }
        }
        for (int s = 0; s < L3_NUM_CALIBRATED; s++) {
            level3_set_linear_weights(eng, s, partners, L3_NUM_PARTNERS, W, b);
            level3_set_id_cal(eng, s, sig, 100.0f, 100.0f, 0x1Fu);
        }
    }
}

static void refresh_cache_quotas(
    IpsC11State   *caches,
    const CanKey8 *allow_pool,
    int            n_allow,
    const CanKey8 *bf_pool,
    int            n_bf,
    uint64_t       seq
) {
    for (int i = 0; i < n_allow; i++) {
        ips_c11_t2_insert_allow(
            caches, allow_pool[i].can_id, allow_pool[i].d8, allow_pool[i].d8 + 5,
            BENCH_TTL_FAR_NS, seq, UINT16_MAX, BENCH_NOW_NS
        );
    }
    for (int i = 0; i < n_bf; i++) {
        ips_c11_t2_insert_block_full(
            caches, bf_pool[i].can_id, bf_pool[i].d8,
            BENCH_TTL_FAR_NS, seq, UINT16_MAX, BENCH_NOW_NS
        );
    }
}

static int build_cache_pools_and_overlap(
    CanKey8  *allow_pool,
    CanKey8  *bf_pool,
    CanKey8  *k_miss_d4,
    CanKey8  *k_write_d4,
    CanKey8  *k_miss_d7,
    CanKey8  *k_write_d7,
    int      *out_set_overlap_verified,
    uint32_t *out_d7_set_idx
) {
    uint64_t rng = BENCH_SEED ^ 0xA5A55A5A1234ULL;
    IpsC11State *probe = ips_c11_create(128u, 64u, 64u, 64u, 64u);
    if (!probe) return 0;

    /* 1. Build 128-key ALLOW pool with zero eviction */
    int allow_ok = 0;
    for (int attempt = 0; attempt < 64 && !allow_ok; attempt++) {
        IpsC11State *t = ips_c11_create(128u, 64u, 64u, 64u, 64u);
        if (!t) { ips_c11_destroy(probe); return 0; }
        for (int i = 0; i < ALLOW_POOL_SIZE; i++) {
            allow_pool[i].can_id = (uint16_t)(0x100 + (i % L3_NUM_CALIBRATED));
            uint64_t r = sm64_next(&rng);
            for (int b = 0; b < 8; b++) allow_pool[i].d8[b] = (uint8_t)((r >> (8 * b)) & 0xFFu);
            ips_c11_t2_insert_allow(
                t, allow_pool[i].can_id, allow_pool[i].d8, allow_pool[i].d8 + 5,
                BENCH_TTL_FAR_NS, 1ULL, UINT16_MAX, BENCH_NOW_NS
            );
        }
        int all_hit = 1;
        for (int i = 0; i < ALLOW_POOL_SIZE; i++) {
            IpsLookupResult r = ips_c11_lookup_allow(t, allow_pool[i].can_id, allow_pool[i].d8, BENCH_NOW_NS);
            if (!r.hit) { all_hit = 0; break; }
        }
        ips_c11_destroy(t);
        if (all_hit) allow_ok = 1;
    }

    /* 2. Build 64-key BLOCK_FULL pool with zero eviction */
    int bf_ok = 0;
    for (int attempt = 0; attempt < 64 && !bf_ok; attempt++) {
        IpsC11State *t = ips_c11_create(128u, 64u, 64u, 64u, 64u);
        if (!t) { ips_c11_destroy(probe); return 0; }
        for (int i = 0; i < BLOCK_FULL_POOL_SIZE; i++) {
            bf_pool[i].can_id = (uint16_t)(0x100 + (i % L3_NUM_CALIBRATED));
            uint64_t r = sm64_next(&rng);
            for (int b = 0; b < 8; b++) bf_pool[i].d8[b] = (uint8_t)((r >> (8 * b)) & 0xFFu);
            ips_c11_t2_insert_block_full(
                t, bf_pool[i].can_id, bf_pool[i].d8,
                BENCH_TTL_FAR_NS, 1ULL, UINT16_MAX, BENCH_NOW_NS
            );
        }
        int all_hit = 1;
        for (int i = 0; i < BLOCK_FULL_POOL_SIZE; i++) {
            IpsLookupResult r = ips_c11_lookup_block_full(t, bf_pool[i].can_id, bf_pool[i].d8, BENCH_NOW_NS);
            if (!r.hit) { all_hit = 0; break; }
        }
        ips_c11_destroy(t);
        if (all_hit) bf_ok = 1;
    }

    if (!allow_ok || !bf_ok) {
        ips_c11_destroy(probe);
        return 0;
    }

    /* Populate probe with both pools so we can verify K_miss_d4 and K_miss_d7 truly miss */
    refresh_cache_quotas(probe, allow_pool, ALLOW_POOL_SIZE, bf_pool, BLOCK_FULL_POOL_SIZE, 1ULL);

    int found_miss_d4 = 0;
    for (int tries = 0; tries < 10000; tries++) {
        k_miss_d4->can_id = 0x100u; /* slot 0 (calibrated in L1/L2/L3) */
        uint64_t r = sm64_next(&rng);
        for (int b = 0; b < 8; b++) k_miss_d4->d8[b] = (uint8_t)((r >> (8 * b)) & 0xFFu);
        if (!ips_c11_lookup_allow(probe, k_miss_d4->can_id, k_miss_d4->d8, BENCH_NOW_NS).hit &&
            !ips_c11_lookup_block_prefix(probe, k_miss_d4->can_id, k_miss_d4->d8, BENCH_NOW_NS).hit &&
            !ips_c11_lookup_quarantine(probe, k_miss_d4->can_id, k_miss_d4->d8, BENCH_NOW_NS).hit) {
            found_miss_d4 = 1;
            break;
        }
    }

    int found_miss_d7 = 0;
    for (int tries = 0; tries < 10000; tries++) {
        k_miss_d7->can_id = 0x100u;
        uint64_t r = sm64_next(&rng);
        for (int b = 0; b < 8; b++) k_miss_d7->d8[b] = (uint8_t)((r >> (8 * b)) & 0xFFu);
        if (!ips_c11_lookup_block_full(probe, k_miss_d7->can_id, k_miss_d7->d8, BENCH_NOW_NS).hit) {
            found_miss_d7 = 1;
            break;
        }
    }
    ips_c11_destroy(probe);

    if (!found_miss_d4 || !found_miss_d7) return 0;

    /* 3. Discover K_write_d4 != K_miss_d4 on the EXACT SAME set_idx via public test API */
    IpsC11State *ov_probe = ips_c11_create(128u, 64u, 64u, 64u, 64u);
    if (!ov_probe) return 0;

    ips_c11_test_set_slot_contended(ov_probe, 0, k_miss_d4->can_id, k_miss_d4->d8, 1);
    ips_c11_test_set_slot_contended(ov_probe, 1, k_miss_d4->can_id, k_miss_d4->d8, 1);
    int ov_d4 = 0;
    for (uint32_t tries = 0u; tries < 100000u; tries++) {
        k_write_d4->can_id = 0x150u; /* distinct CAN ID from 0x100 */
        uint64_t r = sm64_next(&rng);
        for (int b = 0; b < 8; b++) k_write_d4->d8[b] = (uint8_t)((r >> (8 * b)) & 0xFFu);
        if (ips_c11_lookup_allow(ov_probe, k_write_d4->can_id, k_write_d4->d8, BENCH_NOW_NS).contended == 1u &&
            ips_c11_lookup_block_prefix(ov_probe, k_write_d4->can_id, k_write_d4->d8, BENCH_NOW_NS).contended == 1u) {
            ov_d4 = 1;
            break;
        }
    }
    ips_c11_test_set_slot_contended(ov_probe, 0, k_miss_d4->can_id, k_miss_d4->d8, 0);
    ips_c11_test_set_slot_contended(ov_probe, 1, k_miss_d4->can_id, k_miss_d4->d8, 0);

    ips_c11_test_set_slot_contended(ov_probe, 2, k_miss_d7->can_id, k_miss_d7->d8, 1);
    int d7_set_found = 0;
    uint32_t d7_set_idx = 0u;
    for (uint32_t s = 0u; s < ov_probe->cache2_block_full.num_sets; s++) {
        uint32_t sv = atomic_load_explicit(
            &ov_probe->cache2_block_full.slots[(size_t)s * IPS_CACHE_WAYS].seq_ver,
            memory_order_acquire
        );
        if (sv & 1u) {
            d7_set_idx = s;
            d7_set_found = 1;
            break;
        }
    }
    int ov_d7 = 0;
    for (uint32_t tries = 0u; tries < 100000u; tries++) {
        k_write_d7->can_id = 0x151u; /* distinct CAN ID from 0x100 */
        uint64_t r = sm64_next(&rng);
        for (int b = 0; b < 8; b++) k_write_d7->d8[b] = (uint8_t)((r >> (8 * b)) & 0xFFu);
        if (ips_c11_lookup_block_full(ov_probe, k_write_d7->can_id, k_write_d7->d8, BENCH_NOW_NS).contended == 1u) {
            ov_d7 = 1;
            break;
        }
    }
    ips_c11_test_set_slot_contended(ov_probe, 2, k_miss_d7->can_id, k_miss_d7->d8, 0);
    ips_c11_destroy(ov_probe);

    if (out_d7_set_idx) *out_d7_set_idx = d7_set_idx;
    *out_set_overlap_verified = (ov_d4 && ov_d7 && d7_set_found) ? 1 : 0;
    return *out_set_overlap_verified;
}

/* ============================================================================
 * Benchmark 2: integrity_2t (CanIdTripleBuf + PerIdKvTripleBuf)
 * ============================================================================ */

typedef struct {
    IpsC11State      *caches;
    Level2Engine     *l2;
    Level3Engine     *l3;
    int               core_t2;
    pthread_barrier_t barrier;
    _Atomic int       stop_flag;
    _Atomic uint64_t  writer_commits;
    int               t2_cpu_observed;
} IntegrityCtx;

static void integ_expected_payload(uint64_t seq, uint32_t slot, uint8_t out[8]) {
    for (uint32_t k = 0u; k < 8u; k++) {
        out[k] = (uint8_t)((seq * 31u + slot * 17u + k * 7u) & 0xFFu);
    }
}

static uint64_t integ_expected_ts(uint64_t seq) {
    return 1000000000ULL + seq * 1000ULL;
}

static void *integrity_writer_thread(void *arg) {
    IntegrityCtx *ctx = (IntegrityCtx *)arg;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(ctx->core_t2, &set);
    CHECK_PTHREAD(pthread_setaffinity_np(pthread_self(), sizeof(set), &set));
    ctx->t2_cpu_observed = sched_getcpu();
    CHECK_BARRIER_WAIT(&ctx->barrier);

    uint64_t seq = 100ULL;
    while (!atomic_load_explicit(&ctx->stop_flag, memory_order_acquire)) {
        seq++;
        uint64_t ts = integ_expected_ts(seq);
        for (uint32_t p = 0u; p < L3_NUM_PARTNERS; p++) {
            uint32_t slot = 16u + p;
            uint8_t pay[8];
            integ_expected_payload(seq, slot, pay);
            level2_t2_commit_and_precompute(ctx->l2, ctx->caches, slot, seq, ts, pay);
            level3_t2_commit_kv(ctx->l3, (int32_t)slot, seq, ts, pay, 1u);
        }
        atomic_fetch_add_explicit(&ctx->writer_commits, 1ULL, memory_order_release);
    }
    return NULL;
}

static void run_integrity_2t(
    int                iters,
    int                core_t1,
    int                core_t2,
    uint64_t          *out_temporal_errs,
    uint64_t          *out_kv_errs,
    uint64_t          *out_kv_updates,
    SubwindowProgress *out_sw,
    int               *out_distinct_cores,
    int               *out_t1_cpu,
    int               *out_t2_cpu
) {
    IpsC11State *caches = ips_c11_create(128u, 64u, 64u, 64u, 64u);
    Level2Engine *l2 = level2_create(L2_VAR_AR_I16, 0.5f);
    Level3Engine *l3 = level3_create(L3_VAR_ATTN, L3_NUM_CALIBRATED, 0.5f);
    if (!caches || !l2 || !l3) {
        fprintf(stderr, "Failed to allocate integrity_2t fixtures\n");
        exit(1);
    }
    setup_l2_engine(l2, BENCH_SEED + 11ULL);
    setup_l3_engine(l3, BENCH_SEED + 22ULL);

    /* Deterministic initial seed (seq=1..16) before spawning writer */
    for (uint64_t s = 1ULL; s <= 16ULL; s++) {
        uint64_t ts = integ_expected_ts(s);
        for (uint32_t slot = 0u; slot < 32u; slot++) {
            uint8_t pay[8];
            integ_expected_payload(s, slot, pay);
            level2_t2_commit_and_precompute(l2, caches, slot, s, ts, pay);
            level3_t2_commit_kv(l3, (int32_t)slot, s, ts, pay, 1u);
        }
    }

    IntegrityCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.caches = caches;
    ctx.l2 = l2;
    ctx.l3 = l3;
    ctx.core_t2 = core_t2;
    ctx.t2_cpu_observed = -1;
    CHECK_PTHREAD(pthread_barrier_init(&ctx.barrier, NULL, 2));
    atomic_init(&ctx.stop_flag, 0);
    atomic_init(&ctx.writer_commits, 0ULL);

    pthread_t th2;
    CHECK_PTHREAD(pthread_create(&th2, NULL, integrity_writer_thread, &ctx));

    *out_t1_cpu = sched_getcpu();
    CHECK_BARRIER_WAIT(&ctx.barrier);

    while (atomic_load_explicit(&ctx.writer_commits, memory_order_acquire) == 0ULL) {
        sched_yield();
    }

    uint64_t temporal_prev_seq[32];
    uint64_t kv_prev_seq[32];
    memset(temporal_prev_seq, 0, sizeof(temporal_prev_seq));
    memset(kv_prev_seq, 0, sizeof(kv_prev_seq));

    uint64_t temporal_errs = 0ULL;
    uint64_t kv_errs = 0ULL;
    uint64_t kv_updates = 0ULL;

    SubwindowProgress sw;
    int sw_idx = 0, sw_next_end = 0;
    sw_init(&sw, iters, &sw_idx, &sw_next_end);
    uint64_t c0 = atomic_load_explicit(&ctx.writer_commits, memory_order_acquire);
    uint64_t sw_prev_c = c0;

    for (int it = 0; it < iters; it++) {

        /* 1. CanIdTripleBuf check on partner slots 16..31 */
        uint32_t slot = 16u + (uint32_t)(it % L3_NUM_PARTNERS);
        const CanIdTemporalState *snap = ips_c11_t1_read_temporal(caches, slot);
        if (!snap || snap->last_committed_seq < temporal_prev_seq[slot]) {
            temporal_errs++;
        } else {
            uint64_t s_now = snap->last_committed_seq;
            temporal_prev_seq[slot] = s_now;
            if (snap->last_valid_ns != integ_expected_ts(s_now)) {
                temporal_errs++;
            }
            uint8_t exp_pay[8];
            integ_expected_payload(s_now, slot, exp_pay);
            if (memcmp(snap->last_payload, exp_pay, 8u) != 0) {
                temporal_errs++;
            }
        }

        /* 2. PerIdKvTripleBuf check via real level3_eval_phase_a() */
        L3PhaseAResult ra = level3_eval_phase_a(l3, 0, BENCH_READER_SEQ_CEIL, BENCH_READER_TS_CEIL);
        if (!ra.l3_available || ra.valid_partners_count != L3_NUM_PARTNERS) {
            kv_errs++;
        }
        for (uint32_t p = 0u; p < L3_NUM_PARTNERS; p++) {
            uint32_t m = 16u + p;
            const PerIdKvEntry *e = &l3->kv_cache[m].buf[l3->kv_cache[m].read_idx];
            if (e->valid != 1u) {
                kv_errs++;
                continue;
            }
            if (e->frame_seq < kv_prev_seq[m]) {
                kv_errs++;
            } else if (e->frame_seq > kv_prev_seq[m]) {
                if (kv_prev_seq[m] > 0ULL) kv_updates++;
                kv_prev_seq[m] = e->frame_seq;
            }
            if (e->ts_ns != integ_expected_ts(e->frame_seq)) {
                kv_errs++;
            }
            uint8_t exp_pay[8];
            integ_expected_payload(e->frame_seq, m, exp_pay);
            float exp_x[8];
            const L3SlotStats *st = &l3->slot_stats[m];
            for (int b = 0; b < 8; b++) {
                exp_x[b] = ((float)exp_pay[b] - st->mu[b]) * st->inv_std[b];
                if (fabsf(e->x_norm[b] - exp_x[b]) > 1e-6f) {
                    kv_errs++;
                }
            }
            for (uint32_t d = 0u; d < L3_KEY_DIM; d++) {
                float acc = l3->b_K[d];
                for (int b = 0; b < 8; b++) acc += l3->W_K[d][b] * exp_x[b];
                if (fabsf(e->k_proj[d] - acc) > 1e-5f) {
                    kv_errs++;
                }
            }
        }
        if (it + 1 == sw_next_end) {
            sw_record_tick(&sw, it + 1, iters, &sw_idx, &sw_next_end, &sw_prev_c, &ctx.writer_commits);
        }
    }

    uint64_t c1 = atomic_load_explicit(&ctx.writer_commits, memory_order_acquire);
    sw_finalize(&sw, c1 - c0);
    atomic_store_explicit(&ctx.stop_flag, 1, memory_order_release);
    CHECK_PTHREAD(pthread_join(th2, NULL));
    CHECK_PTHREAD(pthread_barrier_destroy(&ctx.barrier));

    *out_temporal_errs = temporal_errs;
    *out_kv_errs = kv_errs;
    *out_kv_updates = kv_updates;
    *out_sw = sw;
    *out_t2_cpu = ctx.t2_cpu_observed;
    *out_distinct_cores = (*out_t1_cpu >= 0 && *out_t2_cpu >= 0 && *out_t1_cpu != *out_t2_cpu) ? 1 : 0;
    (void)core_t1;

    level3_destroy(l3);
    level2_destroy(l2);
    ips_c11_destroy(caches);
}

/* ============================================================================
 * Contended 2-Thread Composite Benchmarks (19..22)
 * ============================================================================ */

enum {
    CONT_MODE_PHASE_A = 0,
    CONT_MODE_D4_MISS_S512 = 1,
    CONT_MODE_D7_AUDIT = 2,
    CONT_MODE_D7_BLOCK_LOOKUP = 3
};

typedef struct {
    int               mode;
    int               core_t2;
    IpsC11State      *caches;
    Level2Engine     *l2;
    Level3Engine     *l3;
    CanKey8           k_write_d4;
    CanKey8           k_write_d7;
    const CanKey8    *bf_pool;
    uint64_t          seq_start;
    pthread_barrier_t barrier;
    _Atomic int       stop_flag;
    _Atomic uint64_t  writer_commits;
    int               t2_cpu_observed;
    uint64_t          seq_end;
} ContendedCtx;

static void *contended_writer_thread(void *arg) {
    ContendedCtx *ctx = (ContendedCtx *)arg;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(ctx->core_t2, &set);
    CHECK_PTHREAD(pthread_setaffinity_np(pthread_self(), sizeof(set), &set));
    ctx->t2_cpu_observed = sched_getcpu();
    CHECK_BARRIER_WAIT(&ctx->barrier);

    uint64_t seq = ctx->seq_start;
    uint64_t iter = 0ULL;
    while (!atomic_load_explicit(&ctx->stop_flag, memory_order_acquire)) {
        seq++;
        uint64_t ts = 1000000000ULL + seq * 1000ULL;
        if (ctx->mode == CONT_MODE_PHASE_A) {
            uint32_t slot = (uint32_t)(iter % 32u);
            uint8_t pay[8] = {
                (uint8_t)(10u + (seq & 31u)), (uint8_t)(20u + (seq & 15u)),
                30u, 40u, 50u, 60u, 70u, 80u
            };
            level2_t2_commit_and_precompute(ctx->l2, ctx->caches, slot, seq, ts, pay);
            level3_t2_commit_kv(ctx->l3, (int32_t)slot, seq, ts, pay, 1u);
        } else if (ctx->mode == CONT_MODE_D4_MISS_S512) {
            uint8_t pay[8] = {
                (uint8_t)(10u + (seq & 31u)), (uint8_t)(20u + (seq & 15u)),
                30u, 40u, 50u, 60u, 70u, 80u
            };
            ips_c11_t2_insert_allow(
                ctx->caches, ctx->k_write_d4.can_id, ctx->k_write_d4.d8, ctx->k_write_d4.d8 + 5,
                BENCH_TTL_FAR_NS, seq, UINT16_MAX, BENCH_NOW_NS
            );
            ips_c11_t2_insert_block_prefix(
                ctx->caches, ctx->k_write_d4.can_id, ctx->k_write_d4.d8,
                BENCH_TTL_FAR_NS, seq, UINT16_MAX, BENCH_NOW_NS
            );
            level2_t2_commit_and_precompute(ctx->l2, ctx->caches, 0u, seq, ts, pay);
            uint32_t pslot = 16u + (uint32_t)(iter % L3_NUM_PARTNERS);
            level3_t2_commit_kv(ctx->l3, (int32_t)pslot, seq, ts, pay, 1u);
        } else if (ctx->mode == CONT_MODE_D7_AUDIT) {
            ips_c11_t2_insert_block_full(
                ctx->caches, ctx->k_write_d7.can_id, ctx->k_write_d7.d8,
                BENCH_TTL_FAR_NS, seq, UINT16_MAX, BENCH_NOW_NS
            );
        } else if (ctx->mode == CONT_MODE_D7_BLOCK_LOOKUP) {
            int idx = (int)(iter % BLOCK_FULL_POOL_SIZE);
            ips_c11_t2_insert_block_full(
                ctx->caches, ctx->bf_pool[idx].can_id, ctx->bf_pool[idx].d8,
                BENCH_TTL_FAR_NS, seq, UINT16_MAX, BENCH_NOW_NS
            );
        }
        iter++;
        atomic_fetch_add_explicit(&ctx->writer_commits, 1ULL, memory_order_release);
    }
    ctx->seq_end = seq;
    return NULL;
}

/* ============================================================================
 * JSON Print Helpers
 * ============================================================================ */

static void print_stats_json(FILE *f, const LatencyStats *s) {
    fprintf(f,
        "\"mean_ns\": %.2f, \"p50_ns\": %.2f, \"p95_ns\": %.2f, "
        "\"p99_ns\": %.2f, \"p99_9_ns\": %.2f, \"max_ns\": %.2f",
        s->mean_ns, s->p50_ns, s->p95_ns, s->p99_ns, s->p99_9_ns, s->max_ns
    );
}

static void print_optional_stats_json(FILE *f, const char *key, const LatencyStats *s, size_t n) {
    if (n == 0u) {
        fprintf(f,
            "\"%s\": { \"n_samples\": 0, \"mean_ns\": null, \"p50_ns\": null, "
            "\"p95_ns\": null, \"p99_ns\": null, \"p99_9_ns\": null, \"max_ns\": null }",
            key
        );
    } else {
        fprintf(f, "\"%s\": { \"n_samples\": %zu, ", key, n);
        print_stats_json(f, s);
        fprintf(f, " }");
    }
}

static void print_subwindow_fields_json(FILE *f, const SubwindowProgress *sw) {
    fprintf(f,
        "\"writer_commits_during_reader\": %llu, "
        "\"subwindows_total\": %d, "
        "\"subwindows_with_writer_progress\": %d, "
        "\"writer_commits_per_subwindow_min\": %llu, "
        "\"writer_commits_per_subwindow_max\": %llu",
        (unsigned long long)sw->commits_total,
        sw->total,
        sw->with_progress,
        (unsigned long long)sw->commits_min,
        (unsigned long long)sw->commits_max
    );
}

static void print_misses_json(FILE *f, const EnvelopeMisses *m) {
    fprintf(f,
        "\"misses\": { \"wire_raw\": %llu, \"code_hw_0us\": %llu, "
        "\"code_hw_2us\": %llu, \"code_hw_10us\": %llu }",
        (unsigned long long)m->wire_raw,
        (unsigned long long)m->code_hw_0us,
        (unsigned long long)m->code_hw_2us,
        (unsigned long long)m->code_hw_10us
    );
}

/* ============================================================================
 * Main Benchmark Suite
 * ============================================================================ */

int main(int argc, char **argv) {
    BenchConfig cfg;
    cfg.n_samples = 50000;
    cfg.warmup = 5000;
    cfg.batch_size = 256;
    cfg.batches = 2000;
    cfg.integrity_iters = 200000;
    cfg.core_t1_req = -1;
    cfg.core_t2_req = -1;
    cfg.mlock_req = 0;
    cfg.rt_fifo_req = 0;
    cfg.allow_single_core = 0;
    cfg.output_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--samples") == 0 && i + 1 < argc) {
            if (!parse_int_range(argv[++i], 100, 1000000, &cfg.n_samples)) {
                fprintf(stderr, "Invalid --samples\n"); return 1;
            }
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            if (!parse_int_range(argv[++i], 0, 1000000, &cfg.warmup)) {
                fprintf(stderr, "Invalid --warmup\n"); return 1;
            }
        } else if (strcmp(argv[i], "--batch-size") == 0 && i + 1 < argc) {
            if (!parse_int_range(argv[++i], 16, 4096, &cfg.batch_size)) {
                fprintf(stderr, "Invalid --batch-size\n"); return 1;
            }
        } else if (strcmp(argv[i], "--batches") == 0 && i + 1 < argc) {
            if (!parse_int_range(argv[++i], 50, 50000, &cfg.batches)) {
                fprintf(stderr, "Invalid --batches\n"); return 1;
            }
        } else if (strcmp(argv[i], "--integrity-iters") == 0 && i + 1 < argc) {
            if (!parse_int_range(argv[++i], 100, 10000000, &cfg.integrity_iters)) {
                fprintf(stderr, "Invalid --integrity-iters\n"); return 1;
            }
        } else if (strcmp(argv[i], "--core-t1") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "auto") == 0) cfg.core_t1_req = -1;
            else if (!parse_int_range(v, 0, CPU_SETSIZE - 1, &cfg.core_t1_req)) {
                fprintf(stderr, "Invalid --core-t1: %s\n", v); return 1;
            }
        } else if (strcmp(argv[i], "--core-t2") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "auto") == 0) cfg.core_t2_req = -1;
            else if (!parse_int_range(v, 0, CPU_SETSIZE - 1, &cfg.core_t2_req)) {
                fprintf(stderr, "Invalid --core-t2: %s\n", v); return 1;
            }
        } else if (strcmp(argv[i], "--mlock") == 0 && i + 1 < argc) {
            if (!parse_int_range(argv[++i], 0, 1, &cfg.mlock_req)) {
                fprintf(stderr, "Invalid --mlock\n"); return 1;
            }
        } else if (strcmp(argv[i], "--rt-fifo") == 0 && i + 1 < argc) {
            if (!parse_int_range(argv[++i], 0, 99, &cfg.rt_fifo_req)) {
                fprintf(stderr, "Invalid --rt-fifo\n"); return 1;
            }
        } else if (strcmp(argv[i], "--allow-single-core") == 0) {
            cfg.allow_single_core = 1;
        } else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            cfg.output_path = argv[++i];
        } else {
            fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    /* 1. Affinity mask resolution */
    cpu_set_t avail_mask;
    CPU_ZERO(&avail_mask);
    if (sched_getaffinity(0, sizeof(avail_mask), &avail_mask) != 0) {
        perror("sched_getaffinity");
        return 1;
    }
    int avail_cpus[CPU_SETSIZE];
    int n_avail = 0;
    for (int c = 0; c < CPU_SETSIZE; c++) {
        if (CPU_ISSET(c, &avail_mask)) avail_cpus[n_avail++] = c;
    }
    if (n_avail == 0) {
        fprintf(stderr, "No CPUs available in affinity mask\n");
        return 1;
    }

    if (!cfg.allow_single_core && n_avail < 2) {
        fprintf(stderr,
            "Error: integrity_2t and contended benchmarks require >= 2 CPUs in sched_getaffinity mask (found %d). "
            "Pass --allow-single-core only for non-multicore smoke tests.\n",
            n_avail
        );
        return 1;
    }

    int core_t1 = cfg.core_t1_req;
    if (core_t1 < 0) {
        core_t1 = avail_cpus[n_avail - 1];
    } else if (!CPU_ISSET(core_t1, &avail_mask)) {
        fprintf(stderr, "Requested --core-t1 %d is not in sched_getaffinity mask\n", core_t1);
        return 1;
    }

    int core_t2 = cfg.core_t2_req;
    if (core_t2 < 0) {
        if (n_avail >= 2) {
            int cand = avail_cpus[n_avail - 2];
            core_t2 = (cand != core_t1) ? cand : avail_cpus[n_avail - 1];
        } else {
            core_t2 = avail_cpus[0];
        }
    } else if (!CPU_ISSET(core_t2, &avail_mask)) {
        fprintf(stderr, "Requested --core-t2 %d is not in sched_getaffinity mask\n", core_t2);
        return 1;
    }

    if (!cfg.allow_single_core && core_t1 == core_t2) {
        fprintf(stderr,
            "Error: --core-t1 (%d) and --core-t2 (%d) must be distinct unless --allow-single-core is passed.\n",
            core_t1, core_t2
        );
        return 1;
    }
    const int require_distinct = !cfg.allow_single_core;

    cpu_set_t t1_set;
    CPU_ZERO(&t1_set);
    CPU_SET(core_t1, &t1_set);
    CHECK_PTHREAD(pthread_setaffinity_np(pthread_self(), sizeof(t1_set), &t1_set));
    int t1_cpu_observed = sched_getcpu();

    int rt_fifo_active = 0;
    if (cfg.rt_fifo_req > 0) {
        struct sched_param sp;
        memset(&sp, 0, sizeof(sp));
        sp.sched_priority = cfg.rt_fifo_req;
        if (sched_setscheduler(0, SCHED_FIFO, &sp) == 0) {
            rt_fifo_active = 1;
        }
    }
    int actual_pol = sched_getscheduler(0);
    struct sched_param actual_sp;
    memset(&actual_sp, 0, sizeof(actual_sp));
    sched_getparam(0, &actual_sp);

    /* 2. Build deterministic fixtures */
    QuantIForestModel *l0_s512 = build_synthetic_iforest(100, 7, BENCH_SEED);
    QuantIForestModel *l0_s16384 = build_synthetic_iforest(100, 10, BENCH_SEED + 1ULL);
    IpsC11State *caches = ips_c11_create(128u, 64u, 64u, 64u, 64u);
    Level1Engine *l1 = level1_create(L1_MODE_OPEN_PNP, 2u, 0.5f, 0.5f);
    Level2Engine *l2 = level2_create(L2_VAR_AR_I16, 0.5f);
    Level3Engine *l3_attn = level3_create(L3_VAR_ATTN, L3_NUM_CALIBRATED, 0.5f);
    Level3Engine *l3_linear = level3_create(L3_VAR_LINEAR, L3_NUM_CALIBRATED, 0.5f);

    if (!l0_s512 || !l0_s16384 || !caches || !l1 || !l2 || !l3_attn || !l3_linear) {
        fprintf(stderr, "Failed to allocate benchmark fixtures\n");
        return 1;
    }

    setup_l1_engine(l1);
    setup_l2_engine(l2, BENCH_SEED + 2ULL);
    setup_l3_engine(l3_attn, BENCH_SEED + 3ULL);
    setup_l3_engine(l3_linear, BENCH_SEED + 4ULL);

    CanKey8 allow_pool[ALLOW_POOL_SIZE];
    CanKey8 bf_pool[BLOCK_FULL_POOL_SIZE];
    CanKey8 k_miss_d4, k_write_d4, k_miss_d7, k_write_d7;
    int set_overlap_verified = 0;
    uint32_t d7_set_idx = 0u;
    if (!build_cache_pools_and_overlap(
            allow_pool, bf_pool, &k_miss_d4, &k_write_d4, &k_miss_d7, &k_write_d7,
            &set_overlap_verified, &d7_set_idx)) {
        fprintf(stderr, "Failed to construct non-evicting cache pools or verify set overlap\n");
        return 1;
    }

    /* Warm up all 46 slots monotonically in Level 2 & Level 3 */
    uint64_t g_seq = 0ULL;
    for (int step = 0; step < 16; step++) {
        g_seq++;
        uint64_t ts = 1000000000ULL + g_seq * 1000ULL;
        for (int s = 0; s < L1_NUM_IDS; s++) {
            uint8_t pay[8] = {
                (uint8_t)(10 + ((s + step) & 31)),
                (uint8_t)(20 + ((s + step) & 15)),
                30u, 40u, 50u, 60u, 70u, 80u
            };
            level2_t2_commit_and_precompute(l2, caches, (uint32_t)s, g_seq, ts, pay);
            level3_t2_commit_kv(l3_attn, s, g_seq, ts, pay, 1u);
            level3_t2_commit_kv(l3_linear, s, g_seq, ts, pay, 1u);
        }
    }
    refresh_cache_quotas(caches, allow_pool, ALLOW_POOL_SIZE, bf_pool, BLOCK_FULL_POOL_SIZE, g_seq);

    /* Traffic pool for L0 */
    uint8_t *traffic_u8 = (uint8_t *)malloc((size_t)TRAFFIC_POOL_SIZE * 5u);
    double *per_call_buf = (double *)malloc((size_t)cfg.n_samples * sizeof(double));
    double *per_call_buf_a = (double *)malloc((size_t)cfg.n_samples * sizeof(double));
    double *per_call_buf_b = (double *)malloc((size_t)cfg.n_samples * sizeof(double));
    double *batch_buf = (double *)malloc((size_t)cfg.batches * sizeof(double));
    if (!traffic_u8 || !per_call_buf || !per_call_buf_a || !per_call_buf_b || !batch_buf) {
        fprintf(stderr, "Failed to allocate sample buffers\n");
        return 1;
    }
    uint64_t tr_rng = BENCH_SEED + 99ULL;
    for (size_t i = 0; i < (size_t)TRAFFIC_POOL_SIZE * 5u; i++) {
        traffic_u8[i] = (uint8_t)(sm64_next(&tr_rng) & 0xFFu);
    }

    /* Runtime lock-freedom check on concrete atomic objects */
    int runtime_all_lock_free =
        atomic_is_lock_free(&caches->cache2_allow.slots[0].seq_ver) &&
        atomic_is_lock_free(&caches->cache2_allow.slots[0].words[0]) &&
        atomic_is_lock_free(&caches->cache2_allow.ref_bits[0]) &&
        atomic_is_lock_free(&caches->cache2_allow.uses_rem[0]) &&
        atomic_is_lock_free(&caches->triple_bufs[0].ready_idx) &&
        atomic_is_lock_free(&caches->stage2_in_flight) &&
        atomic_is_lock_free(&l3_attn->kv_cache[0].ready_idx) &&
        atomic_is_lock_free(&l3_attn->suspect_masked[0]);

    /* 3. Prefault all fixture & sample buffers (strictly single-threaded) + optional mlockall */
    long page_sz_l = sysconf(_SC_PAGESIZE);
    size_t page_sz = (page_sz_l > 0) ? (size_t)page_sz_l : 4096u;
    PrefaultTracker pf;
    memset(&pf, 0, sizeof(pf));

    /* Sample & traffic buffers */
    prefault_rw(&pf, per_call_buf, (size_t)cfg.n_samples * sizeof(double), page_sz);
    prefault_rw(&pf, per_call_buf_a, (size_t)cfg.n_samples * sizeof(double), page_sz);
    prefault_rw(&pf, per_call_buf_b, (size_t)cfg.n_samples * sizeof(double), page_sz);
    prefault_rw(&pf, batch_buf, (size_t)cfg.batches * sizeof(double), page_sz);
    prefault_rw(&pf, traffic_u8, (size_t)TRAFFIC_POOL_SIZE * 5u, page_sz);

    /* Level 0 models */
    prefault_rw(&pf, l0_s512, sizeof(QuantIForestModel), page_sz);
    prefault_rw(&pf, l0_s512->tree_offsets, (size_t)l0_s512->n_trees * sizeof(uint32_t), page_sz);
    prefault_rw(&pf, l0_s512->nodes, (size_t)l0_s512->total_nodes * sizeof(QuantIFNode), page_sz);
    prefault_rw(&pf, l0_s16384, sizeof(QuantIForestModel), page_sz);
    prefault_rw(&pf, l0_s16384->tree_offsets, (size_t)l0_s16384->n_trees * sizeof(uint32_t), page_sz);
    prefault_rw(&pf, l0_s16384->nodes, (size_t)l0_s16384->total_nodes * sizeof(QuantIFNode), page_sz);

    /* C11 caches, temporal state & rings */
    prefault_ro(&pf, caches, sizeof(IpsC11State), page_sz);
    prefault_cache_table(&pf, &caches->cache2_allow, page_sz);
    prefault_cache_table(&pf, &caches->cache2_block_prefix, page_sz);
    prefault_cache_table(&pf, &caches->cache2_block_full, page_sz);
    prefault_cache_table(&pf, &caches->cache1_quarantine, page_sz);
    prefault_rw(&pf, caches->authoritative_state, (size_t)caches->max_id_slots * sizeof(CanIdTemporalState), page_sz);
    prefault_ro(&pf, caches->triple_bufs, (size_t)caches->max_id_slots * sizeof(CanIdTripleBuf), page_sz);
    prefault_spsc_ring(&pf, &caches->ring_t1_to_t2, page_sz);
    prefault_spsc_ring(&pf, &caches->ring_t2_to_t3, page_sz);
    prefault_spsc_ring(&pf, &caches->ring_t3_to_t2, page_sz);

    /* Level 1 & Level 2 */
    prefault_rw(&pf, l1, sizeof(Level1Engine), page_sz);
    prefault_rw(&pf, l2, sizeof(Level2Engine), page_sz);
    prefault_rw(&pf, l2->histories, (size_t)IPS_MAX_CAN_ID_SLOTS * sizeof(L2IdHistory), page_sz);
    prefault_rw(&pf, l2->cal_params, (size_t)IPS_MAX_CAN_ID_SLOTS * sizeof(L2IdCalParams), page_sz);
    if (l2->ar_i16) prefault_rw(&pf, l2->ar_i16, (size_t)IPS_MAX_CAN_ID_SLOTS * sizeof(L2ArI16Weights), page_sz);

    /* Level 3 (ATTN & LINEAR) */
    Level3Engine *l3_list[2] = { l3_attn, l3_linear };
    for (int li = 0; li < 2; li++) {
        Level3Engine *le = l3_list[li];
        prefault_ro(&pf, le, sizeof(Level3Engine), page_sz);
        prefault_ro(&pf, le->kv_cache, (size_t)IPS_MAX_CAN_ID_SLOTS * sizeof(PerIdKvTripleBuf), page_sz);
        prefault_ro(&pf, le->suspect_masked, (size_t)IPS_MAX_CAN_ID_SLOTS * sizeof(_Atomic uint8_t), page_sz);
        prefault_rw(&pf, le->t1_local_suspect_until_ns, (size_t)IPS_MAX_CAN_ID_SLOTS * sizeof(uint64_t), page_sz);
        prefault_rw(&pf, le->last_committed_seq, (size_t)IPS_MAX_CAN_ID_SLOTS * sizeof(uint64_t), page_sz);
        prefault_rw(&pf, le->slot_stats, (size_t)IPS_MAX_CAN_ID_SLOTS * sizeof(L3SlotStats), page_sz);
        prefault_rw(&pf, le->cal_params, (size_t)IPS_MAX_CAN_ID_SLOTS * sizeof(L3IdCalParams), page_sz);
        prefault_rw(&pf, le->l3_slot_map, (size_t)IPS_MAX_CAN_ID_SLOTS * sizeof(int16_t), page_sz);
        if (le->attn_weights) prefault_rw(&pf, le->attn_weights, (size_t)le->max_calibrated * sizeof(L3AttnIdWeights), page_sz);
        if (le->linear_weights) prefault_rw(&pf, le->linear_weights, (size_t)le->max_calibrated * sizeof(L3LinearIdWeights), page_sz);
    }

    int mlock_active = 0;
    if (cfg.mlock_req) {
        if (mlockall(MCL_CURRENT | MCL_FUTURE) == 0) mlock_active = 1;
    }

    struct rusage ru_before, ru_after;
    getrusage(RUSAGE_SELF, &ru_before);

    volatile uint64_t sink = 0ULL;
    int all_gates_passed = 1;

    /* ========================================================================
     * 1. timer_overhead
     * ======================================================================== */
    for (int i = 0; i < cfg.warmup; i++) {
        uint64_t t0 = now_monotonic_raw_ns();
        uint64_t t1 = now_monotonic_raw_ns();
        sink ^= (t1 - t0);
    }
    for (int i = 0; i < cfg.n_samples; i++) {
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
        sink ^= (t1 - t0);
    }
    LatencyStats timer_stats = compute_stats(per_call_buf, (size_t)cfg.n_samples);

    /* ========================================================================
     * 2. integrity_2t (outside timing)
     * ======================================================================== */
    uint64_t integ_temp_errs = 0, integ_kv_errs = 0, integ_kv_upd = 0;
    SubwindowProgress integ_sw;
    int integ_distinct = 0, integ_t1_cpu = -1, integ_t2_cpu = -1;
    run_integrity_2t(
        cfg.integrity_iters, core_t1, core_t2,
        &integ_temp_errs, &integ_kv_errs, &integ_kv_upd,
        &integ_sw,
        &integ_distinct, &integ_t1_cpu, &integ_t2_cpu
    );
    int integrity_ok = (integ_temp_errs == 0ULL &&
                        integ_kv_errs == 0ULL &&
                        integ_kv_upd > 0ULL &&
                        integ_sw.commits_total > 0ULL &&
                        integ_sw.with_progress == integ_sw.total &&
                        integ_sw.commits_min > 0ULL &&
                        (!require_distinct || integ_distinct));

    /* ========================================================================
     * 3..13. Microkernels (per_call_ns + batch_amortized_ns)
     * ======================================================================== */
    /* 3. k_l0_s512 */
    uint64_t l0_s512_depth_q8_acc = 0ULL;
    uint64_t l0_s512_calls = 0ULL;
    for (int i = 0; i < cfg.warmup; i++) {
        sink += quant_iforest_depth_sum_q8_one(l0_s512, traffic_u8 + (size_t)(i % TRAFFIC_POOL_SIZE) * 5u);
    }
    for (int i = 0; i < cfg.n_samples; i++) {
        const uint8_t *x = traffic_u8 + (size_t)(i % TRAFFIC_POOL_SIZE) * 5u;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        uint32_t d = quant_iforest_depth_sum_q8_one(l0_s512, x);
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
        l0_s512_depth_q8_acc += d;
        l0_s512_calls++;
        sink ^= d;
    }
    for (int b = 0; b < cfg.batches; b++) {
        uint64_t b_acc = 0ULL;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        for (int k = 0; k < cfg.batch_size; k++) {
            const uint8_t *x = traffic_u8 + (size_t)((b * cfg.batch_size + k) % TRAFFIC_POOL_SIZE) * 5u;
            uint32_t d = quant_iforest_depth_sum_q8_one(l0_s512, x);
            b_acc += d;
            sink ^= d;
        }
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        batch_buf[b] = (double)(t1 - t0) / (double)cfg.batch_size;
        l0_s512_depth_q8_acc += b_acc;
        l0_s512_calls += (uint64_t)cfg.batch_size;
    }
    double l0_s512_avg_depth = (double)l0_s512_depth_q8_acc / (256.0 * (double)l0_s512->n_trees * (double)l0_s512_calls);
    int gate_k_l0_s512 = (fabs(l0_s512_avg_depth - 7.0) < 1e-9);
    all_gates_passed &= gate_k_l0_s512;
    LatencyStats s_k_l0_s512 = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    LatencyStats b_k_l0_s512 = compute_stats(batch_buf, (size_t)cfg.batches);

    /* 4. k_l0_s16384 */
    uint64_t l0_s16384_depth_q8_acc = 0ULL;
    uint64_t l0_s16384_calls = 0ULL;
    for (int i = 0; i < cfg.warmup; i++) {
        sink += quant_iforest_depth_sum_q8_one(l0_s16384, traffic_u8 + (size_t)(i % TRAFFIC_POOL_SIZE) * 5u);
    }
    for (int i = 0; i < cfg.n_samples; i++) {
        const uint8_t *x = traffic_u8 + (size_t)(i % TRAFFIC_POOL_SIZE) * 5u;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        uint32_t d = quant_iforest_depth_sum_q8_one(l0_s16384, x);
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
        l0_s16384_depth_q8_acc += d;
        l0_s16384_calls++;
        sink ^= d;
    }
    for (int b = 0; b < cfg.batches; b++) {
        uint64_t b_acc = 0ULL;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        for (int k = 0; k < cfg.batch_size; k++) {
            const uint8_t *x = traffic_u8 + (size_t)((b * cfg.batch_size + k) % TRAFFIC_POOL_SIZE) * 5u;
            uint32_t d = quant_iforest_depth_sum_q8_one(l0_s16384, x);
            b_acc += d;
            sink ^= d;
        }
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        batch_buf[b] = (double)(t1 - t0) / (double)cfg.batch_size;
        l0_s16384_depth_q8_acc += b_acc;
        l0_s16384_calls += (uint64_t)cfg.batch_size;
    }
    double l0_s16384_avg_depth = (double)l0_s16384_depth_q8_acc / (256.0 * (double)l0_s16384->n_trees * (double)l0_s16384_calls);
    int gate_k_l0_s16384 = (fabs(l0_s16384_avg_depth - 10.0) < 1e-9);
    all_gates_passed &= gate_k_l0_s16384;
    LatencyStats s_k_l0_s16384 = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    LatencyStats b_k_l0_s16384 = compute_stats(batch_buf, (size_t)cfg.batches);

    /* 5. k_cache_allow */
    refresh_cache_quotas(caches, allow_pool, ALLOW_POOL_SIZE, bf_pool, BLOCK_FULL_POOL_SIZE, ++g_seq);
    uint64_t allow_hits_k = 0ULL, allow_calls_k = 0ULL;
    for (int i = 0; i < cfg.warmup; i++) {
        const CanKey8 *k = &allow_pool[i % ALLOW_POOL_SIZE];
        sink += ips_c11_lookup_allow(caches, k->can_id, k->d8, BENCH_NOW_NS).hit;
        if ((i + 1) % QUOTA_REFRESH_BLOCK == 0) {
            refresh_cache_quotas(caches, allow_pool, ALLOW_POOL_SIZE, bf_pool, BLOCK_FULL_POOL_SIZE, ++g_seq);
        }
    }
    refresh_cache_quotas(caches, allow_pool, ALLOW_POOL_SIZE, bf_pool, BLOCK_FULL_POOL_SIZE, ++g_seq);
    for (int i = 0; i < cfg.n_samples; i++) {
        if (i > 0 && (i % QUOTA_REFRESH_BLOCK) == 0) {
            refresh_cache_quotas(caches, allow_pool, ALLOW_POOL_SIZE, bf_pool, BLOCK_FULL_POOL_SIZE, ++g_seq);
        }
        const CanKey8 *k = &allow_pool[i % ALLOW_POOL_SIZE];
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        IpsLookupResult r = ips_c11_lookup_allow(caches, k->can_id, k->d8, BENCH_NOW_NS);
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
        allow_hits_k += r.hit;
        allow_calls_k++;
        sink ^= r.suffix_u24;
    }
    for (int b = 0; b < cfg.batches; b++) {
        refresh_cache_quotas(caches, allow_pool, ALLOW_POOL_SIZE, bf_pool, BLOCK_FULL_POOL_SIZE, ++g_seq);
        uint64_t bh = 0ULL;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        for (int k = 0; k < cfg.batch_size; k++) {
            const CanKey8 *ck = &allow_pool[k % ALLOW_POOL_SIZE];
            IpsLookupResult r = ips_c11_lookup_allow(caches, ck->can_id, ck->d8, BENCH_NOW_NS);
            bh += r.hit;
            sink ^= r.suffix_u24;
        }
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        batch_buf[b] = (double)(t1 - t0) / (double)cfg.batch_size;
        allow_hits_k += bh;
        allow_calls_k += (uint64_t)cfg.batch_size;
    }
    int gate_k_cache_allow = (allow_hits_k == allow_calls_k);
    all_gates_passed &= gate_k_cache_allow;
    LatencyStats s_k_cache_allow = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    LatencyStats b_k_cache_allow = compute_stats(batch_buf, (size_t)cfg.batches);

    /* 6. k_cache_block_full */
    refresh_cache_quotas(caches, allow_pool, ALLOW_POOL_SIZE, bf_pool, BLOCK_FULL_POOL_SIZE, ++g_seq);
    uint64_t bf_hits_k = 0ULL, bf_calls_k = 0ULL;
    for (int i = 0; i < cfg.warmup; i++) {
        const CanKey8 *k = &bf_pool[i % BLOCK_FULL_POOL_SIZE];
        sink += ips_c11_lookup_block_full(caches, k->can_id, k->d8, BENCH_NOW_NS).hit;
        if ((i + 1) % QUOTA_REFRESH_BLOCK == 0) {
            refresh_cache_quotas(caches, allow_pool, ALLOW_POOL_SIZE, bf_pool, BLOCK_FULL_POOL_SIZE, ++g_seq);
        }
    }
    refresh_cache_quotas(caches, allow_pool, ALLOW_POOL_SIZE, bf_pool, BLOCK_FULL_POOL_SIZE, ++g_seq);
    for (int i = 0; i < cfg.n_samples; i++) {
        if (i > 0 && (i % QUOTA_REFRESH_BLOCK) == 0) {
            refresh_cache_quotas(caches, allow_pool, ALLOW_POOL_SIZE, bf_pool, BLOCK_FULL_POOL_SIZE, ++g_seq);
        }
        const CanKey8 *k = &bf_pool[i % BLOCK_FULL_POOL_SIZE];
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        IpsLookupResult r = ips_c11_lookup_block_full(caches, k->can_id, k->d8, BENCH_NOW_NS);
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
        bf_hits_k += r.hit;
        bf_calls_k++;
        sink ^= r.uses_left;
    }
    for (int b = 0; b < cfg.batches; b++) {
        refresh_cache_quotas(caches, allow_pool, ALLOW_POOL_SIZE, bf_pool, BLOCK_FULL_POOL_SIZE, ++g_seq);
        uint64_t bh = 0ULL;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        for (int k = 0; k < cfg.batch_size; k++) {
            const CanKey8 *ck = &bf_pool[k % BLOCK_FULL_POOL_SIZE];
            IpsLookupResult r = ips_c11_lookup_block_full(caches, ck->can_id, ck->d8, BENCH_NOW_NS);
            bh += r.hit;
            sink ^= r.uses_left;
        }
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        batch_buf[b] = (double)(t1 - t0) / (double)cfg.batch_size;
        bf_hits_k += bh;
        bf_calls_k += (uint64_t)cfg.batch_size;
    }
    int gate_k_cache_bf = (bf_hits_k == bf_calls_k);
    all_gates_passed &= gate_k_cache_bf;
    LatencyStats s_k_cache_bf = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    LatencyStats b_k_cache_bf = compute_stats(batch_buf, (size_t)cfg.batches);

    /* 7. k_l1_a_b1 */
    uint64_t l1_warmed = 0ULL, l1_calls = 0ULL;
    for (int i = 0; i < cfg.warmup; i++) {
        uint16_t cid = (uint16_t)(0x100 + (i % L1_NUM_IDS));
        Level1PhaseAResult ra = level1_eval_phase_a(l1, caches, cid, BENCH_NOW_NS);
        Level1PhaseB1Result rb = level1_eval_phase_b1(l1, caches, ra.slot, ra.g_eff, traffic_u8);
        sink += rb.warmed_up;
    }
    for (int i = 0; i < cfg.n_samples; i++) {
        uint16_t cid = (uint16_t)(0x100 + (i % L1_NUM_IDS));
        const uint8_t *d5 = traffic_u8 + (size_t)(i % TRAFFIC_POOL_SIZE) * 5u;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        Level1PhaseAResult ra = level1_eval_phase_a(l1, caches, cid, BENCH_NOW_NS);
        Level1PhaseB1Result rb = level1_eval_phase_b1(l1, caches, ra.slot, ra.g_eff, d5);
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
        l1_warmed += rb.warmed_up;
        l1_calls++;
        sink ^= (uint64_t)(rb.l1_zone + ra.g_eff);
    }
    for (int b = 0; b < cfg.batches; b++) {
        uint64_t bw = 0ULL;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        for (int k = 0; k < cfg.batch_size; k++) {
            uint16_t cid = (uint16_t)(0x100 + (k % L1_NUM_IDS));
            const uint8_t *d5 = traffic_u8 + (size_t)((b * cfg.batch_size + k) % TRAFFIC_POOL_SIZE) * 5u;
            Level1PhaseAResult ra = level1_eval_phase_a(l1, caches, cid, BENCH_NOW_NS);
            Level1PhaseB1Result rb = level1_eval_phase_b1(l1, caches, ra.slot, ra.g_eff, d5);
            bw += rb.warmed_up;
            sink ^= (uint64_t)(rb.l1_zone + ra.g_eff);
        }
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        batch_buf[b] = (double)(t1 - t0) / (double)cfg.batch_size;
        l1_warmed += bw;
        l1_calls += (uint64_t)cfg.batch_size;
    }
    int gate_k_l1 = (l1_warmed == l1_calls);
    all_gates_passed &= gate_k_l1;
    LatencyStats s_k_l1 = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    LatencyStats b_k_l1 = compute_stats(batch_buf, (size_t)cfg.batches);

    /* 8. k_l2_b1_ar4_i16 */
    uint64_t l2_b1_ready = 0ULL, l2_b1_calls = 0ULL;
    for (int i = 0; i < cfg.warmup; i++) {
        Level2PhaseB1Result rb = level2_eval_phase_b1(l2, caches, (int16_t)(i % L2_NUM_TRAINED), 1u, traffic_u8);
        sink += rb.ready;
    }
    for (int i = 0; i < cfg.n_samples; i++) {
        int16_t slot = (int16_t)(i % L2_NUM_TRAINED);
        const uint8_t *d5 = traffic_u8 + (size_t)(i % TRAFFIC_POOL_SIZE) * 5u;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        Level2PhaseB1Result rb = level2_eval_phase_b1(l2, caches, slot, 1u, d5);
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
        l2_b1_ready += rb.ready;
        l2_b1_calls++;
        sink ^= (uint64_t)rb.l2_zone;
    }
    for (int b = 0; b < cfg.batches; b++) {
        uint64_t br = 0ULL;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        for (int k = 0; k < cfg.batch_size; k++) {
            int16_t slot = (int16_t)(k % L2_NUM_TRAINED);
            const uint8_t *d5 = traffic_u8 + (size_t)((b * cfg.batch_size + k) % TRAFFIC_POOL_SIZE) * 5u;
            Level2PhaseB1Result rb = level2_eval_phase_b1(l2, caches, slot, 1u, d5);
            br += rb.ready;
            sink ^= (uint64_t)rb.l2_zone;
        }
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        batch_buf[b] = (double)(t1 - t0) / (double)cfg.batch_size;
        l2_b1_ready += br;
        l2_b1_calls += (uint64_t)cfg.batch_size;
    }
    int gate_k_l2_b1 = (l2_b1_ready == l2_b1_calls);
    all_gates_passed &= gate_k_l2_b1;
    LatencyStats s_k_l2_b1 = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    LatencyStats b_k_l2_b1 = compute_stats(batch_buf, (size_t)cfg.batches);

    /* 9. k_l2_c_ar4_i16 */
    uint64_t l2_c_acc = 0ULL, l2_c_calls = 0ULL;
    for (int i = 0; i < cfg.warmup; i++) {
        g_seq++;
        uint32_t slot = (uint32_t)(i % L2_NUM_TRAINED);
        uint8_t pay[8] = {10u, 20u, 30u, 40u, 50u, 60u, 70u, (uint8_t)(i & 0xFFu)};
        sink += (uint64_t)level2_t2_commit_and_precompute(l2, caches, slot, g_seq, 1000000000ULL + g_seq * 1000ULL, pay);
    }
    for (int i = 0; i < cfg.n_samples; i++) {
        g_seq++;
        uint32_t slot = (uint32_t)(i % L2_NUM_TRAINED);
        uint64_t ts = 1000000000ULL + g_seq * 1000ULL;
        uint8_t pay[8] = {10u, 20u, 30u, 40u, 50u, 60u, 70u, (uint8_t)(i & 0xFFu)};
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        int ok = level2_t2_commit_and_precompute(l2, caches, slot, g_seq, ts, pay);
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
        l2_c_acc += (uint64_t)(ok ? 1 : 0);
        l2_c_calls++;
        sink ^= (uint64_t)ok;
    }
    for (int b = 0; b < cfg.batches; b++) {
        uint64_t ba = 0ULL;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        for (int k = 0; k < cfg.batch_size; k++) {
            g_seq++;
            uint32_t slot = (uint32_t)(k % L2_NUM_TRAINED);
            uint64_t ts = 1000000000ULL + g_seq * 1000ULL;
            uint8_t pay[8] = {10u, 20u, 30u, 40u, 50u, 60u, 70u, (uint8_t)(k & 0xFFu)};
            int ok = level2_t2_commit_and_precompute(l2, caches, slot, g_seq, ts, pay);
            ba += (uint64_t)(ok ? 1 : 0);
        }
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        batch_buf[b] = (double)(t1 - t0) / (double)cfg.batch_size;
        l2_c_acc += ba;
        l2_c_calls += (uint64_t)cfg.batch_size;
    }
    int gate_k_l2_c = (l2_c_acc == l2_c_calls);
    all_gates_passed &= gate_k_l2_c;
    LatencyStats s_k_l2_c = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    LatencyStats b_k_l2_c = compute_stats(batch_buf, (size_t)cfg.batches);

    /* 10. k_l3_a_attn_k16 */
    uint64_t l3a_avail = 0ULL, l3a_calls = 0ULL;
    uint8_t l3a_vp_min = 255u;
    for (int i = 0; i < cfg.warmup; i++) {
        L3PhaseAResult ra = level3_eval_phase_a(l3_attn, i % L3_NUM_CALIBRATED, BENCH_READER_SEQ_CEIL, BENCH_READER_TS_CEIL);
        sink += ra.l3_available;
    }
    for (int i = 0; i < cfg.n_samples; i++) {
        int32_t slot = i % L3_NUM_CALIBRATED;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        L3PhaseAResult ra = level3_eval_phase_a(l3_attn, slot, BENCH_READER_SEQ_CEIL, BENCH_READER_TS_CEIL);
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
        l3a_avail += ra.l3_available;
        if (ra.valid_partners_count < l3a_vp_min) l3a_vp_min = ra.valid_partners_count;
        l3a_calls++;
        sink ^= (uint64_t)(ra.valid_partners_count + (uint8_t)(ra.pred_l3[0] * 10.0f));
    }
    for (int b = 0; b < cfg.batches; b++) {
        uint64_t ba = 0ULL;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        for (int k = 0; k < cfg.batch_size; k++) {
            L3PhaseAResult ra = level3_eval_phase_a(l3_attn, k % L3_NUM_CALIBRATED, BENCH_READER_SEQ_CEIL, BENCH_READER_TS_CEIL);
            ba += ra.l3_available;
            if (ra.valid_partners_count < l3a_vp_min) l3a_vp_min = ra.valid_partners_count;
            sink ^= (uint64_t)ra.valid_partners_count;
        }
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        batch_buf[b] = (double)(t1 - t0) / (double)cfg.batch_size;
        l3a_avail += ba;
        l3a_calls += (uint64_t)cfg.batch_size;
    }
    int gate_k_l3_a_attn = (l3a_avail == l3a_calls && l3a_vp_min == L3_NUM_PARTNERS);
    all_gates_passed &= gate_k_l3_a_attn;
    LatencyStats s_k_l3_a_attn = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    LatencyStats b_k_l3_a_attn = compute_stats(batch_buf, (size_t)cfg.batches);

    /* 11. k_l3_a_linear_k16 */
    uint64_t l3lin_avail = 0ULL, l3lin_calls = 0ULL;
    uint8_t l3lin_vp_min = 255u;
    for (int i = 0; i < cfg.warmup; i++) {
        L3PhaseAResult ra = level3_eval_phase_a(l3_linear, i % L3_NUM_CALIBRATED, BENCH_READER_SEQ_CEIL, BENCH_READER_TS_CEIL);
        sink += ra.l3_available;
    }
    for (int i = 0; i < cfg.n_samples; i++) {
        int32_t slot = i % L3_NUM_CALIBRATED;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        L3PhaseAResult ra = level3_eval_phase_a(l3_linear, slot, BENCH_READER_SEQ_CEIL, BENCH_READER_TS_CEIL);
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
        l3lin_avail += ra.l3_available;
        if (ra.valid_partners_count < l3lin_vp_min) l3lin_vp_min = ra.valid_partners_count;
        l3lin_calls++;
        sink ^= (uint64_t)ra.valid_partners_count;
    }
    for (int b = 0; b < cfg.batches; b++) {
        uint64_t ba = 0ULL;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        for (int k = 0; k < cfg.batch_size; k++) {
            L3PhaseAResult ra = level3_eval_phase_a(l3_linear, k % L3_NUM_CALIBRATED, BENCH_READER_SEQ_CEIL, BENCH_READER_TS_CEIL);
            ba += ra.l3_available;
            if (ra.valid_partners_count < l3lin_vp_min) l3lin_vp_min = ra.valid_partners_count;
            sink ^= (uint64_t)ra.valid_partners_count;
        }
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        batch_buf[b] = (double)(t1 - t0) / (double)cfg.batch_size;
        l3lin_avail += ba;
        l3lin_calls += (uint64_t)cfg.batch_size;
    }
    int gate_k_l3_a_lin = (l3lin_avail == l3lin_calls && l3lin_vp_min == L3_NUM_PARTNERS);
    all_gates_passed &= gate_k_l3_a_lin;
    LatencyStats s_k_l3_a_lin = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    LatencyStats b_k_l3_a_lin = compute_stats(batch_buf, (size_t)cfg.batches);

    /* 12. k_l3_b1_attn (pre-computed L3PhaseAResult outside timed region) */
    L3PhaseAResult pre_l3_a[L3_NUM_CALIBRATED];
    for (int s = 0; s < L3_NUM_CALIBRATED; s++) {
        pre_l3_a[s] = level3_eval_phase_a(l3_attn, s, BENCH_READER_SEQ_CEIL, BENCH_READER_TS_CEIL);
    }
    uint64_t l3b1_avail = 0ULL, l3b1_calls = 0ULL;
    for (int i = 0; i < cfg.warmup; i++) {
        int32_t s = i % L3_NUM_CALIBRATED;
        L3PhaseB1Result rb = level3_eval_phase_b1(l3_attn, s, (uint16_t)(0x100 + s), BENCH_READER_SEQ_CEIL, traffic_u8, &pre_l3_a[s]);
        sink += rb.l3_available;
    }
    for (int i = 0; i < cfg.n_samples; i++) {
        int32_t s = i % L3_NUM_CALIBRATED;
        const uint8_t *d5 = traffic_u8 + (size_t)(i % TRAFFIC_POOL_SIZE) * 5u;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        L3PhaseB1Result rb = level3_eval_phase_b1(l3_attn, s, (uint16_t)(0x100 + s), BENCH_READER_SEQ_CEIL, d5, &pre_l3_a[s]);
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
        l3b1_avail += rb.l3_available;
        l3b1_calls++;
        sink ^= (uint64_t)rb.l3_zone;
    }
    for (int b = 0; b < cfg.batches; b++) {
        uint64_t ba = 0ULL;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        for (int k = 0; k < cfg.batch_size; k++) {
            int32_t s = k % L3_NUM_CALIBRATED;
            const uint8_t *d5 = traffic_u8 + (size_t)((b * cfg.batch_size + k) % TRAFFIC_POOL_SIZE) * 5u;
            L3PhaseB1Result rb = level3_eval_phase_b1(l3_attn, s, (uint16_t)(0x100 + s), BENCH_READER_SEQ_CEIL, d5, &pre_l3_a[s]);
            ba += rb.l3_available;
            sink ^= (uint64_t)rb.l3_zone;
        }
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        batch_buf[b] = (double)(t1 - t0) / (double)cfg.batch_size;
        l3b1_avail += ba;
        l3b1_calls += (uint64_t)cfg.batch_size;
    }
    int gate_k_l3_b1 = (l3b1_avail == l3b1_calls);
    all_gates_passed &= gate_k_l3_b1;
    LatencyStats s_k_l3_b1 = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    LatencyStats b_k_l3_b1 = compute_stats(batch_buf, (size_t)cfg.batches);

    /* 13. k_l3_c_attn */
    uint64_t l3c_acc = 0ULL, l3c_calls = 0ULL;
    for (int i = 0; i < cfg.warmup; i++) {
        g_seq++;
        uint8_t pay[8] = {10u, 20u, 30u, 40u, 50u, 60u, 70u, (uint8_t)(i & 0xFFu)};
        sink += (uint64_t)level3_t2_commit_kv(l3_attn, i % L1_NUM_IDS, g_seq, 1000000000ULL + g_seq * 1000ULL, pay, 1u);
    }
    for (int i = 0; i < cfg.n_samples; i++) {
        g_seq++;
        int32_t slot = i % L1_NUM_IDS;
        uint64_t ts = 1000000000ULL + g_seq * 1000ULL;
        uint8_t pay[8] = {10u, 20u, 30u, 40u, 50u, 60u, 70u, (uint8_t)(i & 0xFFu)};
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        int ok = level3_t2_commit_kv(l3_attn, slot, g_seq, ts, pay, 1u);
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
        l3c_acc += (uint64_t)(ok ? 1 : 0);
        l3c_calls++;
        sink ^= (uint64_t)ok;
    }
    for (int b = 0; b < cfg.batches; b++) {
        uint64_t ba = 0ULL;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        for (int k = 0; k < cfg.batch_size; k++) {
            g_seq++;
            int32_t slot = k % L1_NUM_IDS;
            uint64_t ts = 1000000000ULL + g_seq * 1000ULL;
            uint8_t pay[8] = {10u, 20u, 30u, 40u, 50u, 60u, 70u, (uint8_t)(k & 0xFFu)};
            int ok = level3_t2_commit_kv(l3_attn, slot, g_seq, ts, pay, 1u);
            ba += (uint64_t)(ok ? 1 : 0);
        }
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        batch_buf[b] = (double)(t1 - t0) / (double)cfg.batch_size;
        l3c_acc += ba;
        l3c_calls += (uint64_t)cfg.batch_size;
    }
    int gate_k_l3_c = (l3c_acc == l3c_calls);
    all_gates_passed &= gate_k_l3_c;
    LatencyStats s_k_l3_c = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    LatencyStats b_k_l3_c = compute_stats(batch_buf, (size_t)cfg.batches);

    /* ========================================================================
     * 14..18. Composite Critical-Path Sequences (Isolated Reader)
     * ======================================================================== */
    /* 14. path_phase_a */
    uint64_t p_pa_avail = 0ULL;
    uint8_t p_pa_vp_min = 255u;
    for (int i = 0; i < cfg.warmup; i++) {
        int32_t s = i % L3_NUM_CALIBRATED;
        Level1PhaseAResult r1 = level1_eval_phase_a(l1, caches, (uint16_t)(0x100 + s), BENCH_READER_TS_CEIL);
        L3PhaseAResult r3 = level3_eval_phase_a(l3_attn, s, BENCH_READER_SEQ_CEIL, BENCH_READER_TS_CEIL);
        sink += (uint64_t)(r1.slot + r3.l3_available);
    }
    for (int i = 0; i < cfg.n_samples; i++) {
        int32_t s = i % L3_NUM_CALIBRATED;
        uint16_t cid = (uint16_t)(0x100 + s);
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        Level1PhaseAResult r1 = level1_eval_phase_a(l1, caches, cid, BENCH_READER_TS_CEIL);
        L3PhaseAResult r3 = level3_eval_phase_a(l3_attn, s, BENCH_READER_SEQ_CEIL, BENCH_READER_TS_CEIL);
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
        p_pa_avail += r3.l3_available;
        if (r3.valid_partners_count < p_pa_vp_min) p_pa_vp_min = r3.valid_partners_count;
        sink ^= (uint64_t)(r1.g_eff + r3.valid_partners_count);
    }
    int gate_path_phase_a = (p_pa_avail == (uint64_t)cfg.n_samples && p_pa_vp_min == L3_NUM_PARTNERS);
    all_gates_passed &= gate_path_phase_a;
    LatencyStats s_path_pa = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    EnvelopeMisses m_path_pa = count_misses(per_call_buf, (size_t)cfg.n_samples,
        ENV_WIRE_PHASE_A_NS, ENV_HW0_PHASE_A_NS, ENV_HW2_PHASE_A_NS, ENV_HW10_PHASE_A_NS);

    /* Precompute Level1PhaseAResult + L3PhaseAResult outside timed region for D4 paths */
    Level1PhaseAResult pre_l1_a[L3_NUM_CALIBRATED];
    for (int s = 0; s < L3_NUM_CALIBRATED; s++) {
        pre_l1_a[s] = level1_eval_phase_a(l1, caches, (uint16_t)(0x100 + s), BENCH_READER_TS_CEIL);
        pre_l3_a[s] = level3_eval_phase_a(l3_attn, s, BENCH_READER_SEQ_CEIL, BENCH_READER_TS_CEIL);
    }

    /* 15. path_d4_fast_hit */
    refresh_cache_quotas(caches, allow_pool, ALLOW_POOL_SIZE, bf_pool, BLOCK_FULL_POOL_SIZE, ++g_seq);
    uint64_t d4_fh_allow = 0ULL, d4_fh_l2 = 0ULL, d4_fh_l3 = 0ULL;
    for (int i = 0; i < cfg.n_samples; i++) {
        if (i > 0 && (i % QUOTA_REFRESH_BLOCK) == 0) {
            refresh_cache_quotas(caches, allow_pool, ALLOW_POOL_SIZE, bf_pool, BLOCK_FULL_POOL_SIZE, ++g_seq);
        }
        const CanKey8 *k = &allow_pool[i % ALLOW_POOL_SIZE];
        int32_t slot = (int32_t)(k->can_id - 0x100u);
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        IpsLookupResult r_bp = ips_c11_lookup_block_prefix(caches, k->can_id, k->d8, BENCH_NOW_NS);
        int lq = ips_c11_t1_quarantine_check(caches, k->can_id, k->d8, BENCH_NOW_NS);
        IpsLookupResult r_q = ips_c11_lookup_quarantine(caches, k->can_id, k->d8, BENCH_NOW_NS);
        Level2PhaseB1Result rb2 = level2_eval_phase_b1(l2, caches, (int16_t)slot, pre_l1_a[slot].g_eff, k->d8);
        L3PhaseB1Result rb3 = level3_eval_phase_b1(l3_attn, slot, k->can_id, BENCH_READER_SEQ_CEIL, k->d8, &pre_l3_a[slot]);
        IpsLookupResult r_al = ips_c11_lookup_allow(caches, k->can_id, k->d8, BENCH_NOW_NS);
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
        if (!r_bp.hit && !r_bp.contended && !lq && !r_q.hit) {
            d4_fh_l2 += rb2.ready;
            d4_fh_l3 += rb3.l3_available;
            d4_fh_allow += r_al.hit;
        }
        sink ^= (uint64_t)(r_al.suffix_u24 + rb2.ready + rb3.l3_available);
    }
    int gate_path_d4_fh = (d4_fh_allow == (uint64_t)cfg.n_samples &&
                           d4_fh_l2 == (uint64_t)cfg.n_samples &&
                           d4_fh_l3 == (uint64_t)cfg.n_samples);
    all_gates_passed &= gate_path_d4_fh;
    LatencyStats s_path_d4_fh = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    EnvelopeMisses m_path_d4_fh = count_misses(per_call_buf, (size_t)cfg.n_samples,
        ENV_WIRE_D4_NS, ENV_HW0_D4_NS, ENV_HW2_D4_NS, ENV_HW10_D4_NS);

    /* 16. path_d4_miss_s512 */
    uint64_t d4_m512_allow = 0ULL, d4_m512_l2 = 0ULL, d4_m512_l3 = 0ULL;
    for (int i = 0; i < cfg.n_samples; i++) {
        const uint8_t *x = traffic_u8 + (size_t)(i % TRAFFIC_POOL_SIZE) * 5u;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        IpsLookupResult r_bp = ips_c11_lookup_block_prefix(caches, k_miss_d4.can_id, k_miss_d4.d8, BENCH_NOW_NS);
        int lq = ips_c11_t1_quarantine_check(caches, k_miss_d4.can_id, k_miss_d4.d8, BENCH_NOW_NS);
        IpsLookupResult r_q = ips_c11_lookup_quarantine(caches, k_miss_d4.can_id, k_miss_d4.d8, BENCH_NOW_NS);
        Level2PhaseB1Result rb2 = level2_eval_phase_b1(l2, caches, 0, pre_l1_a[0].g_eff, k_miss_d4.d8);
        L3PhaseB1Result rb3 = level3_eval_phase_b1(l3_attn, 0, k_miss_d4.can_id, BENCH_READER_SEQ_CEIL, k_miss_d4.d8, &pre_l3_a[0]);
        IpsLookupResult r_al = ips_c11_lookup_allow(caches, k_miss_d4.can_id, k_miss_d4.d8, BENCH_NOW_NS);
        uint32_t d = 0u;
        if (!r_al.hit) {
            d = quant_iforest_depth_sum_q8_one(l0_s512, x);
        }
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
        if (!r_bp.hit && !r_bp.contended && !lq && !r_q.hit) {
            d4_m512_l2 += rb2.ready;
            d4_m512_l3 += rb3.l3_available;
            d4_m512_allow += r_al.hit;
        }
        sink ^= d;
    }
    int gate_path_d4_m512 = (d4_m512_allow == 0ULL &&
                              d4_m512_l2 == (uint64_t)cfg.n_samples &&
                              d4_m512_l3 == (uint64_t)cfg.n_samples);
    all_gates_passed &= gate_path_d4_m512;
    LatencyStats s_path_d4_m512 = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    EnvelopeMisses m_path_d4_m512 = count_misses(per_call_buf, (size_t)cfg.n_samples,
        ENV_WIRE_D4_NS, ENV_HW0_D4_NS, ENV_HW2_D4_NS, ENV_HW10_D4_NS);

    /* 17. path_d4_miss_s16384 */
    uint64_t d4_m16k_allow = 0ULL, d4_m16k_l2 = 0ULL, d4_m16k_l3 = 0ULL;
    for (int i = 0; i < cfg.n_samples; i++) {
        const uint8_t *x = traffic_u8 + (size_t)(i % TRAFFIC_POOL_SIZE) * 5u;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        IpsLookupResult r_bp = ips_c11_lookup_block_prefix(caches, k_miss_d4.can_id, k_miss_d4.d8, BENCH_NOW_NS);
        int lq = ips_c11_t1_quarantine_check(caches, k_miss_d4.can_id, k_miss_d4.d8, BENCH_NOW_NS);
        IpsLookupResult r_q = ips_c11_lookup_quarantine(caches, k_miss_d4.can_id, k_miss_d4.d8, BENCH_NOW_NS);
        Level2PhaseB1Result rb2 = level2_eval_phase_b1(l2, caches, 0, pre_l1_a[0].g_eff, k_miss_d4.d8);
        L3PhaseB1Result rb3 = level3_eval_phase_b1(l3_attn, 0, k_miss_d4.can_id, BENCH_READER_SEQ_CEIL, k_miss_d4.d8, &pre_l3_a[0]);
        IpsLookupResult r_al = ips_c11_lookup_allow(caches, k_miss_d4.can_id, k_miss_d4.d8, BENCH_NOW_NS);
        uint32_t d = 0u;
        if (!r_al.hit) {
            d = quant_iforest_depth_sum_q8_one(l0_s16384, x);
        }
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
        if (!r_bp.hit && !r_bp.contended && !lq && !r_q.hit) {
            d4_m16k_l2 += rb2.ready;
            d4_m16k_l3 += rb3.l3_available;
            d4_m16k_allow += r_al.hit;
        }
        sink ^= d;
    }
    int gate_path_d4_m16k = (d4_m16k_allow == 0ULL &&
                              d4_m16k_l2 == (uint64_t)cfg.n_samples &&
                              d4_m16k_l3 == (uint64_t)cfg.n_samples);
    all_gates_passed &= gate_path_d4_m16k;
    LatencyStats s_path_d4_m16k = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    EnvelopeMisses m_path_d4_m16k = count_misses(per_call_buf, (size_t)cfg.n_samples,
        ENV_WIRE_D4_NS, ENV_HW0_D4_NS, ENV_HW2_D4_NS, ENV_HW10_D4_NS);

    /* 18. path_d7_audit */
    uint32_t miss_d7_suf = ips_pack_suffix24(k_miss_d7.d8 + 5);
    uint64_t d7_bf_hits = 0ULL, d7_audits = 0ULL, d7_divs = 0ULL;
    uint64_t d7_expected_divs = 0ULL;
    for (int i = 0; i < cfg.n_samples; i++) {
        uint32_t expected_suf = (i % 20 == 0) ? (miss_d7_suf ^ 0x1u) : miss_d7_suf;
        if (i % 20 == 0) d7_expected_divs++;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        IpsLookupResult r_bf = ips_c11_lookup_block_full(caches, k_miss_d7.can_id, k_miss_d7.d8, BENCH_NOW_NS);
        if (!r_bf.hit && !r_bf.contended) {
            uint32_t rx_suf = ips_pack_suffix24(k_miss_d7.d8 + 5);
            if (rx_suf != expected_suf) {
                ips_c11_t1_quarantine_add(caches, k_miss_d7.can_id, k_miss_d7.d8, BENCH_NOW_NS + 5000000ULL);
                d7_divs++;
            }
            d7_audits++;
            sink ^= rx_suf;
        } else if (r_bf.hit) {
            d7_bf_hits++;
        }
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
    }
    ips_c11_t1_quarantine_clear_key(caches, k_miss_d7.can_id, k_miss_d7.d8);
    int gate_path_d7_audit = (d7_bf_hits == 0ULL &&
                              d7_audits == (uint64_t)cfg.n_samples &&
                              d7_divs == d7_expected_divs);
    all_gates_passed &= gate_path_d7_audit;
    LatencyStats s_path_d7_audit = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    EnvelopeMisses m_path_d7_audit = count_misses(per_call_buf, (size_t)cfg.n_samples,
        ENV_WIRE_D7_NS, ENV_HW0_D7_NS, ENV_HW2_D7_NS, ENV_HW10_D7_NS);

    /* ========================================================================
     * 19..22. Contended 2-Thread Composite Paths
     * ======================================================================== */

    /* 19. contended_phase_a */
    ContendedCtx c_pa;
    memset(&c_pa, 0, sizeof(c_pa));
    c_pa.mode = CONT_MODE_PHASE_A;
    c_pa.core_t2 = core_t2;
    c_pa.caches = caches;
    c_pa.l2 = l2;
    c_pa.l3 = l3_attn;
    c_pa.seq_start = g_seq;
    c_pa.t2_cpu_observed = -1;
    CHECK_PTHREAD(pthread_barrier_init(&c_pa.barrier, NULL, 2));
    atomic_init(&c_pa.stop_flag, 0);
    atomic_init(&c_pa.writer_commits, 0ULL);

    pthread_t th_pa;
    CHECK_PTHREAD(pthread_create(&th_pa, NULL, contended_writer_thread, &c_pa));
    CHECK_BARRIER_WAIT(&c_pa.barrier);

    for (int i = 0; i < cfg.warmup; i++) {
        int32_t s = i % L3_NUM_CALIBRATED;
        Level1PhaseAResult r1 = level1_eval_phase_a(l1, caches, (uint16_t)(0x100 + s), BENCH_READER_TS_CEIL);
        L3PhaseAResult r3 = level3_eval_phase_a(l3_attn, s, BENCH_READER_SEQ_CEIL, BENCH_READER_TS_CEIL);
        sink += (uint64_t)(r1.slot + r3.l3_available);
    }
    while (atomic_load_explicit(&c_pa.writer_commits, memory_order_acquire) == 0ULL) {
        sched_yield();
    }
    uint64_t cpa_seq0 = l3_attn->kv_cache[16].buf[l3_attn->kv_cache[16].read_idx].frame_seq;
    SubwindowProgress cpa_sw;
    int cpa_sw_idx = 0, cpa_sw_next = 0;
    sw_init(&cpa_sw, cfg.n_samples, &cpa_sw_idx, &cpa_sw_next);
    uint64_t cpa_c0 = atomic_load_explicit(&c_pa.writer_commits, memory_order_acquire);
    uint64_t cpa_sw_prev = cpa_c0;
    uint64_t cpa_avail = 0ULL;
    uint8_t cpa_vp_min = 255u;
    for (int i = 0; i < cfg.n_samples; i++) {
        int32_t s = i % L3_NUM_CALIBRATED;
        uint16_t cid = (uint16_t)(0x100 + s);
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        Level1PhaseAResult r1 = level1_eval_phase_a(l1, caches, cid, BENCH_READER_TS_CEIL);
        L3PhaseAResult r3 = level3_eval_phase_a(l3_attn, s, BENCH_READER_SEQ_CEIL, BENCH_READER_TS_CEIL);
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        per_call_buf[i] = (double)(t1 - t0);
        cpa_avail += r3.l3_available;
        if (r3.valid_partners_count < cpa_vp_min) cpa_vp_min = r3.valid_partners_count;
        sink ^= (uint64_t)(r1.g_eff + r3.valid_partners_count);
        if (i + 1 == cpa_sw_next) {
            sw_record_tick(&cpa_sw, i + 1, cfg.n_samples, &cpa_sw_idx, &cpa_sw_next, &cpa_sw_prev, &c_pa.writer_commits);
        }
    }
    uint64_t cpa_c1 = atomic_load_explicit(&c_pa.writer_commits, memory_order_acquire);
    sw_finalize(&cpa_sw, cpa_c1 - cpa_c0);
    uint64_t cpa_seq1 = l3_attn->kv_cache[16].buf[l3_attn->kv_cache[16].read_idx].frame_seq;
    atomic_store_explicit(&c_pa.stop_flag, 1, memory_order_release);
    CHECK_PTHREAD(pthread_join(th_pa, NULL));
    CHECK_PTHREAD(pthread_barrier_destroy(&c_pa.barrier));
    g_seq = c_pa.seq_end;

    uint64_t cpa_upd_obs = (cpa_seq1 > cpa_seq0) ? (cpa_seq1 - cpa_seq0) : 0ULL;
    int cpa_distinct = (t1_cpu_observed >= 0 && c_pa.t2_cpu_observed >= 0 && t1_cpu_observed != c_pa.t2_cpu_observed);
    int gate_cpa = ((!require_distinct || cpa_distinct) &&
                    cpa_avail == (uint64_t)cfg.n_samples &&
                    cpa_vp_min == L3_NUM_PARTNERS &&
                    cpa_sw.commits_total > 0ULL &&
                    cpa_sw.with_progress == cpa_sw.total &&
                    cpa_sw.commits_min > 0ULL &&
                    cpa_upd_obs > 0ULL);
    all_gates_passed &= gate_cpa;
    LatencyStats s_cpa = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    EnvelopeMisses m_cpa = count_misses(per_call_buf, (size_t)cfg.n_samples,
        ENV_WIRE_PHASE_A_NS, ENV_HW0_PHASE_A_NS, ENV_HW2_PHASE_A_NS, ENV_HW10_PHASE_A_NS);

    /* 20. contended_d4_miss_s512 */
    pre_l1_a[0] = level1_eval_phase_a(l1, caches, 0x100u, BENCH_READER_TS_CEIL);
    pre_l3_a[0] = level3_eval_phase_a(l3_attn, 0, BENCH_READER_SEQ_CEIL, BENCH_READER_TS_CEIL);

    ContendedCtx c_d4;
    memset(&c_d4, 0, sizeof(c_d4));
    c_d4.mode = CONT_MODE_D4_MISS_S512;
    c_d4.core_t2 = core_t2;
    c_d4.caches = caches;
    c_d4.l2 = l2;
    c_d4.l3 = l3_attn;
    c_d4.k_write_d4 = k_write_d4;
    c_d4.seq_start = g_seq;
    c_d4.t2_cpu_observed = -1;
    CHECK_PTHREAD(pthread_barrier_init(&c_d4.barrier, NULL, 2));
    atomic_init(&c_d4.stop_flag, 0);
    atomic_init(&c_d4.writer_commits, 0ULL);

    pthread_t th_d4;
    CHECK_PTHREAD(pthread_create(&th_d4, NULL, contended_writer_thread, &c_d4));
    CHECK_BARRIER_WAIT(&c_d4.barrier);

    for (int i = 0; i < cfg.warmup; i++) {
        IpsLookupResult r_bp = ips_c11_lookup_block_prefix(caches, k_miss_d4.can_id, k_miss_d4.d8, BENCH_NOW_NS);
        if (!r_bp.hit && !r_bp.contended) {
            Level2PhaseB1Result rb2 = level2_eval_phase_b1(l2, caches, 0, pre_l1_a[0].g_eff, k_miss_d4.d8);
            sink += rb2.ready;
        }
    }
    while (atomic_load_explicit(&c_d4.writer_commits, memory_order_acquire) == 0ULL) {
        sched_yield();
    }
    uint64_t cd4_seq0 = caches->triple_bufs[0].buf[caches->triple_bufs[0].read_idx].last_committed_seq;
    SubwindowProgress cd4_sw;
    int cd4_sw_idx = 0, cd4_sw_next = 0;
    sw_init(&cd4_sw, cfg.n_samples, &cd4_sw_idx, &cd4_sw_next);
    uint64_t cd4_c0 = atomic_load_explicit(&c_d4.writer_commits, memory_order_acquire);
    uint64_t cd4_sw_prev = cd4_c0;
    uint64_t cd4_bp_hits = 0ULL, cd4_allow = 0ULL, cd4_l0 = 0ULL, cd4_pref_fc = 0ULL;
    uint64_t cd4_cnt_pref = 0ULL, cd4_cnt_allow = 0ULL;
    size_t cd4_full_n = 0u, cd4_early_n = 0u;

    for (int i = 0; i < cfg.n_samples; i++) {
        const uint8_t *x = traffic_u8 + (size_t)(i % TRAFFIC_POOL_SIZE) * 5u;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        IpsLookupResult r_bp = ips_c11_lookup_block_prefix(caches, k_miss_d4.can_id, k_miss_d4.d8, BENCH_NOW_NS);
        if (r_bp.hit || r_bp.contended) {
            uint64_t t1 = now_monotonic_raw_ns();
            atomic_signal_fence(memory_order_seq_cst);
            double dt = (double)(t1 - t0);
            per_call_buf[i] = dt;
            if (r_bp.hit) cd4_bp_hits++;
            if (r_bp.contended) {
                cd4_cnt_pref++;
                cd4_pref_fc++;
                per_call_buf_b[cd4_early_n++] = dt;
            }
            if (i + 1 == cd4_sw_next) {
                sw_record_tick(&cd4_sw, i + 1, cfg.n_samples, &cd4_sw_idx, &cd4_sw_next, &cd4_sw_prev, &c_d4.writer_commits);
            }
            continue;
        }
        int lq = ips_c11_t1_quarantine_check(caches, k_miss_d4.can_id, k_miss_d4.d8, BENCH_NOW_NS);
        IpsLookupResult r_q = ips_c11_lookup_quarantine(caches, k_miss_d4.can_id, k_miss_d4.d8, BENCH_NOW_NS);
        Level2PhaseB1Result rb2 = level2_eval_phase_b1(l2, caches, 0, pre_l1_a[0].g_eff, k_miss_d4.d8);
        L3PhaseB1Result rb3 = level3_eval_phase_b1(l3_attn, 0, k_miss_d4.can_id, BENCH_READER_SEQ_CEIL, k_miss_d4.d8, &pre_l3_a[0]);
        IpsLookupResult r_al = ips_c11_lookup_allow(caches, k_miss_d4.can_id, k_miss_d4.d8, BENCH_NOW_NS);
        uint32_t d = 0u;
        if (!r_al.hit) {
            d = quant_iforest_depth_sum_q8_one(l0_s512, x);
        }
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        double dt = (double)(t1 - t0);
        per_call_buf[i] = dt;

        if (r_al.contended) cd4_cnt_allow++;
        if (r_al.hit) {
            cd4_allow++;
        } else {
            cd4_l0++;
            per_call_buf_a[cd4_full_n++] = dt;
        }
        (void)lq;
        (void)r_q;
        sink ^= (uint64_t)(d + rb2.ready + rb3.l3_available);
        if (i + 1 == cd4_sw_next) {
            sw_record_tick(&cd4_sw, i + 1, cfg.n_samples, &cd4_sw_idx, &cd4_sw_next, &cd4_sw_prev, &c_d4.writer_commits);
        }
    }
    uint64_t cd4_c1 = atomic_load_explicit(&c_d4.writer_commits, memory_order_acquire);
    sw_finalize(&cd4_sw, cd4_c1 - cd4_c0);
    uint64_t cd4_seq1 = caches->triple_bufs[0].buf[caches->triple_bufs[0].read_idx].last_committed_seq;
    atomic_store_explicit(&c_d4.stop_flag, 1, memory_order_release);
    CHECK_PTHREAD(pthread_join(th_d4, NULL));
    CHECK_PTHREAD(pthread_barrier_destroy(&c_d4.barrier));
    g_seq = c_d4.seq_end;

    uint64_t cd4_upd_obs = (cd4_seq1 > cd4_seq0) ? (cd4_seq1 - cd4_seq0) : 0ULL;
    int cd4_distinct = (t1_cpu_observed >= 0 && c_d4.t2_cpu_observed >= 0 && t1_cpu_observed != c_d4.t2_cpu_observed);
    int gate_cd4 = ((!require_distinct || cd4_distinct) &&
                    cd4_bp_hits == 0ULL &&
                    cd4_allow == 0ULL &&
                    set_overlap_verified &&
                    (cd4_l0 + cd4_pref_fc == (uint64_t)cfg.n_samples) &&
                    cd4_l0 > 0ULL &&
                    cd4_sw.commits_total > 0ULL &&
                    cd4_sw.with_progress == cd4_sw.total &&
                    cd4_sw.commits_min > 0ULL &&
                    cd4_upd_obs > 0ULL);
    all_gates_passed &= gate_cd4;
    LatencyStats s_cd4 = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    LatencyStats s_cd4_full = compute_stats(per_call_buf_a, cd4_full_n);
    LatencyStats s_cd4_early = compute_stats(per_call_buf_b, cd4_early_n);
    EnvelopeMisses m_cd4 = count_misses(per_call_buf, (size_t)cfg.n_samples,
        ENV_WIRE_D4_NS, ENV_HW0_D4_NS, ENV_HW2_D4_NS, ENV_HW10_D4_NS);

    /* 21. contended_d7_audit */
    ContendedCtx c_d7a;
    memset(&c_d7a, 0, sizeof(c_d7a));
    c_d7a.mode = CONT_MODE_D7_AUDIT;
    c_d7a.core_t2 = core_t2;
    c_d7a.caches = caches;
    c_d7a.k_write_d7 = k_write_d7;
    c_d7a.seq_start = g_seq;
    c_d7a.t2_cpu_observed = -1;
    CHECK_PTHREAD(pthread_barrier_init(&c_d7a.barrier, NULL, 2));
    atomic_init(&c_d7a.stop_flag, 0);
    atomic_init(&c_d7a.writer_commits, 0ULL);

    pthread_t th_d7a;
    CHECK_PTHREAD(pthread_create(&th_d7a, NULL, contended_writer_thread, &c_d7a));
    CHECK_BARRIER_WAIT(&c_d7a.barrier);

    for (int i = 0; i < cfg.warmup; i++) {
        IpsLookupResult r_bf = ips_c11_lookup_block_full(caches, k_miss_d7.can_id, k_miss_d7.d8, BENCH_NOW_NS);
        sink += r_bf.hit;
    }
    while (atomic_load_explicit(&c_d7a.writer_commits, memory_order_acquire) == 0ULL) {
        sched_yield();
    }
    uint32_t cd7a_sv0[IPS_CACHE_WAYS], cd7a_sv1[IPS_CACHE_WAYS];
    read_cache_set_seq_vers(&caches->cache2_block_full, d7_set_idx, cd7a_sv0);
    SubwindowProgress cd7a_sw;
    int cd7a_sw_idx = 0, cd7a_sw_next = 0;
    sw_init(&cd7a_sw, cfg.n_samples, &cd7a_sw_idx, &cd7a_sw_next);
    uint64_t cd7a_c0 = atomic_load_explicit(&c_d7a.writer_commits, memory_order_acquire);
    uint64_t cd7a_sw_prev = cd7a_c0;
    uint64_t cd7a_bf_hits = 0ULL, cd7a_audits = 0ULL, cd7a_cnt = 0ULL;
    size_t cd7a_aud_n = 0u, cd7a_early_n = 0u;
    for (int i = 0; i < cfg.n_samples; i++) {
        uint32_t expected_suf = (i % 20 == 0) ? (miss_d7_suf ^ 0x1u) : miss_d7_suf;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        IpsLookupResult r_bf = ips_c11_lookup_block_full(caches, k_miss_d7.can_id, k_miss_d7.d8, BENCH_NOW_NS);
        if (r_bf.hit || r_bf.contended) {
            uint64_t t1 = now_monotonic_raw_ns();
            atomic_signal_fence(memory_order_seq_cst);
            double dt = (double)(t1 - t0);
            per_call_buf[i] = dt;
            if (r_bf.hit) cd7a_bf_hits++;
            if (r_bf.contended) {
                cd7a_cnt++;
                per_call_buf_b[cd7a_early_n++] = dt;
            }
            if (i + 1 == cd7a_sw_next) {
                sw_record_tick(&cd7a_sw, i + 1, cfg.n_samples, &cd7a_sw_idx, &cd7a_sw_next, &cd7a_sw_prev, &c_d7a.writer_commits);
            }
            continue;
        }
        uint32_t rx_suf = ips_pack_suffix24(k_miss_d7.d8 + 5);
        if (rx_suf != expected_suf) {
            ips_c11_t1_quarantine_add(caches, k_miss_d7.can_id, k_miss_d7.d8, BENCH_NOW_NS + 5000000ULL);
        }
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        double dt = (double)(t1 - t0);
        per_call_buf[i] = dt;
        per_call_buf_a[cd7a_aud_n++] = dt;
        cd7a_audits++;
        sink ^= rx_suf;
        if (i + 1 == cd7a_sw_next) {
            sw_record_tick(&cd7a_sw, i + 1, cfg.n_samples, &cd7a_sw_idx, &cd7a_sw_next, &cd7a_sw_prev, &c_d7a.writer_commits);
        }
    }
    uint64_t cd7a_c1 = atomic_load_explicit(&c_d7a.writer_commits, memory_order_acquire);
    sw_finalize(&cd7a_sw, cd7a_c1 - cd7a_c0);
    read_cache_set_seq_vers(&caches->cache2_block_full, d7_set_idx, cd7a_sv1);
    atomic_store_explicit(&c_d7a.stop_flag, 1, memory_order_release);
    CHECK_PTHREAD(pthread_join(th_d7a, NULL));
    CHECK_PTHREAD(pthread_barrier_destroy(&c_d7a.barrier));
    g_seq = c_d7a.seq_end;
    ips_c11_t1_quarantine_clear_key(caches, k_miss_d7.can_id, k_miss_d7.d8);

    uint64_t cd7a_upd_obs = 0ULL;
    for (uint32_t w = 0u; w < IPS_CACHE_WAYS; w++) {
        cd7a_upd_obs += (uint64_t)((uint32_t)(cd7a_sv1[w] - cd7a_sv0[w]) >> 1);
    }
    int cd7a_distinct = (t1_cpu_observed >= 0 && c_d7a.t2_cpu_observed >= 0 && t1_cpu_observed != c_d7a.t2_cpu_observed);
    int gate_cd7a = ((!require_distinct || cd7a_distinct) &&
                     cd7a_bf_hits == 0ULL &&
                     set_overlap_verified &&
                     (cd7a_audits + cd7a_cnt == (uint64_t)cfg.n_samples) &&
                     cd7a_audits > 0ULL &&
                     cd7a_sw.commits_total > 0ULL &&
                     cd7a_sw.with_progress == cd7a_sw.total &&
                     cd7a_sw.commits_min > 0ULL &&
                     cd7a_upd_obs > 0ULL);
    all_gates_passed &= gate_cd7a;
    LatencyStats s_cd7a = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    LatencyStats s_cd7a_aud = compute_stats(per_call_buf_a, cd7a_aud_n);
    LatencyStats s_cd7a_early = compute_stats(per_call_buf_b, cd7a_early_n);
    EnvelopeMisses m_cd7a = count_misses(per_call_buf, (size_t)cfg.n_samples,
        ENV_WIRE_D7_NS, ENV_HW0_D7_NS, ENV_HW2_D7_NS, ENV_HW10_D7_NS);

    /* 22. contended_d7_block_lookup */
    refresh_cache_quotas(caches, allow_pool, ALLOW_POOL_SIZE, bf_pool, BLOCK_FULL_POOL_SIZE, ++g_seq);
    ContendedCtx c_d7b;
    memset(&c_d7b, 0, sizeof(c_d7b));
    c_d7b.mode = CONT_MODE_D7_BLOCK_LOOKUP;
    c_d7b.core_t2 = core_t2;
    c_d7b.caches = caches;
    c_d7b.bf_pool = bf_pool;
    c_d7b.seq_start = g_seq;
    c_d7b.t2_cpu_observed = -1;
    CHECK_PTHREAD(pthread_barrier_init(&c_d7b.barrier, NULL, 2));
    atomic_init(&c_d7b.stop_flag, 0);
    atomic_init(&c_d7b.writer_commits, 0ULL);

    pthread_t th_d7b;
    CHECK_PTHREAD(pthread_create(&th_d7b, NULL, contended_writer_thread, &c_d7b));
    CHECK_BARRIER_WAIT(&c_d7b.barrier);

    for (int i = 0; i < cfg.warmup; i++) {
        const CanKey8 *k = &bf_pool[i % BLOCK_FULL_POOL_SIZE];
        sink += ips_c11_lookup_block_full(caches, k->can_id, k->d8, BENCH_NOW_NS).hit;
    }
    while (atomic_load_explicit(&c_d7b.writer_commits, memory_order_acquire) == 0ULL) {
        sched_yield();
    }
    SubwindowProgress cd7b_sw;
    int cd7b_sw_idx = 0, cd7b_sw_next = 0;
    sw_init(&cd7b_sw, cfg.n_samples, &cd7b_sw_idx, &cd7b_sw_next);
    uint64_t cd7b_c0 = atomic_load_explicit(&c_d7b.writer_commits, memory_order_acquire);
    uint64_t cd7b_sw_prev = cd7b_c0;
    uint64_t cd7b_hits = 0ULL, cd7b_cnt = 0ULL;
    size_t cd7b_hit_n = 0u, cd7b_cnt_n = 0u;
    uint64_t cd7b_seq_min = UINT64_MAX, cd7b_seq_max = 0ULL;
    for (int i = 0; i < cfg.n_samples; i++) {
        const CanKey8 *k = &bf_pool[i % BLOCK_FULL_POOL_SIZE];
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t t0 = now_monotonic_raw_ns();
        IpsLookupResult r_bf = ips_c11_lookup_block_full(caches, k->can_id, k->d8, BENCH_NOW_NS);
        uint64_t t1 = now_monotonic_raw_ns();
        atomic_signal_fence(memory_order_seq_cst);
        double dt = (double)(t1 - t0);
        per_call_buf[i] = dt;
        if (r_bf.hit) {
            cd7b_hits++;
            per_call_buf_a[cd7b_hit_n++] = dt;
            if (r_bf.committed_seq < cd7b_seq_min) cd7b_seq_min = r_bf.committed_seq;
            if (r_bf.committed_seq > cd7b_seq_max) cd7b_seq_max = r_bf.committed_seq;
        } else if (r_bf.contended) {
            cd7b_cnt++;
            per_call_buf_b[cd7b_cnt_n++] = dt;
        }
        sink ^= r_bf.uses_left;
        if (i + 1 == cd7b_sw_next) {
            sw_record_tick(&cd7b_sw, i + 1, cfg.n_samples, &cd7b_sw_idx, &cd7b_sw_next, &cd7b_sw_prev, &c_d7b.writer_commits);
        }
    }
    uint64_t cd7b_c1 = atomic_load_explicit(&c_d7b.writer_commits, memory_order_acquire);
    sw_finalize(&cd7b_sw, cd7b_c1 - cd7b_c0);
    atomic_store_explicit(&c_d7b.stop_flag, 1, memory_order_release);
    CHECK_PTHREAD(pthread_join(th_d7b, NULL));
    CHECK_PTHREAD(pthread_barrier_destroy(&c_d7b.barrier));
    g_seq = c_d7b.seq_end;

    uint64_t cd7b_upd_obs = (cd7b_seq_max > cd7b_seq_min) ? (cd7b_seq_max - cd7b_seq_min) : 0ULL;
    int cd7b_distinct = (t1_cpu_observed >= 0 && c_d7b.t2_cpu_observed >= 0 && t1_cpu_observed != c_d7b.t2_cpu_observed);
    int gate_cd7b = ((!require_distinct || cd7b_distinct) &&
                     (cd7b_hits + cd7b_cnt == (uint64_t)cfg.n_samples) &&
                     cd7b_hits > 0ULL &&
                     cd7b_sw.commits_total > 0ULL &&
                     cd7b_sw.with_progress == cd7b_sw.total &&
                     cd7b_sw.commits_min > 0ULL &&
                     cd7b_upd_obs > 0ULL);
    all_gates_passed &= gate_cd7b;
    int all_distinct_verified = (integ_distinct && cpa_distinct && cd4_distinct && cd7a_distinct && cd7b_distinct);
    LatencyStats s_cd7b = compute_stats(per_call_buf, (size_t)cfg.n_samples);
    LatencyStats s_cd7b_hit = compute_stats(per_call_buf_a, cd7b_hit_n);
    LatencyStats s_cd7b_cnt = compute_stats(per_call_buf_b, cd7b_cnt_n);
    EnvelopeMisses m_cd7b = count_misses(per_call_buf, (size_t)cfg.n_samples,
        ENV_WIRE_D7_NS, ENV_HW0_D7_NS, ENV_HW2_D7_NS, ENV_HW10_D7_NS);

    getrusage(RUSAGE_SELF, &ru_after);
    long pf_min_delta = ru_after.ru_minflt - ru_before.ru_minflt;
    long pf_maj_delta = ru_after.ru_majflt - ru_before.ru_majflt;

    /* ========================================================================
     * System & Memory Info Collection
     * ======================================================================== */
    struct utsname uts;
    memset(&uts, 0, sizeof(uts));
    uname(&uts);

    char compiler_str[64];
    format_compiler_version(compiler_str, sizeof(compiler_str));

    char cpu_impl[128], cpu_part[128], cpu_model[256];
    read_cpu_info(cpu_impl, sizeof(cpu_impl), cpu_part, sizeof(cpu_part), cpu_model, sizeof(cpu_model));

    uint64_t proc_rss = 0ULL, proc_hwm = 0ULL;
    read_proc_mem_bytes(&proc_rss, &proc_hwm);

    time_t now_t = time(NULL);
    struct tm tm_utc;
    gmtime_r(&now_t, &tm_utc);
    char utc_buf[32];
    strftime(utc_buf, sizeof(utc_buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);

    size_t log_l0_512 = quant_iforest_memory_bytes(l0_s512);
    size_t log_l0_16k = quant_iforest_memory_bytes(l0_s16384);
    size_t log_caches = ips_c11_memory_bytes(caches);
    size_t log_l1     = level1_memory_bytes(l1);
    size_t log_l2     = level2_memory_bytes(l2);
    size_t log_l3     = level3_memory_bytes(l3_attn);
    size_t log_total  = log_l0_512 + log_caches + log_l1 + log_l2 + log_l3;

    size_t alloc_l0_512 = qif_allocated_bytes(l0_s512);
    size_t alloc_l0_16k = qif_allocated_bytes(l0_s16384);
    size_t alloc_caches = ips_c11_allocated_bytes(caches);
    size_t alloc_l1     = level1_memory_bytes(l1);
    size_t alloc_l2     = level2_allocated_bytes(l2);
    size_t alloc_l3     = level3_memory_bytes(l3_attn);
    size_t alloc_total  = alloc_l0_512 + alloc_caches + alloc_l1 + alloc_l2 + alloc_l3;

    /* ========================================================================
     * Emit JSON Report (schema_version: "1.3")
     * ======================================================================== */
    FILE *out = stdout;
    if (cfg.output_path) {
        out = fopen(cfg.output_path, "w");
        if (!out) {
            perror("fopen --output");
            return 1;
        }
    }

    fprintf(out, "{\n");
    fprintf(out, "  \"schema_version\": \"1.3\",\n");
    fprintf(out, "  \"generated_at_utc\": \"%s\",\n", utc_buf);

    fprintf(out, "  \"build_info\": {\n");
    fprintf(out, "    \"profile\": "); json_escape_print(out, IPS_BUILD_PROFILE); fprintf(out, ",\n");
    fprintf(out, "    \"compiler\": "); json_escape_print(out, compiler_str); fprintf(out, ",\n");
    fprintf(out, "    \"arch_macro\": \"%s\",\n", arch_macro_name());
    fprintf(out, "    \"sizeof_void_ptr\": %zu,\n", sizeof(void *));
    fprintf(out, "    \"atomic_char_lock_free\": %d,\n", (int)ATOMIC_CHAR_LOCK_FREE);
    fprintf(out, "    \"atomic_int_lock_free\": %d,\n", (int)ATOMIC_INT_LOCK_FREE);
    fprintf(out, "    \"runtime_all_atomic_lock_free\": %s,\n", runtime_all_lock_free ? "true" : "false");
    fprintf(out, "    \"cflags\": "); json_escape_print(out, IPS_BUILD_CFLAGS); fprintf(out, "\n");
    fprintf(out, "  },\n");

    fprintf(out, "  \"cpu_info\": {\n");
    fprintf(out, "    \"machine\": "); json_escape_print(out, uts.machine); fprintf(out, ",\n");
    fprintf(out, "    \"implementer\": "); json_escape_print(out, cpu_impl); fprintf(out, ",\n");
    fprintf(out, "    \"part\": "); json_escape_print(out, cpu_part); fprintf(out, ",\n");
    fprintf(out, "    \"model_name\": "); json_escape_print(out, cpu_model); fprintf(out, "\n");
    fprintf(out, "  },\n");

    fprintf(out, "  \"runtime_env\": {\n");
    fprintf(out, "    \"n_samples\": %d,\n", cfg.n_samples);
    fprintf(out, "    \"warmup\": %d,\n", cfg.warmup);
    fprintf(out, "    \"batch_size\": %d,\n", cfg.batch_size);
    fprintf(out, "    \"batches\": %d,\n", cfg.batches);
    fprintf(out, "    \"integrity_iters\": %d,\n", cfg.integrity_iters);
    fprintf(out, "    \"affinity_available_cpus\": [");
    for (int i = 0; i < n_avail; i++) {
        fprintf(out, "%s%d", (i > 0) ? ", " : "", avail_cpus[i]);
    }
    fprintf(out, "],\n");
    fprintf(out, "    \"t1_cpu_requested\": %d,\n", core_t1);
    fprintf(out, "    \"t2_cpu_requested\": %d,\n", core_t2);
    fprintf(out, "    \"t1_cpu_observed\": %d,\n", t1_cpu_observed);
    fprintf(out, "    \"t2_cpu_observed\": %d,\n", integ_t2_cpu);
    fprintf(out, "    \"allow_single_core_override\": %s,\n", cfg.allow_single_core ? "true" : "false");
    fprintf(out, "    \"distinct_cores_verified\": %s,\n", all_distinct_verified ? "true" : "false");
    fprintf(out, "    \"t1_sched_policy\": \"%s\",\n", sched_policy_name(actual_pol));
    fprintf(out, "    \"t1_sched_priority\": %d,\n", actual_sp.sched_priority);
    fprintf(out, "    \"rt_fifo_requested\": %d,\n", cfg.rt_fifo_req);
    fprintf(out, "    \"rt_fifo_active\": %s,\n", rt_fifo_active ? "true" : "false");
    fprintf(out, "    \"mlock_requested\": %s,\n", cfg.mlock_req ? "true" : "false");
    fprintf(out, "    \"mlock_active\": %s,\n", mlock_active ? "true" : "false");
    fprintf(out, "    \"prefault_summary\": { \"regions_touched\": %u, \"bytes_touched\": %llu, "
                 "\"scope\": \"all_fixture_and_sample_buffers\", "
                 "\"excludes_note\": \"Excludes pthread_create thread stacks and glibc/loader internal allocations unless mlockall(MCL_CURRENT|MCL_FUTURE) is active.\" },\n",
            pf.regions_touched, (unsigned long long)pf.bytes_touched);
    fprintf(out, "    \"page_faults_minor_delta\": %ld,\n", pf_min_delta);
    fprintf(out, "    \"page_faults_major_delta\": %ld\n", pf_maj_delta);
    fprintf(out, "  },\n");

    fprintf(out, "  \"fixtures\": {\n");
    fprintf(out, "    \"is_synthetic\": true,\n");
    fprintf(out, "    \"l0_s512_total_nodes\": %u,\n", l0_s512->total_nodes);
    fprintf(out, "    \"l0_s512_avg_depth_observed\": %.6f,\n", l0_s512_avg_depth);
    fprintf(out, "    \"l0_s16384_total_nodes\": %u,\n", l0_s16384->total_nodes);
    fprintf(out, "    \"l0_s16384_avg_depth_observed\": %.6f,\n", l0_s16384_avg_depth);
    fprintf(out, "    \"allow_pool_size\": %d,\n", ALLOW_POOL_SIZE);
    fprintf(out, "    \"block_full_pool_size\": %d\n", BLOCK_FULL_POOL_SIZE);
    fprintf(out, "  },\n");

    fprintf(out, "  \"memory_bytes\": {\n");
    fprintf(out, "    \"logical_bytes\": {\n");
    fprintf(out, "      \"l0_s512\": %zu,\n", log_l0_512);
    fprintf(out, "      \"l0_s16384\": %zu,\n", log_l0_16k);
    fprintf(out, "      \"caches_c11\": %zu,\n", log_caches);
    fprintf(out, "      \"level1\": %zu,\n", log_l1);
    fprintf(out, "      \"level2_ar4_i16\": %zu,\n", log_l2);
    fprintf(out, "      \"level3_attn_k16\": %zu,\n", log_l3);
    fprintf(out, "      \"rt_total_with_s512\": %zu\n", log_total);
    fprintf(out, "    },\n");
    fprintf(out, "    \"allocated_bytes\": {\n");
    fprintf(out, "      \"l0_s512\": %zu,\n", alloc_l0_512);
    fprintf(out, "      \"l0_s16384\": %zu,\n", alloc_l0_16k);
    fprintf(out, "      \"caches_c11\": %zu,\n", alloc_caches);
    fprintf(out, "      \"level1\": %zu,\n", alloc_l1);
    fprintf(out, "      \"level2_ar4_i16\": %zu,\n", alloc_l2);
    fprintf(out, "      \"level3_attn_k16\": %zu,\n", alloc_l3);
    fprintf(out, "      \"rt_total_with_s512\": %zu\n", alloc_total);
    fprintf(out, "    },\n");
    fprintf(out, "    \"process_bytes\": {\n");
    fprintf(out, "      \"proc_vm_rss_bytes\": %llu,\n", (unsigned long long)proc_rss);
    fprintf(out, "      \"proc_vm_hwm_bytes\": %llu\n", (unsigned long long)proc_hwm);
    fprintf(out, "    }\n");
    fprintf(out, "  },\n");

    fprintf(out, "  \"timer_overhead_ns\": { ");
    print_stats_json(out, &timer_stats);
    fprintf(out, " },\n");

    fprintf(out, "  \"deadlines_ns\": {\n");
    fprintf(out, "    \"wire_raw\":     { \"phase_a\": %llu, \"d4\": %llu, \"d7\": %llu },\n",
            (unsigned long long)ENV_WIRE_PHASE_A_NS, (unsigned long long)ENV_WIRE_D4_NS, (unsigned long long)ENV_WIRE_D7_NS);
    fprintf(out, "    \"code_hw_0us\":  { \"phase_a\": %llu, \"d4\": %llu, \"d7\": %llu },\n",
            (unsigned long long)ENV_HW0_PHASE_A_NS, (unsigned long long)ENV_HW0_D4_NS, (unsigned long long)ENV_HW0_D7_NS);
    fprintf(out, "    \"code_hw_2us\":  { \"phase_a\": %llu, \"d4\": %llu, \"d7\": %llu },\n",
            (unsigned long long)ENV_HW2_PHASE_A_NS, (unsigned long long)ENV_HW2_D4_NS, (unsigned long long)ENV_HW2_D7_NS);
    fprintf(out, "    \"code_hw_10us\": { \"phase_a\": %llu, \"d4\": %llu, \"d7\": %llu }\n",
            (unsigned long long)ENV_HW10_PHASE_A_NS, (unsigned long long)ENV_HW10_D4_NS, (unsigned long long)ENV_HW10_D7_NS);
    fprintf(out, "  },\n");

    fprintf(out, "  \"integrity_2t\": {\n");
    fprintf(out, "    \"iterations\": %d,\n", cfg.integrity_iters);
    fprintf(out, "    \"temporal_torn_read_errors\": %llu,\n", (unsigned long long)integ_temp_errs);
    fprintf(out, "    \"kv_torn_read_errors\": %llu,\n", (unsigned long long)integ_kv_errs);
    fprintf(out, "    \"kv_updates_observed\": %llu,\n", (unsigned long long)integ_kv_upd);
    fprintf(out, "    "); print_subwindow_fields_json(out, &integ_sw); fprintf(out, ",\n");
    fprintf(out, "    \"t1_cpu_observed\": %d,\n", integ_t1_cpu);
    fprintf(out, "    \"t2_cpu_observed\": %d,\n", integ_t2_cpu);
    fprintf(out, "    \"distinct_cores_verified\": %s,\n", integ_distinct ? "true" : "false");
    fprintf(out, "    \"gate_passed\": %s\n", integrity_ok ? "true" : "false");
    fprintf(out, "  },\n");

    fprintf(out, "  \"benchmarks\": {\n");

    /* Microkernels macro-like helper block */
    #define EMIT_MICRO(NAME, S_PER, S_BAT, COV_FMT, ...) do { \
        fprintf(out, "    \"%s\": {\n", NAME); \
        fprintf(out, "      \"per_call_ns\": { \"n_samples\": %d, ", cfg.n_samples); \
        print_stats_json(out, &(S_PER)); fprintf(out, " },\n"); \
        fprintf(out, "      \"batch_amortized_ns\": { \"batch_size\": %d, \"n_batches\": %d, ", cfg.batch_size, cfg.batches); \
        print_stats_json(out, &(S_BAT)); fprintf(out, " },\n"); \
        fprintf(out, "      \"coverage\": { " COV_FMT " }\n", __VA_ARGS__); \
        fprintf(out, "    },\n"); \
    } while (0)

    EMIT_MICRO("k_l0_s512", s_k_l0_s512, b_k_l0_s512,
        "\"avg_depth\": %.6f, \"total_calls\": %llu, \"gate_passed\": %s",
        l0_s512_avg_depth, (unsigned long long)l0_s512_calls, gate_k_l0_s512 ? "true" : "false");
    EMIT_MICRO("k_l0_s16384", s_k_l0_s16384, b_k_l0_s16384,
        "\"avg_depth\": %.6f, \"total_calls\": %llu, \"gate_passed\": %s",
        l0_s16384_avg_depth, (unsigned long long)l0_s16384_calls, gate_k_l0_s16384 ? "true" : "false");
    EMIT_MICRO("k_cache_allow", s_k_cache_allow, b_k_cache_allow,
        "\"hits\": %llu, \"total_calls\": %llu, \"gate_passed\": %s",
        (unsigned long long)allow_hits_k, (unsigned long long)allow_calls_k, gate_k_cache_allow ? "true" : "false");
    EMIT_MICRO("k_cache_block_full", s_k_cache_bf, b_k_cache_bf,
        "\"hits\": %llu, \"total_calls\": %llu, \"gate_passed\": %s",
        (unsigned long long)bf_hits_k, (unsigned long long)bf_calls_k, gate_k_cache_bf ? "true" : "false");
    EMIT_MICRO("k_l1_a_b1", s_k_l1, b_k_l1,
        "\"warmed_up\": %llu, \"total_calls\": %llu, \"gate_passed\": %s",
        (unsigned long long)l1_warmed, (unsigned long long)l1_calls, gate_k_l1 ? "true" : "false");
    EMIT_MICRO("k_l2_b1_ar4_i16", s_k_l2_b1, b_k_l2_b1,
        "\"ready\": %llu, \"total_calls\": %llu, \"gate_passed\": %s",
        (unsigned long long)l2_b1_ready, (unsigned long long)l2_b1_calls, gate_k_l2_b1 ? "true" : "false");
    EMIT_MICRO("k_l2_c_ar4_i16", s_k_l2_c, b_k_l2_c,
        "\"commits_accepted\": %llu, \"total_calls\": %llu, \"gate_passed\": %s",
        (unsigned long long)l2_c_acc, (unsigned long long)l2_c_calls, gate_k_l2_c ? "true" : "false");
    EMIT_MICRO("k_l3_a_attn_k16", s_k_l3_a_attn, b_k_l3_a_attn,
        "\"l3_available\": %llu, \"valid_partners_min\": %u, \"total_calls\": %llu, \"gate_passed\": %s",
        (unsigned long long)l3a_avail, (unsigned int)l3a_vp_min, (unsigned long long)l3a_calls, gate_k_l3_a_attn ? "true" : "false");
    EMIT_MICRO("k_l3_a_linear_k16", s_k_l3_a_lin, b_k_l3_a_lin,
        "\"l3_available\": %llu, \"valid_partners_min\": %u, \"total_calls\": %llu, \"gate_passed\": %s",
        (unsigned long long)l3lin_avail, (unsigned int)l3lin_vp_min, (unsigned long long)l3lin_calls, gate_k_l3_a_lin ? "true" : "false");
    EMIT_MICRO("k_l3_b1_attn", s_k_l3_b1, b_k_l3_b1,
        "\"l3_available\": %llu, \"total_calls\": %llu, \"gate_passed\": %s",
        (unsigned long long)l3b1_avail, (unsigned long long)l3b1_calls, gate_k_l3_b1 ? "true" : "false");
    EMIT_MICRO("k_l3_c_attn", s_k_l3_c, b_k_l3_c,
        "\"commits_accepted\": %llu, \"total_calls\": %llu, \"gate_passed\": %s",
        (unsigned long long)l3c_acc, (unsigned long long)l3c_calls, gate_k_l3_c ? "true" : "false");
    #undef EMIT_MICRO

    /* Isolated composite paths */
    #define EMIT_PATH(NAME, S_PER, MISS, COV_FMT, ...) do { \
        fprintf(out, "    \"%s\": {\n", NAME); \
        fprintf(out, "      \"per_call_ns\": { \"n_samples\": %d, ", cfg.n_samples); \
        print_stats_json(out, &(S_PER)); fprintf(out, " },\n"); \
        fprintf(out, "      "); print_misses_json(out, &(MISS)); fprintf(out, ",\n"); \
        fprintf(out, "      \"coverage\": { " COV_FMT " }\n", __VA_ARGS__); \
        fprintf(out, "    },\n"); \
    } while (0)

    EMIT_PATH("path_phase_a", s_path_pa, m_path_pa,
        "\"l3_available\": %llu, \"valid_partners_min\": %u, \"total_calls\": %d, \"gate_passed\": %s",
        (unsigned long long)p_pa_avail, (unsigned int)p_pa_vp_min, cfg.n_samples, gate_path_phase_a ? "true" : "false");
    EMIT_PATH("path_d4_fast_hit", s_path_d4_fh, m_path_d4_fh,
        "\"allow_hits\": %llu, \"l2_ready\": %llu, \"l3_available\": %llu, \"total_calls\": %d, \"gate_passed\": %s",
        (unsigned long long)d4_fh_allow, (unsigned long long)d4_fh_l2, (unsigned long long)d4_fh_l3, cfg.n_samples, gate_path_d4_fh ? "true" : "false");
    EMIT_PATH("path_d4_miss_s512", s_path_d4_m512, m_path_d4_m512,
        "\"allow_hits\": %llu, \"l2_ready\": %llu, \"l3_available\": %llu, \"total_calls\": %d, \"gate_passed\": %s",
        (unsigned long long)d4_m512_allow, (unsigned long long)d4_m512_l2, (unsigned long long)d4_m512_l3, cfg.n_samples, gate_path_d4_m512 ? "true" : "false");
    EMIT_PATH("path_d4_miss_s16384", s_path_d4_m16k, m_path_d4_m16k,
        "\"allow_hits\": %llu, \"l2_ready\": %llu, \"l3_available\": %llu, \"total_calls\": %d, \"gate_passed\": %s",
        (unsigned long long)d4_m16k_allow, (unsigned long long)d4_m16k_l2, (unsigned long long)d4_m16k_l3, cfg.n_samples, gate_path_d4_m16k ? "true" : "false");
    EMIT_PATH("path_d7_audit", s_path_d7_audit, m_path_d7_audit,
        "\"block_full_hits\": %llu, \"suffix_audits\": %llu, \"suffix_divergences\": %llu, \"expected_divergences\": %llu, \"total_calls\": %d, \"gate_passed\": %s",
        (unsigned long long)d7_bf_hits, (unsigned long long)d7_audits, (unsigned long long)d7_divs, (unsigned long long)d7_expected_divs, cfg.n_samples, gate_path_d7_audit ? "true" : "false");
    #undef EMIT_PATH

    /* Contended 2-thread composite paths */
    fprintf(out, "    \"contended_phase_a\": {\n");
    fprintf(out, "      \"per_call_ns\": { \"n_samples\": %d, ", cfg.n_samples);
    print_stats_json(out, &s_cpa); fprintf(out, " },\n");
    fprintf(out, "      "); print_misses_json(out, &m_cpa); fprintf(out, ",\n");
    fprintf(out, "      \"overlap\": { \"distinct_cores_verified\": %s, \"t1_cpu_observed\": %d, \"t2_cpu_observed\": %d, ",
            cpa_distinct ? "true" : "false", t1_cpu_observed, c_pa.t2_cpu_observed);
    print_subwindow_fields_json(out, &cpa_sw);
    fprintf(out, ", \"updates_observed_by_reader\": %llu },\n", (unsigned long long)cpa_upd_obs);
    fprintf(out, "      \"coverage\": { \"l3_available\": %llu, \"valid_partners_min\": %u, \"total_calls\": %d, \"gate_passed\": %s }\n",
            (unsigned long long)cpa_avail, (unsigned int)cpa_vp_min, cfg.n_samples, gate_cpa ? "true" : "false");
    fprintf(out, "    },\n");

    fprintf(out, "    \"contended_d4_miss_s512\": {\n");
    fprintf(out, "      \"per_call_ns\": { \"n_samples\": %d, ", cfg.n_samples);
    print_stats_json(out, &s_cd4); fprintf(out, " },\n");
    fprintf(out, "      "); print_optional_stats_json(out, "per_call_full_path_ns", &s_cd4_full, cd4_full_n); fprintf(out, ",\n");
    fprintf(out, "      "); print_optional_stats_json(out, "per_call_contended_early_exit_ns", &s_cd4_early, cd4_early_n); fprintf(out, ",\n");
    fprintf(out, "      "); print_misses_json(out, &m_cd4); fprintf(out, ",\n");
    fprintf(out, "      \"overlap\": { \"distinct_cores_verified\": %s, \"t1_cpu_observed\": %d, \"t2_cpu_observed\": %d, "
                 "\"set_overlap_verified\": %s, ",
            cd4_distinct ? "true" : "false", t1_cpu_observed, c_d4.t2_cpu_observed,
            set_overlap_verified ? "true" : "false");
    print_subwindow_fields_json(out, &cd4_sw);
    fprintf(out, ", \"updates_observed_by_reader\": %llu, "
                 "\"seqlock_contended_d4_prefix\": %llu, \"seqlock_contended_d4_allow\": %llu },\n",
            (unsigned long long)cd4_upd_obs, (unsigned long long)cd4_cnt_pref, (unsigned long long)cd4_cnt_allow);
    fprintf(out, "      \"coverage\": { \"block_prefix_hits\": %llu, \"allow_hits\": %llu, \"l0_evals\": %llu, \"prefix_contended_early_exit\": %llu, \"total_calls\": %d, \"gate_passed\": %s }\n",
            (unsigned long long)cd4_bp_hits, (unsigned long long)cd4_allow, (unsigned long long)cd4_l0, (unsigned long long)cd4_pref_fc, cfg.n_samples, gate_cd4 ? "true" : "false");
    fprintf(out, "    },\n");

    fprintf(out, "    \"contended_d7_audit\": {\n");
    fprintf(out, "      \"per_call_ns\": { \"n_samples\": %d, ", cfg.n_samples);
    print_stats_json(out, &s_cd7a); fprintf(out, " },\n");
    fprintf(out, "      "); print_optional_stats_json(out, "per_call_audit_completed_ns", &s_cd7a_aud, cd7a_aud_n); fprintf(out, ",\n");
    fprintf(out, "      "); print_optional_stats_json(out, "per_call_contended_early_exit_ns", &s_cd7a_early, cd7a_early_n); fprintf(out, ",\n");
    fprintf(out, "      "); print_misses_json(out, &m_cd7a); fprintf(out, ",\n");
    fprintf(out, "      \"overlap\": { \"distinct_cores_verified\": %s, \"t1_cpu_observed\": %d, \"t2_cpu_observed\": %d, "
                 "\"set_overlap_verified\": %s, ",
            cd7a_distinct ? "true" : "false", t1_cpu_observed, c_d7a.t2_cpu_observed,
            set_overlap_verified ? "true" : "false");
    print_subwindow_fields_json(out, &cd7a_sw);
    fprintf(out, ", \"updates_observed_by_reader\": %llu, \"seqlock_contended\": %llu },\n",
            (unsigned long long)cd7a_upd_obs, (unsigned long long)cd7a_cnt);
    fprintf(out, "      \"coverage\": { \"block_full_hits\": %llu, \"suffix_audits\": %llu, \"seqlock_contended\": %llu, \"total_calls\": %d, \"gate_passed\": %s }\n",
            (unsigned long long)cd7a_bf_hits, (unsigned long long)cd7a_audits, (unsigned long long)cd7a_cnt, cfg.n_samples, gate_cd7a ? "true" : "false");
    fprintf(out, "    },\n");

    fprintf(out, "    \"contended_d7_block_lookup\": {\n");
    fprintf(out, "      \"per_call_ns\": { \"n_samples\": %d, ", cfg.n_samples);
    print_stats_json(out, &s_cd7b); fprintf(out, " },\n");
    fprintf(out, "      "); print_optional_stats_json(out, "per_call_hit_ns", &s_cd7b_hit, cd7b_hit_n); fprintf(out, ",\n");
    fprintf(out, "      "); print_optional_stats_json(out, "per_call_contended_ns", &s_cd7b_cnt, cd7b_cnt_n); fprintf(out, ",\n");
    fprintf(out, "      "); print_misses_json(out, &m_cd7b); fprintf(out, ",\n");
    fprintf(out, "      \"overlap\": { \"distinct_cores_verified\": %s, \"t1_cpu_observed\": %d, \"t2_cpu_observed\": %d, ",
            cd7b_distinct ? "true" : "false", t1_cpu_observed, c_d7b.t2_cpu_observed);
    print_subwindow_fields_json(out, &cd7b_sw);
    fprintf(out, ", \"updates_observed_by_reader\": %llu, \"seqlock_contended\": %llu },\n",
            (unsigned long long)cd7b_upd_obs, (unsigned long long)cd7b_cnt);
    fprintf(out, "      \"coverage\": { \"block_full_hits\": %llu, \"seqlock_contended\": %llu, \"total_calls\": %d, \"gate_passed\": %s }\n",
            (unsigned long long)cd7b_hits, (unsigned long long)cd7b_cnt, cfg.n_samples, gate_cd7b ? "true" : "false");
    fprintf(out, "    }\n");

    fprintf(out, "  },\n");
    fprintf(out, "  \"checksum_sink\": \"0x%016llx\"\n", (unsigned long long)sink);
    fprintf(out, "}\n");

    if (cfg.output_path) {
        if (fflush(out) != 0 || fclose(out) != 0) {
            perror("fflush/fclose --output");
            return 1;
        }
    }

    if (mlock_active) munlockall();
    free(batch_buf);
    free(per_call_buf_b);
    free(per_call_buf_a);
    free(per_call_buf);
    free(traffic_u8);
    level3_destroy(l3_linear);
    level3_destroy(l3_attn);
    level2_destroy(l2);
    level1_destroy(l1);
    ips_c11_destroy(caches);
    quant_iforest_free(l0_s16384);
    quant_iforest_free(l0_s512);

    if (!integrity_ok) return 2;
    if (!all_gates_passed) return 3;
    return 0;
}
