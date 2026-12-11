#ifndef CAN_IPS_V2_IPS_CACHES_C11_H
#define CAN_IPS_V2_IPS_CACHES_C11_H

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compile-time ISO C11 lock-freedom guarantees (note: lock-free != wait-free on all ISAs). */
_Static_assert(ATOMIC_CHAR_LOCK_FREE == 2, "ISO C11 lock-free atomic uint8_t required");
_Static_assert(ATOMIC_INT_LOCK_FREE == 2, "ISO C11 lock-free atomic uint32_t required");

#define IPS_CACHE_WAYS             4u
#define IPS_MAX_CAN_ID_SLOTS       128u
#define IPS_T1_LOCAL_QUAR_CAP      128u
#define IPS_T2_PENDING_PREFIX_CAP  256u

/* Explicit suspect-origin bitmask shared identically across C11 and Python */
#define IPS_SRC_NONE               0u
#define IPS_SRC_L0_STATIC          (1u << 0)
#define IPS_SRC_R_DT               (1u << 1)
#define IPS_SRC_R_L1               (1u << 2)
#define IPS_SRC_UNSEEN_ID          (1u << 3)
#define IPS_SRC_SUFFIX_DIV         (1u << 4)
#define IPS_SRC_SHADOW_ADMIT       (1u << 5)
#define IPS_SRC_R_L2               (1u << 6)
#define IPS_SRC_DOMAIN_EXCL        (1u << 7)
#define IPS_SRC_R_L3               (1u << 8)

static inline int ips_c11_may_admit_block_prefix(uint16_t src_mask) {
    uint16_t allow = (uint16_t)(IPS_SRC_L0_STATIC | IPS_SRC_UNSEEN_ID | IPS_SRC_DOMAIN_EXCL | IPS_SRC_R_L1);
    uint16_t forbid = (uint16_t)(
        IPS_SRC_R_DT | IPS_SRC_R_L2 | IPS_SRC_R_L3 | IPS_SRC_SUFFIX_DIV | IPS_SRC_SHADOW_ADMIT
    );
    return ((src_mask & allow) != 0u) && ((src_mask & forbid) == 0u);
}

/* Non-inline exported symbol for ctypes / FFI contract verification */
int ips_c11_may_admit_block_prefix_fn(uint16_t src_mask);

/* Cache 1 quarantine / pending states */
#define IPS_C1_EMPTY               0u
#define IPS_C1_PENDING_S2          1u
#define IPS_C1_PENDING_SUFFIX      2u

/* Event types sent on SPSC Ring T1 -> T2 */
#define IPS_EVT_DIRECT_ALLOW       1u
#define IPS_EVT_SOFT_SUSPECT       2u
#define IPS_EVT_SUFFIX_DIVERGENCE  3u
#define IPS_EVT_D4_ABORT           4u

/* Stage-2 verdict codes returned on SPSC Ring T3 -> T2 */
#define IPS_S2_VERDICT_ALLOW       0u
#define IPS_S2_VERDICT_BLOCK       1u

/* ============================================================================
 * 1. Exact Key Packing Helpers (51-bit Prefix & 75-bit Full Frame)
 * ============================================================================ */

static inline uint64_t ips_pack_prefix51(uint16_t can_id, const uint8_t d5[5]) {
    return (((uint64_t)(can_id & 0x7FFu)) << 40)
         | (((uint64_t)d5[0]) << 32)
         | (((uint64_t)d5[1]) << 24)
         | (((uint64_t)d5[2]) << 16)
         | (((uint64_t)d5[3]) << 8)
         | ((uint64_t)d5[4]);
}

static inline uint32_t ips_pack_suffix24(const uint8_t d3[3]) {
    return (((uint32_t)d3[0]) << 16)
         | (((uint32_t)d3[1]) << 8)
         | ((uint32_t)d3[2]);
}

static inline uint64_t ips_pack_payload64(const uint8_t d8[8]) {
    return (((uint64_t)d8[0]) << 56)
         | (((uint64_t)d8[1]) << 48)
         | (((uint64_t)d8[2]) << 40)
         | (((uint64_t)d8[3]) << 32)
         | (((uint64_t)d8[4]) << 24)
         | (((uint64_t)d8[5]) << 16)
         | (((uint64_t)d8[6]) << 8)
         | ((uint64_t)d8[7]);
}

/* ============================================================================
 * 2. ISO C11 Boehm Atomic-Word Seqlock Slot (32 bytes, 2 slots/cache line)
 *    All concurrent data accesses use _Atomic uint32_t (zero C11 data race/UB).
 * ============================================================================ */

typedef struct {
    _Atomic uint32_t seq_ver;  /* even = stable, odd = writer in progress (sole writer: Thread 2) */
    _Atomic uint32_t words[7]; /* 224 bits payload (exact 51b or 75b key + metadata) */
} IpsAtomicSlot32;

_Static_assert(sizeof(IpsAtomicSlot32) == 32, "IpsAtomicSlot32 must be 32 bytes");

typedef struct {
    uint32_t          num_sets;     /* Power of 2 */
    uint32_t          set_mask;     /* num_sets - 1 */
    IpsAtomicSlot32  *slots;        /* num_sets * 4 contiguous 64B-aligned slots */
    _Atomic uint8_t  *ref_bits;     /* Separate C11 atomic Clock reference bits (num_sets * 4) */
    _Atomic uint32_t *uses_rem;     /* Separate C11 atomic remaining-use quotas (num_sets * 4) */
    uint8_t          *clock_hands;  /* Private to Thread 2 (sole writer), length num_sets */
} IpsCacheTable;

/* Decoded results returned to Thread 1 (reader) */
typedef struct {
    uint8_t  hit;
    uint8_t  contended;
    uint8_t  state_code;    /* Used by Cache 1 (PENDING_S2 / PENDING_SUFFIX) */
    uint16_t uses_left;
    uint32_t suffix_u24;    /* Bound approved suffix in Cache2_ALLOW */
    uint64_t expires_ns;
    uint64_t committed_seq;
} IpsLookupResult;

/* ============================================================================
 * 3. Temporal State per CAN ID + SPSC Triple Buffering (Zero Data Race in C11)
 * ============================================================================ */

typedef struct {
    uint64_t last_committed_seq;
    uint64_t last_valid_ns;
    uint32_t dt_mean_ns;
    uint32_t dt_std_ns;
    uint8_t  last_payload[8];
    uint16_t ema_q8[5];
    float    pred_next[5];
    uint16_t warmup_count;
    uint16_t pending_s2_count; /* Telemetry only — never multiplies detection tolerance */
} CanIdTemporalState;

typedef struct {
    CanIdTemporalState buf[3];
    _Atomic uint8_t    ready_idx; /* bits [1:0]=published index, bit 7=NEW_DATA */
    uint8_t            write_idx; /* Exclusive to Thread 2 (sole writer) */
    uint8_t            read_idx;  /* Exclusive to Thread 1 (sole reader) */
} CanIdTripleBuf;

/* Thread-1-private immediate suffix-divergence quarantine ring (eliminates
 * any micro-window between Thread 1 detecting divergence at D7 and Thread 2
 * committing revocation into Cache2_ALLOW). Never touched by Thread 2/3. */
typedef struct {
    uint64_t key_prefix51[IPS_T1_LOCAL_QUAR_CAP];
    uint64_t expires_ns[IPS_T1_LOCAL_QUAR_CAP];
    uint32_t cursor;
} T1LocalQuarantine;

/* Thread-2-private bounded per-prefix pending Stage-2 counter (sole writer: Thread 2).
 * Ensures Cache1 quarantine is cleared ONLY when ALL pending jobs for `(can_id, p5)` finish. */
typedef struct {
    uint64_t key_prefix51[IPS_T2_PENDING_PREFIX_CAP];
    uint16_t count[IPS_T2_PENDING_PREFIX_CAP];
} T2PendingPrefixTable;

/* ============================================================================
 * 4. SPSC Bounded Ring Buffers (Thread 1 -> Thread 2 -> Thread 3 -> Thread 2)
 * ============================================================================ */

typedef struct {
    uint64_t frame_seq;
    uint64_t ts_ns;
    uint64_t payload_u64;
    uint16_t can_id;
    uint16_t src_mask;         /* IPS_SRC_* explicit suspect-origin bitmask (16-bit for L3) */
    uint8_t  event_type;       /* IPS_EVT_* */
    uint8_t  _pad[3];
} IpsEventT1ToT2;

typedef struct {
    uint64_t frame_seq;
    uint64_t ts_ns;
    uint64_t payload_u64;
    uint16_t can_id;
    uint16_t src_mask;         /* IPS_SRC_* explicit suspect-origin bitmask (16-bit for L3) */
    uint8_t  from_suffix_div;
    uint8_t  _pad[3];
} IpsStage2Job;

typedef struct {
    uint64_t frame_seq;
    uint64_t ts_ns;
    uint64_t payload_u64;
    double   s2_score;         /* Signed decision_function (< 0 => anomaly; < tau_block_cache => high conf) */
    uint16_t can_id;
    uint16_t src_mask;         /* IPS_SRC_* explicit suspect-origin bitmask (16-bit for L3) */
    uint8_t  verdict;          /* IPS_S2_VERDICT_ALLOW / BLOCK */
    uint8_t  from_suffix_div;
    uint8_t  _pad[2];
} IpsStage2Verdict;

typedef struct {
    uint32_t          cap;      /* Power of 2 */
    uint32_t          mask;
    _Atomic uint32_t  head;     /* Written by producer */
    _Atomic uint32_t  tail;     /* Written by consumer */
    void             *items;
    size_t            elem_size;
} IpsSpscRing;

/* ============================================================================
 * 5. Unified IPS Cache & State Container (Single-Writer SPSC Ownership)
 * ============================================================================ */

typedef struct {
    /* Three partitioned Cache 2 tables + Cache 1 quarantine */
    IpsCacheTable       cache2_allow;
    IpsCacheTable       cache2_block_prefix;
    IpsCacheTable       cache2_block_full;
    IpsCacheTable       cache1_quarantine;

    /* Per-ID temporal state: private authoritative state (Thread 2) + Triple Buffers */
    uint32_t            max_id_slots;
    CanIdTemporalState *authoritative_state; /* Exclusive to Thread 2 (sole writer) */
    CanIdTripleBuf     *triple_bufs;

    /* Thread-1-private immediate suffix-divergence quarantine */
    T1LocalQuarantine   t1_local_quar;

    /* Thread-2-private per-prefix pending Stage-2 job counter */
    T2PendingPrefixTable t2_pending_prefix;

    /* SPSC Rings enforcing strict 3-thread single-writer topology */
    IpsSpscRing         ring_t1_to_t2;
    IpsSpscRing         ring_t2_to_t3;       /* Bounded Stage-2 queue (Q_max) */
    IpsSpscRing         ring_t3_to_t2;
    uint32_t            stage2_q_max;        /* Logical capacity for Fail-Closed backpressure */
    _Atomic uint32_t    stage2_in_flight;    /* Current queued + in-flight count readable by Thread 1 */

    /* Telemetry counters */
    uint64_t            late_s2_state_skips;
    uint64_t            stage2_queue_drops;
    uint64_t            suffix_revocations;
    uint64_t            allow_inserts;
    uint64_t            block_prefix_inserts;
    uint64_t            block_full_inserts;
} IpsC11State;

/* Lifecycle */
IpsC11State *ips_c11_create(
    uint32_t allow_sets,
    uint32_t block_prefix_sets,
    uint32_t block_full_sets,
    uint32_t c1_quar_sets,
    uint32_t stage2_q_max
);
void ips_c11_destroy(IpsC11State *st);
size_t ips_c11_memory_bytes(const IpsC11State *st);

/* --- Thread 1 (Read-Only on shared caches/triple buffers) --- */
IpsLookupResult ips_c11_lookup_allow(
    const IpsC11State *st,
    uint16_t           can_id,
    const uint8_t      d5[5],
    uint64_t           now_ns
);

IpsLookupResult ips_c11_lookup_block_prefix(
    const IpsC11State *st,
    uint16_t           can_id,
    const uint8_t      d5[5],
    uint64_t           now_ns
);

/* Exact 75-bit lookup in Cache2_BLOCK_FULL (hash selects set; full 75b compared!). */
IpsLookupResult ips_c11_lookup_block_full(
    const IpsC11State *st,
    uint16_t           can_id,
    const uint8_t      d8[8],
    uint64_t           now_ns
);

IpsLookupResult ips_c11_lookup_quarantine(
    const IpsC11State *st,
    uint16_t           can_id,
    const uint8_t      d5[5],
    uint64_t           now_ns
);

/* Thread-1-private immediate suffix-divergence quarantine helpers */
void ips_c11_t1_quarantine_add(IpsC11State *st, uint16_t can_id, const uint8_t d5[5], uint64_t expires_ns);
int  ips_c11_t1_quarantine_check(const IpsC11State *st, uint16_t can_id, const uint8_t d5[5], uint64_t now_ns);
void ips_c11_t1_quarantine_clear_key(IpsC11State *st, uint16_t can_id, const uint8_t d5[5]);

/* Lock-free O(1) reader for SPSC Triple Buffer (Thread 1 only) */
const CanIdTemporalState *ips_c11_t1_read_temporal(IpsC11State *st, uint32_t id_slot);

/* Stage-2 queue saturation & atomic slot reservation (guarantees in_flight <= Q_max across all rings) */
int ips_c11_is_stage2_full(const IpsC11State *st);
uint32_t ips_c11_stage2_in_flight(const IpsC11State *st);
int ips_c11_try_reserve_stage2_slot(IpsC11State *st);
void ips_c11_release_stage2_slot(IpsC11State *st);

/* Test helper: simulate active writer (odd seq_ver) on a set's way 0 to verify fail-closed on contention */
void ips_c11_test_set_slot_contended(
    IpsC11State *st,
    int32_t      table_kind, /* 0=ALLOW, 1=BLOCK_PREFIX, 2=BLOCK_FULL, 3=QUARANTINE */
    uint16_t     can_id,
    const uint8_t d8[8],
    int          make_odd
);

/* --- Thread 2 (Sole Writer to all shared tables & authoritative temporal state) --- */
void ips_c11_t2_insert_allow(
    IpsC11State   *st,
    uint16_t       can_id,
    const uint8_t  d5[5],
    const uint8_t  d3_suffix[3],
    uint64_t       expires_ns,
    uint64_t       committed_seq,
    uint16_t       uses_left,
    uint64_t       now_ns
);

void ips_c11_t2_revoke_allow(IpsC11State *st, uint16_t can_id, const uint8_t d5[5]);

void ips_c11_t2_insert_block_prefix(
    IpsC11State   *st,
    uint16_t       can_id,
    const uint8_t  d5[5],
    uint64_t       expires_ns,
    uint64_t       committed_seq,
    uint16_t       uses_left,
    uint64_t       now_ns
);

/* Inserts full 75-bit signature (11b CAN_ID + 64b payload) into Cache2_BLOCK_FULL. */
void ips_c11_t2_insert_block_full(
    IpsC11State   *st,
    uint16_t       can_id,
    const uint8_t  d8[8],
    uint64_t       expires_ns,
    uint64_t       committed_seq,
    uint16_t       uses_left,
    uint64_t       now_ns
);

void ips_c11_t2_set_quarantine(
    IpsC11State   *st,
    uint16_t       can_id,
    const uint8_t  d5[5],
    uint8_t        state_code,
    uint64_t       expires_ns,
    uint64_t       seq,
    uint64_t       now_ns
);

void ips_c11_t2_clear_quarantine(IpsC11State *st, uint16_t can_id, const uint8_t d5[5]);

/* Thread-2-private per-prefix pending Stage-2 counter (clears quarantine ONLY when count hits 0) */
uint32_t ips_c11_t2_pending_prefix_inc(IpsC11State *st, uint16_t can_id, const uint8_t d5[5]);
uint32_t ips_c11_t2_pending_prefix_dec_and_clear(IpsC11State *st, uint16_t can_id, const uint8_t d5[5]);

/* Test helper: corrupt only the generation tag in uses_rem to prove generation-bound CAS aborts */
void ips_c11_test_bump_uses_generation(
    IpsC11State  *st,
    int32_t       table_kind,
    uint16_t      can_id,
    const uint8_t d8[8]
);

/* Monotonic temporal commit on authoritative_state[id_slot] + SPSC Triple Buffer publish.
 * Returns 1 if committed (seq > last_committed_seq), 0 if skipped (increments late_s2_state_skips). */
int ips_c11_t2_commit_temporal(
    IpsC11State   *st,
    uint32_t       id_slot,
    uint64_t       frame_seq,
    uint64_t       ts_ns,
    const uint8_t  payload_8[8]
);

void ips_c11_t2_set_pending_count(IpsC11State *st, uint32_t id_slot, uint16_t pending_count);

/* SPSC Ring Push / Pop primitives */
int ips_spsc_push(IpsSpscRing *r, const void *item);
int ips_spsc_pop(IpsSpscRing *r, void *out_item);

/* Nanosecond lookup microbenchmark (CLOCK_MONOTONIC_RAW) */
uint64_t ips_c11_bench_lookups_ns(
    IpsC11State   *st,
    const uint16_t *can_ids,
    const uint8_t  *payloads_8,
    int32_t         n_samples,
    int32_t         table_kind, /* 0=ALLOW, 1=BLOCK_PREFIX, 2=BLOCK_FULL_75B, 3=TRIPLE_BUF */
    uint64_t       *out_lat_ns
);

#ifdef __cplusplus
}
#endif

#endif /* CAN_IPS_V2_IPS_CACHES_C11_H */
