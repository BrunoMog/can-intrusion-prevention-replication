#define _POSIX_C_SOURCE 200809L

#include "ips_caches_c11.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t now_monotonic_raw_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint32_t hash_prefix51_set(uint64_t key51, uint32_t set_mask) {
    return (uint32_t)(splitmix64(key51) & (uint64_t)set_mask);
}

static inline uint32_t hash_full75_set(uint16_t can_id, uint64_t payload_u64, uint32_t set_mask) {
    uint64_t mixed = payload_u64 ^ ((uint64_t)(can_id & 0x7FFu) * 0x9E3779B97F4A7C15ULL);
    return (uint32_t)(splitmix64(mixed) & (uint64_t)set_mask);
}

static uint32_t next_pow2(uint32_t v) {
    if (v <= 1u) return 1u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static void *alloc_aligned64(size_t bytes) {
    size_t padded = ((bytes + 63u) / 64u) * 64u;
    if (padded == 0) padded = 64u;
    void *p = aligned_alloc(64, padded);
    if (p) memset(p, 0, padded);
    return p;
}

/* ============================================================================
 * Boehm C11 Atomic-Word Seqlock Primitives (Zero Data Race / Zero UB)
 * ============================================================================ */

/* Write slot words + generation-tagged uses_rem + ref_bit strictly INSIDE odd seq_ver window!
 * Packing `(gen16 << 16) | uses_left` into `_Atomic uint32_t uses_rem` guarantees that Thread 1
 * can NEVER consume a quota belonging to a newer slot generation. */
static inline void seqlock_write_slot_with_quota(
    IpsAtomicSlot32  *slot,
    _Atomic uint32_t *uses_cell,
    _Atomic uint8_t  *ref_cell,
    const uint32_t    w[7],
    uint16_t          uses_left,
    uint8_t           ref_val
) {
    uint32_t v = atomic_load_explicit(&slot->seq_ver, memory_order_relaxed);
    uint32_t v_even_next = v + 2u;
    uint16_t gen16 = (uint16_t)((v_even_next >> 1) & 0xFFFFu);
    atomic_store_explicit(&slot->seq_ver, v + 1u, memory_order_release);
    for (size_t j = 0; j < 7u; j++) {
        atomic_store_explicit(&slot->words[j], w[j], memory_order_release);
    }
    atomic_store_explicit(
        uses_cell,
        (((uint32_t)gen16) << 16) | (uint32_t)uses_left,
        memory_order_release
    );
    atomic_store_explicit(ref_cell, ref_val, memory_order_relaxed);
    atomic_store_explicit(&slot->seq_ver, v_even_next, memory_order_release);
}

static inline int seqlock_read_slot(
    const IpsAtomicSlot32 *slot,
    uint32_t               out_w[7],
    uint16_t              *out_gen16
) {
    for (int attempt = 0; attempt < 2; attempt++) {
        uint32_t v1 = atomic_load_explicit(&slot->seq_ver, memory_order_acquire);
        if (v1 & 1u) {
            continue;
        }
        for (size_t j = 0; j < 7u; j++) {
            out_w[j] = atomic_load_explicit(&slot->words[j], memory_order_acquire);
        }
        uint32_t v2 = atomic_load_explicit(&slot->seq_ver, memory_order_acquire);
        if (v1 == v2) {
            *out_gen16 = (uint16_t)((v1 >> 1) & 0xFFFFu);
            return 1;
        }
    }
    return 0;
}

/* Pack / Unpack 51-bit prefix slots (ALLOW, BLOCK_PREFIX, Cache1 Quarantine) */
static inline void pack_prefix_words(
    uint64_t key51,
    uint8_t  valid,
    uint8_t  ref_bit,
    uint8_t  state_code,
    uint32_t suffix_u24,
    uint16_t uses_left,
    uint64_t expires_ns,
    uint64_t committed_seq,
    uint32_t w[7]
) {
    w[0] = (uint32_t)(key51 & 0xFFFFFFFFULL);
    w[1] = (uint32_t)((key51 >> 32) & 0x7FFFFULL)
         | (((uint32_t)(valid & 1u)) << 19)
         | (((uint32_t)(ref_bit & 1u)) << 20)
         | (((uint32_t)(state_code & 0x07u)) << 21)
         | (((suffix_u24 >> 16) & 0xFFu) << 24);
    w[2] = (suffix_u24 & 0xFFFFu) | (((uint32_t)uses_left) << 16);
    w[3] = (uint32_t)(expires_ns & 0xFFFFFFFFULL);
    w[4] = (uint32_t)(expires_ns >> 32);
    w[5] = (uint32_t)(committed_seq & 0xFFFFFFFFULL);
    w[6] = (uint32_t)(committed_seq >> 32);
}

static inline uint64_t unpack_prefix_key51(const uint32_t w[7]) {
    return ((uint64_t)w[0]) | (((uint64_t)(w[1] & 0x7FFFFu)) << 32);
}

static inline uint8_t unpack_prefix_valid(const uint32_t w[7]) {
    return (uint8_t)((w[1] >> 19) & 1u);
}

static inline uint8_t unpack_prefix_ref(const uint32_t w[7]) {
    return (uint8_t)((w[1] >> 20) & 1u);
}

static inline uint8_t unpack_prefix_state(const uint32_t w[7]) {
    return (uint8_t)((w[1] >> 21) & 0x07u);
}

static inline uint32_t unpack_prefix_suffix24(const uint32_t w[7]) {
    return (w[2] & 0xFFFFu) | (((w[1] >> 24) & 0xFFu) << 16);
}

static inline uint16_t unpack_prefix_uses(const uint32_t w[7]) {
    return (uint16_t)(w[2] >> 16);
}

static inline uint64_t unpack_u64_pair(uint32_t lo, uint32_t hi) {
    return ((uint64_t)lo) | (((uint64_t)hi) << 32);
}

/* Pack / Unpack 75-bit full-frame slots (Cache2_BLOCK_FULL) */
static inline void pack_full75_words(
    uint16_t can_id,
    uint64_t payload_u64,
    uint8_t  valid,
    uint8_t  ref_bit,
    uint16_t uses_left,
    uint64_t expires_ns,
    uint64_t committed_seq,
    uint32_t w[7]
) {
    w[0] = (uint32_t)(payload_u64 & 0xFFFFFFFFULL);
    w[1] = (uint32_t)(payload_u64 >> 32);
    w[2] = ((uint32_t)(can_id & 0x7FFu))
         | (((uint32_t)(valid & 1u)) << 11)
         | (((uint32_t)(ref_bit & 1u)) << 12)
         | (((uint32_t)uses_left) << 16);
    w[3] = (uint32_t)(expires_ns & 0xFFFFFFFFULL);
    w[4] = (uint32_t)(expires_ns >> 32);
    w[5] = (uint32_t)(committed_seq & 0xFFFFFFFFULL);
    w[6] = (uint32_t)(committed_seq >> 32);
}

/* ============================================================================
 * Table & SPSC Ring Allocation Helpers
 * ============================================================================ */

static int cache_table_init(IpsCacheTable *tbl, uint32_t req_sets) {
    uint32_t sets = next_pow2(req_sets > 0u ? req_sets : 16u);
    size_t n_slots = (size_t)sets * IPS_CACHE_WAYS;
    tbl->num_sets = sets;
    tbl->set_mask = sets - 1u;
    tbl->slots = (IpsAtomicSlot32 *)alloc_aligned64(n_slots * sizeof(IpsAtomicSlot32));
    tbl->ref_bits = (_Atomic uint8_t *)alloc_aligned64(n_slots * sizeof(_Atomic uint8_t));
    tbl->uses_rem = (_Atomic uint32_t *)alloc_aligned64(n_slots * sizeof(_Atomic uint32_t));
    tbl->clock_hands = (uint8_t *)calloc(sets, sizeof(uint8_t));
    if (!tbl->slots || !tbl->ref_bits || !tbl->uses_rem || !tbl->clock_hands) {
        free(tbl->slots);
        free(tbl->ref_bits);
        free(tbl->uses_rem);
        free(tbl->clock_hands);
        tbl->slots = NULL;
        tbl->ref_bits = NULL;
        tbl->uses_rem = NULL;
        tbl->clock_hands = NULL;
        return 0;
    }
    for (size_t i = 0; i < n_slots; i++) {
        atomic_init(&tbl->slots[i].seq_ver, 0u);
        for (size_t j = 0; j < 7u; j++) {
            atomic_init(&tbl->slots[i].words[j], 0u);
        }
        atomic_init(&tbl->ref_bits[i], 0u);
        atomic_init(&tbl->uses_rem[i], 0u);
    }
    return 1;
}

static void cache_table_free(IpsCacheTable *tbl) {
    free(tbl->slots);
    free(tbl->ref_bits);
    free(tbl->uses_rem);
    free(tbl->clock_hands);
    tbl->slots = NULL;
    tbl->ref_bits = NULL;
    tbl->uses_rem = NULL;
    tbl->clock_hands = NULL;
}

static int spsc_ring_init(IpsSpscRing *r, uint32_t req_cap, size_t elem_size) {
    uint32_t cap = next_pow2(req_cap < 4u ? 4u : req_cap);
    r->cap = cap;
    r->mask = cap - 1u;
    r->elem_size = elem_size;
    r->items = alloc_aligned64((size_t)cap * elem_size);
    if (!r->items) return 0;
    atomic_init(&r->head, 0u);
    atomic_init(&r->tail, 0u);
    return 1;
}

static void spsc_ring_free(IpsSpscRing *r) {
    free(r->items);
    r->items = NULL;
}

int ips_spsc_push(IpsSpscRing *r, const void *item) {
    uint32_t head = atomic_load_explicit(&r->head, memory_order_relaxed);
    uint32_t tail = atomic_load_explicit(&r->tail, memory_order_acquire);
    if ((head - tail) >= r->cap) {
        return 0; /* Full */
    }
    uint32_t idx = head & r->mask;
    memcpy((uint8_t *)r->items + (size_t)idx * r->elem_size, item, r->elem_size);
    atomic_store_explicit(&r->head, head + 1u, memory_order_release);
    return 1;
}

int ips_spsc_pop(IpsSpscRing *r, void *out_item) {
    uint32_t tail = atomic_load_explicit(&r->tail, memory_order_relaxed);
    uint32_t head = atomic_load_explicit(&r->head, memory_order_acquire);
    if (tail == head) {
        return 0; /* Empty */
    }
    uint32_t idx = tail & r->mask;
    memcpy(out_item, (const uint8_t *)r->items + (size_t)idx * r->elem_size, r->elem_size);
    atomic_store_explicit(&r->tail, tail + 1u, memory_order_release);
    return 1;
}

/* ============================================================================
 * Lifecycle
 * ============================================================================ */

IpsC11State *ips_c11_create(
    uint32_t allow_sets,
    uint32_t block_prefix_sets,
    uint32_t block_full_sets,
    uint32_t c1_quar_sets,
    uint32_t stage2_q_max
) {
    IpsC11State *st = (IpsC11State *)calloc(1, sizeof(IpsC11State));
    if (!st) return NULL;

    st->max_id_slots = IPS_MAX_CAN_ID_SLOTS;
    st->stage2_q_max = stage2_q_max > 0u ? stage2_q_max : 64u;
    atomic_init(&st->stage2_in_flight, 0u);

    int ok = 1;
    ok &= cache_table_init(&st->cache2_allow, allow_sets);
    ok &= cache_table_init(&st->cache2_block_prefix, block_prefix_sets);
    ok &= cache_table_init(&st->cache2_block_full, block_full_sets);
    ok &= cache_table_init(&st->cache1_quarantine, c1_quar_sets);

    st->authoritative_state = (CanIdTemporalState *)alloc_aligned64(
        (size_t)st->max_id_slots * sizeof(CanIdTemporalState)
    );
    st->triple_bufs = (CanIdTripleBuf *)alloc_aligned64(
        (size_t)st->max_id_slots * sizeof(CanIdTripleBuf)
    );
    ok &= (st->authoritative_state != NULL && st->triple_bufs != NULL);

    uint32_t ring_cap = next_pow2(st->stage2_q_max * 2u);
    ok &= spsc_ring_init(&st->ring_t1_to_t2, ring_cap, sizeof(IpsEventT1ToT2));
    ok &= spsc_ring_init(&st->ring_t2_to_t3, ring_cap, sizeof(IpsStage2Job));
    ok &= spsc_ring_init(&st->ring_t3_to_t2, ring_cap, sizeof(IpsStage2Verdict));

    if (!ok) {
        ips_c11_destroy(st);
        return NULL;
    }

    /* Initialize disjoint Triple Buffer indices: write=0, ready=1 (no new data), read=2 */
    for (uint32_t i = 0; i < st->max_id_slots; i++) {
        st->triple_bufs[i].write_idx = 0u;
        atomic_init(&st->triple_bufs[i].ready_idx, 1u);
        st->triple_bufs[i].read_idx = 2u;
    }
    return st;
}

void ips_c11_destroy(IpsC11State *st) {
    if (!st) return;
    cache_table_free(&st->cache2_allow);
    cache_table_free(&st->cache2_block_prefix);
    cache_table_free(&st->cache2_block_full);
    cache_table_free(&st->cache1_quarantine);
    free(st->authoritative_state);
    free(st->triple_bufs);
    spsc_ring_free(&st->ring_t1_to_t2);
    spsc_ring_free(&st->ring_t2_to_t3);
    spsc_ring_free(&st->ring_t3_to_t2);
    free(st);
}

static size_t table_bytes(const IpsCacheTable *tbl) {
    size_t n_slots = (size_t)tbl->num_sets * IPS_CACHE_WAYS;
    return n_slots * sizeof(IpsAtomicSlot32)
         + n_slots * sizeof(_Atomic uint8_t)
         + n_slots * sizeof(_Atomic uint32_t)
         + (size_t)tbl->num_sets * sizeof(uint8_t);
}

size_t ips_c11_memory_bytes(const IpsC11State *st) {
    if (!st) return 0u;
    return sizeof(IpsC11State)
         + table_bytes(&st->cache2_allow)
         + table_bytes(&st->cache2_block_prefix)
         + table_bytes(&st->cache2_block_full)
         + table_bytes(&st->cache1_quarantine)
         + (size_t)st->max_id_slots * sizeof(CanIdTemporalState)
         + (size_t)st->max_id_slots * sizeof(CanIdTripleBuf)
         + (size_t)st->ring_t1_to_t2.cap * st->ring_t1_to_t2.elem_size
         + (size_t)st->ring_t2_to_t3.cap * st->ring_t2_to_t3.elem_size
         + (size_t)st->ring_t3_to_t2.cap * st->ring_t3_to_t2.elem_size;
}

/* ============================================================================
 * Thread 1 Lookups (Read-Only, Lock-Free Atomic-Word Seqlock)
 * ============================================================================ */

/* Generation-bound lock-free atomic quota decrement:
 *   returns  1 if generation matches AND quota > 0 (atomically decremented),
 *   returns  0 if generation matches AND quota == 0 (exhausted),
 *   returns -1 if generation diverged (concurrent replacement -> reader MUST NOT consume & flags contended!). */
static inline int consume_slot_use_gen(
    _Atomic uint32_t *uses_cell,
    uint16_t          expected_gen16,
    uint16_t         *out_rem
) {
    uint32_t cur = atomic_load_explicit(uses_cell, memory_order_acquire);
    for (;;) {
        uint16_t cur_gen = (uint16_t)(cur >> 16);
        if (cur_gen != expected_gen16) {
            *out_rem = 0u;
            return -1; /* Generation mismatch: slot concurrently replaced! */
        }
        uint16_t cur_u = (uint16_t)(cur & 0xFFFFu);
        if (cur_u == 0u) {
            *out_rem = 0u;
            return 0; /* Exhausted */
        }
        uint32_t next_v = (((uint32_t)expected_gen16) << 16) | (uint32_t)(cur_u - 1u);
        if (atomic_compare_exchange_weak_explicit(
                uses_cell, &cur, next_v, memory_order_acq_rel, memory_order_acquire)) {
            *out_rem = (uint16_t)(cur_u - 1u);
            return 1;
        }
    }
}

static IpsLookupResult lookup_prefix_table(
    const IpsCacheTable *tbl,
    uint16_t             can_id,
    const uint8_t        d5[5],
    uint64_t             now_ns,
    int                  consume_use
) {
    IpsLookupResult res;
    memset(&res, 0, sizeof(res));

    uint64_t key51 = ips_pack_prefix51(can_id, d5);
    uint32_t set_idx = hash_prefix51_set(key51, tbl->set_mask);
    size_t base_idx = (size_t)set_idx * IPS_CACHE_WAYS;
    const IpsAtomicSlot32 *base = tbl->slots + base_idx;

    uint32_t w[7];
    uint16_t gen16 = 0u;
    for (uint32_t way = 0; way < IPS_CACHE_WAYS; way++) {
        if (!seqlock_read_slot(&base[way], w, &gen16)) {
            res.contended = 1u;
            continue;
        }
        if (!unpack_prefix_valid(w)) continue;
        if (unpack_prefix_key51(w) != key51) continue;

        uint64_t exp_ns = unpack_u64_pair(w[3], w[4]);
        if (now_ns > exp_ns) continue; /* Lazy TTL expiration */

        size_t sidx = base_idx + (size_t)way;
        uint16_t rem_u = 0u;
        if (consume_use) {
            int cr = consume_slot_use_gen(&tbl->uses_rem[sidx], gen16, &rem_u);
            if (cr < 0) {
                res.contended = 1u;
                continue; /* Replaced concurrently: never consume newer entry's quota! */
            }
            if (cr == 0) {
                continue; /* Exhausted uses_left quota */
            }
        } else {
            uint32_t cur_v = atomic_load_explicit(&tbl->uses_rem[sidx], memory_order_acquire);
            if ((uint16_t)(cur_v >> 16) != gen16) {
                res.contended = 1u;
                continue;
            }
            rem_u = (uint16_t)(cur_v & 0xFFFFu);
        }

        /* Mark Clock second-chance bit atomically (zero data race in ISO C11) */
        atomic_store_explicit(&tbl->ref_bits[sidx], 1u, memory_order_relaxed);

        res.hit = 1u;
        res.contended = 0u;
        res.state_code = unpack_prefix_state(w);
        res.suffix_u24 = unpack_prefix_suffix24(w);
        res.uses_left = rem_u;
        res.expires_ns = exp_ns;
        res.committed_seq = unpack_u64_pair(w[5], w[6]);
        return res;
    }
    return res;
}

IpsLookupResult ips_c11_lookup_allow(
    const IpsC11State *st,
    uint16_t           can_id,
    const uint8_t      d5[5],
    uint64_t           now_ns
) {
    return lookup_prefix_table(&st->cache2_allow, can_id, d5, now_ns, 1);
}

IpsLookupResult ips_c11_lookup_block_prefix(
    const IpsC11State *st,
    uint16_t           can_id,
    const uint8_t      d5[5],
    uint64_t           now_ns
) {
    return lookup_prefix_table(&st->cache2_block_prefix, can_id, d5, now_ns, 1);
}

IpsLookupResult ips_c11_lookup_quarantine(
    const IpsC11State *st,
    uint16_t           can_id,
    const uint8_t      d5[5],
    uint64_t           now_ns
) {
    return lookup_prefix_table(&st->cache1_quarantine, can_id, d5, now_ns, 0);
}

IpsLookupResult ips_c11_lookup_block_full(
    const IpsC11State *st,
    uint16_t           can_id,
    const uint8_t      d8[8],
    uint64_t           now_ns
) {
    IpsLookupResult res;
    memset(&res, 0, sizeof(res));

    uint16_t id11 = (uint16_t)(can_id & 0x7FFu);
    uint64_t pay64 = ips_pack_payload64(d8);
    uint32_t set_idx = hash_full75_set(id11, pay64, st->cache2_block_full.set_mask);
    size_t base_idx = (size_t)set_idx * IPS_CACHE_WAYS;
    const IpsAtomicSlot32 *base = st->cache2_block_full.slots + base_idx;

    uint32_t w[7];
    uint16_t gen16 = 0u;
    for (uint32_t way = 0; way < IPS_CACHE_WAYS; way++) {
        if (!seqlock_read_slot(&base[way], w, &gen16)) {
            res.contended = 1u;
            continue;
        }
        uint8_t valid = (uint8_t)((w[2] >> 11) & 1u);
        if (!valid) continue;

        /* MANDATORY EXACT 75-BIT COMPARISON (11b CAN_ID + 64b payload) */
        uint16_t slot_id = (uint16_t)(w[2] & 0x7FFu);
        uint64_t slot_pay = unpack_u64_pair(w[0], w[1]);
        if (slot_id != id11 || slot_pay != pay64) continue;

        uint64_t exp_ns = unpack_u64_pair(w[3], w[4]);
        if (now_ns > exp_ns) continue;

        size_t sidx = base_idx + (size_t)way;
        uint16_t rem_u = 0u;
        int cr = consume_slot_use_gen(&st->cache2_block_full.uses_rem[sidx], gen16, &rem_u);
        if (cr < 0) {
            res.contended = 1u;
            continue;
        }
        if (cr == 0) {
            continue; /* Exhausted uses_left quota */
        }

        atomic_store_explicit(&st->cache2_block_full.ref_bits[sidx], 1u, memory_order_relaxed);

        res.hit = 1u;
        res.contended = 0u;
        res.uses_left = rem_u;
        res.expires_ns = exp_ns;
        res.committed_seq = unpack_u64_pair(w[5], w[6]);
        return res;
    }
    return res;
}

/* Thread-1-private immediate quarantine (zero sharing, zero race window) */
void ips_c11_t1_quarantine_add(IpsC11State *st, uint16_t can_id, const uint8_t d5[5], uint64_t expires_ns) {
    uint64_t k = ips_pack_prefix51(can_id, d5);
    T1LocalQuarantine *q = &st->t1_local_quar;
    for (uint32_t i = 0; i < IPS_T1_LOCAL_QUAR_CAP; i++) {
        if (q->key_prefix51[i] == k && q->expires_ns[i] > 0u) {
            q->expires_ns[i] = expires_ns;
            return;
        }
    }
    uint32_t slot = q->cursor & (IPS_T1_LOCAL_QUAR_CAP - 1u);
    q->key_prefix51[slot] = k;
    q->expires_ns[slot] = expires_ns;
    q->cursor++;
}

int ips_c11_t1_quarantine_check(const IpsC11State *st, uint16_t can_id, const uint8_t d5[5], uint64_t now_ns) {
    uint64_t k = ips_pack_prefix51(can_id, d5);
    const T1LocalQuarantine *q = &st->t1_local_quar;
    for (uint32_t i = 0; i < IPS_T1_LOCAL_QUAR_CAP; i++) {
        if (q->expires_ns[i] >= now_ns && q->expires_ns[i] > 0u && q->key_prefix51[i] == k) {
            return 1;
        }
    }
    return 0;
}

void ips_c11_t1_quarantine_clear_key(IpsC11State *st, uint16_t can_id, const uint8_t d5[5]) {
    uint64_t k = ips_pack_prefix51(can_id, d5);
    T1LocalQuarantine *q = &st->t1_local_quar;
    for (uint32_t i = 0; i < IPS_T1_LOCAL_QUAR_CAP; i++) {
        if (q->key_prefix51[i] == k) {
            q->expires_ns[i] = 0u;
        }
    }
}

/* Thread-1 O(1) lock-free SPSC Triple Buffer read (zero retries, zero data race) */
const CanIdTemporalState *ips_c11_t1_read_temporal(IpsC11State *st, uint32_t id_slot) {
    if (id_slot >= st->max_id_slots) return NULL;
    CanIdTripleBuf *tb = &st->triple_bufs[id_slot];
    uint8_t cur = atomic_load_explicit(&tb->ready_idx, memory_order_relaxed);
    if (cur & 0x80u) {
        uint8_t got = atomic_exchange_explicit(&tb->ready_idx, tb->read_idx, memory_order_acq_rel);
        tb->read_idx = (uint8_t)(got & 0x03u);
    }
    return &tb->buf[tb->read_idx];
}

int ips_c11_is_stage2_full(const IpsC11State *st) {
    return atomic_load_explicit(&st->stage2_in_flight, memory_order_acquire) >= st->stage2_q_max ? 1 : 0;
}

uint32_t ips_c11_stage2_in_flight(const IpsC11State *st) {
    return atomic_load_explicit(&st->stage2_in_flight, memory_order_acquire);
}

int ips_c11_try_reserve_stage2_slot(IpsC11State *st) {
    uint32_t cur = atomic_load_explicit(&st->stage2_in_flight, memory_order_acquire);
    while (cur < st->stage2_q_max) {
        if (atomic_compare_exchange_weak_explicit(
                &st->stage2_in_flight, &cur, cur + 1u, memory_order_acq_rel, memory_order_acquire)) {
            return 1;
        }
    }
    return 0;
}

void ips_c11_release_stage2_slot(IpsC11State *st) {
    uint32_t cur = atomic_load_explicit(&st->stage2_in_flight, memory_order_acquire);
    while (cur > 0u) {
        if (atomic_compare_exchange_weak_explicit(
                &st->stage2_in_flight, &cur, cur - 1u, memory_order_acq_rel, memory_order_acquire)) {
            return;
        }
    }
}

void ips_c11_test_set_slot_contended(
    IpsC11State  *st,
    int32_t       table_kind,
    uint16_t      can_id,
    const uint8_t d8[8],
    int           make_odd
) {
    IpsCacheTable *tbl = NULL;
    uint32_t set_idx = 0u;
    if (table_kind == 0) {
        tbl = &st->cache2_allow;
        set_idx = hash_prefix51_set(ips_pack_prefix51(can_id, d8), tbl->set_mask);
    } else if (table_kind == 1) {
        tbl = &st->cache2_block_prefix;
        set_idx = hash_prefix51_set(ips_pack_prefix51(can_id, d8), tbl->set_mask);
    } else if (table_kind == 2) {
        tbl = &st->cache2_block_full;
        set_idx = hash_full75_set((uint16_t)(can_id & 0x7FFu), ips_pack_payload64(d8), tbl->set_mask);
    } else {
        tbl = &st->cache1_quarantine;
        set_idx = hash_prefix51_set(ips_pack_prefix51(can_id, d8), tbl->set_mask);
    }
    IpsAtomicSlot32 *slot = &tbl->slots[(size_t)set_idx * IPS_CACHE_WAYS];
    uint32_t v = atomic_load_explicit(&slot->seq_ver, memory_order_relaxed);
    if (make_odd) {
        atomic_store_explicit(&slot->seq_ver, (v | 1u), memory_order_release);
    } else {
        atomic_store_explicit(&slot->seq_ver, (v & ~1u) + 2u, memory_order_release);
    }
}

void ips_c11_test_bump_uses_generation(
    IpsC11State  *st,
    int32_t       table_kind,
    uint16_t      can_id,
    const uint8_t d8[8]
) {
    IpsCacheTable *tbl = NULL;
    uint32_t set_idx = 0u;
    if (table_kind == 0) {
        tbl = &st->cache2_allow;
        set_idx = hash_prefix51_set(ips_pack_prefix51(can_id, d8), tbl->set_mask);
    } else if (table_kind == 1) {
        tbl = &st->cache2_block_prefix;
        set_idx = hash_prefix51_set(ips_pack_prefix51(can_id, d8), tbl->set_mask);
    } else if (table_kind == 2) {
        tbl = &st->cache2_block_full;
        set_idx = hash_full75_set((uint16_t)(can_id & 0x7FFu), ips_pack_payload64(d8), tbl->set_mask);
    } else {
        tbl = &st->cache1_quarantine;
        set_idx = hash_prefix51_set(ips_pack_prefix51(can_id, d8), tbl->set_mask);
    }
    size_t base_idx = (size_t)set_idx * IPS_CACHE_WAYS;
    for (uint32_t way = 0; way < IPS_CACHE_WAYS; way++) {
        uint32_t cur = atomic_load_explicit(&tbl->uses_rem[base_idx + way], memory_order_acquire);
        uint16_t new_gen = (uint16_t)(((cur >> 16) + 1u) & 0xFFFFu);
        atomic_store_explicit(
            &tbl->uses_rem[base_idx + way],
            (((uint32_t)new_gen) << 16) | (cur & 0xFFFFu),
            memory_order_release
        );
    }
}

/* ============================================================================
 * Thread 2 Sole-Writer Operations (4-Way Clock Eviction + Authoritative State)
 * ============================================================================ */

static void insert_prefix_table(
    IpsCacheTable *tbl,
    uint16_t       can_id,
    const uint8_t  d5[5],
    uint8_t        state_code,
    uint32_t       suffix_u24,
    uint16_t       uses_left,
    uint64_t       expires_ns,
    uint64_t       committed_seq,
    uint64_t       now_ns
) {
    uint64_t key51 = ips_pack_prefix51(can_id, d5);
    uint32_t set_idx = hash_prefix51_set(key51, tbl->set_mask);
    size_t base_idx = (size_t)set_idx * IPS_CACHE_WAYS;
    IpsAtomicSlot32 *base = tbl->slots + base_idx;

    uint32_t new_w[7];
    pack_prefix_words(key51, 1u, 1u, state_code, suffix_u24, uses_left, expires_ns, committed_seq, new_w);

    /* Pass 1: update existing key in place, or pick first empty/expired/exhausted slot */
    int free_way = -1;
    uint32_t cur_w[7];
    for (uint32_t way = 0; way < IPS_CACHE_WAYS; way++) {
        for (size_t j = 0; j < 7u; j++) {
            cur_w[j] = atomic_load_explicit(&base[way].words[j], memory_order_relaxed);
        }
        uint8_t valid = unpack_prefix_valid(cur_w);
        uint64_t exp = unpack_u64_pair(cur_w[3], cur_w[4]);
        uint16_t u_rem = (uint16_t)(atomic_load_explicit(&tbl->uses_rem[base_idx + way], memory_order_relaxed) & 0xFFFFu);
        if (valid && unpack_prefix_key51(cur_w) == key51) {
            seqlock_write_slot_with_quota(
                &base[way], &tbl->uses_rem[base_idx + way], &tbl->ref_bits[base_idx + way], new_w, uses_left, 1u
            );
            return;
        }
        if ((!valid || now_ns > exp || u_rem == 0u) && free_way < 0) {
            free_way = (int)way;
        }
    }

    if (free_way >= 0) {
        size_t sidx = base_idx + (size_t)free_way;
        seqlock_write_slot_with_quota(&base[free_way], &tbl->uses_rem[sidx], &tbl->ref_bits[sidx], new_w, uses_left, 1u);
        return;
    }

    /* Pass 2: True 4-Way Clock eviction using separate C11 atomic ref_bits (updated on hits!) */
    uint8_t hand = tbl->clock_hands[set_idx] & 0x03u;
    for (uint32_t step = 0; step < IPS_CACHE_WAYS + 1u; step++) {
        size_t sidx = base_idx + (size_t)hand;
        uint8_t ref = atomic_load_explicit(&tbl->ref_bits[sidx], memory_order_relaxed);
        if (!ref || step == IPS_CACHE_WAYS) {
            seqlock_write_slot_with_quota(&base[hand], &tbl->uses_rem[sidx], &tbl->ref_bits[sidx], new_w, uses_left, 1u);
            tbl->clock_hands[set_idx] = (uint8_t)((hand + 1u) & 0x03u);
            return;
        }
        /* Second chance: clear ref_bit atomically without disturbing Seqlock readers */
        atomic_store_explicit(&tbl->ref_bits[sidx], 0u, memory_order_relaxed);
        hand = (uint8_t)((hand + 1u) & 0x03u);
    }
}

static void revoke_prefix_table(IpsCacheTable *tbl, uint16_t can_id, const uint8_t d5[5]) {
    uint64_t key51 = ips_pack_prefix51(can_id, d5);
    uint32_t set_idx = hash_prefix51_set(key51, tbl->set_mask);
    size_t base_idx = (size_t)set_idx * IPS_CACHE_WAYS;
    IpsAtomicSlot32 *base = tbl->slots + base_idx;

    uint32_t cur_w[7];
    uint32_t zero_w[7] = {0, 0, 0, 0, 0, 0, 0};
    for (uint32_t way = 0; way < IPS_CACHE_WAYS; way++) {
        for (size_t j = 0; j < 7u; j++) {
            cur_w[j] = atomic_load_explicit(&base[way].words[j], memory_order_relaxed);
        }
        if (unpack_prefix_valid(cur_w) && unpack_prefix_key51(cur_w) == key51) {
            seqlock_write_slot_with_quota(
                &base[way], &tbl->uses_rem[base_idx + way], &tbl->ref_bits[base_idx + way], zero_w, 0u, 0u
            );
        }
    }
}

void ips_c11_t2_insert_allow(
    IpsC11State   *st,
    uint16_t       can_id,
    const uint8_t  d5[5],
    const uint8_t  d3_suffix[3],
    uint64_t       expires_ns,
    uint64_t       committed_seq,
    uint16_t       uses_left,
    uint64_t       now_ns
) {
    uint32_t suf24 = ips_pack_suffix24(d3_suffix);
    insert_prefix_table(&st->cache2_allow, can_id, d5, 0u, suf24, uses_left, expires_ns, committed_seq, now_ns);
    st->allow_inserts++;
}

void ips_c11_t2_revoke_allow(IpsC11State *st, uint16_t can_id, const uint8_t d5[5]) {
    revoke_prefix_table(&st->cache2_allow, can_id, d5);
    st->suffix_revocations++;
}

void ips_c11_t2_insert_block_prefix(
    IpsC11State   *st,
    uint16_t       can_id,
    const uint8_t  d5[5],
    uint64_t       expires_ns,
    uint64_t       committed_seq,
    uint16_t       uses_left,
    uint64_t       now_ns
) {
    insert_prefix_table(&st->cache2_block_prefix, can_id, d5, 0u, 0u, uses_left, expires_ns, committed_seq, now_ns);
    st->block_prefix_inserts++;
}

void ips_c11_t2_insert_block_full(
    IpsC11State   *st,
    uint16_t       can_id,
    const uint8_t  d8[8],
    uint64_t       expires_ns,
    uint64_t       committed_seq,
    uint16_t       uses_left,
    uint64_t       now_ns
) {
    IpsCacheTable *tbl = &st->cache2_block_full;
    uint16_t id11 = (uint16_t)(can_id & 0x7FFu);
    uint64_t pay64 = ips_pack_payload64(d8);
    uint32_t set_idx = hash_full75_set(id11, pay64, tbl->set_mask);
    size_t base_idx = (size_t)set_idx * IPS_CACHE_WAYS;
    IpsAtomicSlot32 *base = tbl->slots + base_idx;

    uint32_t new_w[7];
    pack_full75_words(id11, pay64, 1u, 1u, uses_left, expires_ns, committed_seq, new_w);

    int free_way = -1;
    uint32_t cur_w[7];
    for (uint32_t way = 0; way < IPS_CACHE_WAYS; way++) {
        for (size_t j = 0; j < 7u; j++) {
            cur_w[j] = atomic_load_explicit(&base[way].words[j], memory_order_relaxed);
        }
        uint8_t valid = (uint8_t)((cur_w[2] >> 11) & 1u);
        uint16_t slot_id = (uint16_t)(cur_w[2] & 0x7FFu);
        uint64_t slot_pay = unpack_u64_pair(cur_w[0], cur_w[1]);
        uint64_t exp = unpack_u64_pair(cur_w[3], cur_w[4]);
        uint16_t u_rem = (uint16_t)(atomic_load_explicit(&tbl->uses_rem[base_idx + way], memory_order_relaxed) & 0xFFFFu);
        if (valid && slot_id == id11 && slot_pay == pay64) {
            seqlock_write_slot_with_quota(
                &base[way], &tbl->uses_rem[base_idx + way], &tbl->ref_bits[base_idx + way], new_w, uses_left, 1u
            );
            st->block_full_inserts++;
            return;
        }
        if ((!valid || now_ns > exp || u_rem == 0u) && free_way < 0) {
            free_way = (int)way;
        }
    }

    if (free_way >= 0) {
        size_t sidx = base_idx + (size_t)free_way;
        seqlock_write_slot_with_quota(&base[free_way], &tbl->uses_rem[sidx], &tbl->ref_bits[sidx], new_w, uses_left, 1u);
        st->block_full_inserts++;
        return;
    }

    uint8_t hand = tbl->clock_hands[set_idx] & 0x03u;
    for (uint32_t step = 0; step < IPS_CACHE_WAYS + 1u; step++) {
        size_t sidx = base_idx + (size_t)hand;
        uint8_t ref = atomic_load_explicit(&tbl->ref_bits[sidx], memory_order_relaxed);
        if (!ref || step == IPS_CACHE_WAYS) {
            seqlock_write_slot_with_quota(&base[hand], &tbl->uses_rem[sidx], &tbl->ref_bits[sidx], new_w, uses_left, 1u);
            tbl->clock_hands[set_idx] = (uint8_t)((hand + 1u) & 0x03u);
            st->block_full_inserts++;
            return;
        }
        atomic_store_explicit(&tbl->ref_bits[sidx], 0u, memory_order_relaxed);
        hand = (uint8_t)((hand + 1u) & 0x03u);
    }
}

void ips_c11_t2_set_quarantine(
    IpsC11State   *st,
    uint16_t       can_id,
    const uint8_t  d5[5],
    uint8_t        state_code,
    uint64_t       expires_ns,
    uint64_t       seq,
    uint64_t       now_ns
) {
    insert_prefix_table(&st->cache1_quarantine, can_id, d5, state_code, 0u, 1u, expires_ns, seq, now_ns);
}

void ips_c11_t2_clear_quarantine(IpsC11State *st, uint16_t can_id, const uint8_t d5[5]) {
    revoke_prefix_table(&st->cache1_quarantine, can_id, d5);
}

uint32_t ips_c11_t2_pending_prefix_inc(IpsC11State *st, uint16_t can_id, const uint8_t d5[5]) {
    uint64_t k = ips_pack_prefix51(can_id, d5);
    T2PendingPrefixTable *t = &st->t2_pending_prefix;
    uint32_t start = (uint32_t)(splitmix64(k) & (IPS_T2_PENDING_PREFIX_CAP - 1u));
    int first_empty = -1;
    for (uint32_t p = 0; p < IPS_T2_PENDING_PREFIX_CAP; p++) {
        uint32_t idx = (start + p) & (IPS_T2_PENDING_PREFIX_CAP - 1u);
        if (t->count[idx] > 0u && t->key_prefix51[idx] == k) {
            if (t->count[idx] < 0xFFFFu) t->count[idx]++;
            return (uint32_t)t->count[idx];
        }
        if (t->count[idx] == 0u && first_empty < 0) {
            first_empty = (int)idx;
        }
    }
    if (first_empty >= 0) {
        t->key_prefix51[first_empty] = k;
        t->count[first_empty] = 1u;
        return 1u;
    }
    return 1u;
}

uint32_t ips_c11_t2_pending_prefix_dec_and_clear(IpsC11State *st, uint16_t can_id, const uint8_t d5[5]) {
    uint64_t k = ips_pack_prefix51(can_id, d5);
    T2PendingPrefixTable *t = &st->t2_pending_prefix;
    uint32_t start = (uint32_t)(splitmix64(k) & (IPS_T2_PENDING_PREFIX_CAP - 1u));
    for (uint32_t p = 0; p < IPS_T2_PENDING_PREFIX_CAP; p++) {
        uint32_t idx = (start + p) & (IPS_T2_PENDING_PREFIX_CAP - 1u);
        if (t->count[idx] > 0u && t->key_prefix51[idx] == k) {
            t->count[idx]--;
            uint32_t rem = (uint32_t)t->count[idx];
            if (rem == 0u) {
                t->key_prefix51[idx] = 0u;
                ips_c11_t2_clear_quarantine(st, can_id, d5);
            }
            return rem;
        }
    }
    ips_c11_t2_clear_quarantine(st, can_id, d5);
    return 0u;
}

int ips_c11_t2_commit_temporal(
    IpsC11State   *st,
    uint32_t       id_slot,
    uint64_t       frame_seq,
    uint64_t       ts_ns,
    const uint8_t  payload_8[8]
) {
    if (id_slot >= st->max_id_slots) return 0;
    CanIdTemporalState *auth = &st->authoritative_state[id_slot];

    /* Monotonic commit rule: never rewind temporal state on late Stage-2 approvals */
    if (frame_seq <= auth->last_committed_seq) {
        st->late_s2_state_skips++;
        return 0;
    }

    if (auth->warmup_count == 0u) {
        for (int b = 0; b < 5; b++) {
            auth->ema_q8[b] = (uint16_t)((uint16_t)payload_8[b] << 8);
        }
        auth->dt_mean_ns = 0u;
        auth->dt_std_ns = 0u;
    } else {
        uint64_t dt = (ts_ns >= auth->last_valid_ns) ? (ts_ns - auth->last_valid_ns) : 0ULL;
        uint32_t dt32 = (dt > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)dt;
        if (auth->warmup_count == 1u) {
            auth->dt_mean_ns = dt32;
            auth->dt_std_ns = dt32 / 4u;
        } else {
            /* Incremental integer EMA (lambda = 1/16) */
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

    /* Publish complete snapshot via SPSC Triple Buffer (preserving authoritative incremental state) */
    CanIdTripleBuf *tb = &st->triple_bufs[id_slot];
    tb->buf[tb->write_idx] = *auth;
    uint8_t prev = atomic_exchange_explicit(
        &tb->ready_idx,
        (uint8_t)(tb->write_idx | 0x80u),
        memory_order_acq_rel
    );
    tb->write_idx = (uint8_t)(prev & 0x03u);
    return 1;
}

void ips_c11_t2_set_pending_count(IpsC11State *st, uint32_t id_slot, uint16_t pending_count) {
    if (id_slot >= st->max_id_slots) return;
    CanIdTemporalState *auth = &st->authoritative_state[id_slot];
    auth->pending_s2_count = pending_count;
    CanIdTripleBuf *tb = &st->triple_bufs[id_slot];
    tb->buf[tb->write_idx] = *auth;
    uint8_t prev = atomic_exchange_explicit(
        &tb->ready_idx,
        (uint8_t)(tb->write_idx | 0x80u),
        memory_order_acq_rel
    );
    tb->write_idx = (uint8_t)(prev & 0x03u);
}

int ips_c11_may_admit_block_prefix_fn(uint16_t src_mask) {
    return ips_c11_may_admit_block_prefix(src_mask);
}

/* ============================================================================
 * Nanosecond Lookup Microbenchmark (CLOCK_MONOTONIC_RAW)
 * ============================================================================ */

uint64_t ips_c11_bench_lookups_ns(
    IpsC11State    *st,
    const uint16_t *can_ids,
    const uint8_t  *payloads_8,
    int32_t         n_samples,
    int32_t         table_kind,
    uint64_t       *out_lat_ns
) {
    volatile uint64_t sink = 0u;
    const uint64_t now_ns = 1000000ULL;

    for (int32_t i = 0; i < n_samples; i++) {
        uint16_t cid = can_ids[i];
        const uint8_t *p = payloads_8 + (size_t)i * 8u;
        uint64_t t0 = now_monotonic_raw_ns();
        if (table_kind == 0) {
            IpsLookupResult r = ips_c11_lookup_allow(st, cid, p, now_ns);
            sink += r.hit + r.suffix_u24;
        } else if (table_kind == 1) {
            IpsLookupResult r = ips_c11_lookup_block_prefix(st, cid, p, now_ns);
            sink += r.hit;
        } else if (table_kind == 2) {
            IpsLookupResult r = ips_c11_lookup_block_full(st, cid, p, now_ns);
            sink += r.hit;
        } else {
            const CanIdTemporalState *ts = ips_c11_t1_read_temporal(st, (uint32_t)(cid & 0x7Fu));
            sink += ts ? ts->last_committed_seq : 0u;
        }
        uint64_t t1 = now_monotonic_raw_ns();
        out_lat_ns[i] = t1 - t0;
    }
    return (uint64_t)sink;
}
