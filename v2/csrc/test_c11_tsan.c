#define _POSIX_C_SOURCE 200809L

#include "ips_caches_c11.h"
#include "level3_cross_id.h"
#include <math.h>

#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* 3-Thread SPSC Concurrency Stress Test for ThreadSanitizer (TSan) & ASan/UBSan.
 *
 * Verifies under real concurrent execution:
 *   1. Zero C11 data races / UB across Thread 1 (RT Reader), Thread 2 (Sole Writer),
 *      and Thread 3 (Stateless Stage-2 Worker).
 *   2. Exact monotonic temporal state preservation (no torn reads, no lost incremental
 *      warmup_count updates across Triple Buffer swaps).
 *   3. Exact 75-bit key equality in Cache2_BLOCK_FULL (deliberate forced set-collision
 *      test confirming zero false positives on colliding hashes).
 *   4. Suffix-divergence immediate quarantine + bounded Stage-2 queue Fail-Closed.
 */

#define STRESS_FRAMES 200000

typedef struct {
    IpsC11State     *st;
    _Atomic int      t1_done;
    _Atomic int      t2_done;
    uint32_t         t3_spin_iters;
    uint64_t         t1_allow_hits;
    uint64_t         t1_block_full_hits;
    uint64_t         t1_fail_closed;
    uint64_t         t1_ring_full_drops;
    uint64_t         t1_contended_fc;
    uint64_t         t1_torn_errors;
    uint32_t         max_observed_in_flight;
    uint64_t         t2_processed_events;
    uint64_t         t2_processed_verdicts;
    uint64_t         t3_jobs;
} StressCtx;

static void *thread3_stage2_worker(void *arg) {
    StressCtx *ctx = (StressCtx *)arg;
    IpsC11State *st = ctx->st;
    IpsStage2Job job;

    for (;;) {
        if (ips_spsc_pop(&st->ring_t2_to_t3, &job)) {
            ctx->t3_jobs++;
            /* Optional calibrated compute load to force real queue saturation under stress */
            volatile uint32_t acc = 0u;
            for (uint32_t s = 0; s < ctx->t3_spin_iters; s++) {
                acc += (s ^ (uint32_t)job.frame_seq);
            }
            (void)acc;
            IpsStage2Verdict v;
            v.frame_seq = job.frame_seq;
            v.ts_ns = job.ts_ns;
            v.payload_u64 = job.payload_u64;
            v.can_id = job.can_id;
            v.src_mask = job.src_mask;
            v.from_suffix_div = job.from_suffix_div;
            /* Deterministic synthetic Stage-2 rule: suffix byte D7 == 0xEE is malicious */
            uint8_t d7 = (uint8_t)(job.payload_u64 & 0xFFu);
            if (d7 == 0xEEu) {
                v.verdict = IPS_S2_VERDICT_BLOCK;
                v.s2_score = -0.15;
            } else {
                v.verdict = IPS_S2_VERDICT_ALLOW;
                v.s2_score = +0.08;
            }
            while (!ips_spsc_push(&st->ring_t3_to_t2, &v)) {
                /* spin briefly while T2 drains */
            }
        } else if (atomic_load_explicit(&ctx->t2_done, memory_order_acquire)) {
            break;
        }
    }
    return NULL;
}

static void *thread2_state_manager(void *arg) {
    StressCtx *ctx = (StressCtx *)arg;
    IpsC11State *st = ctx->st;
    IpsEventT1ToT2 ev;
    IpsStage2Verdict vd;

    for (;;) {
        int did_work = 0;

        /* Drain Stage-2 verdicts returned by Thread 3 */
        while (ips_spsc_pop(&st->ring_t3_to_t2, &vd)) {
            did_work = 1;
            ctx->t2_processed_verdicts++;
            ips_c11_release_stage2_slot(st);

            uint8_t pay[8];
            for (int b = 0; b < 8; b++) {
                pay[b] = (uint8_t)((vd.payload_u64 >> (56 - 8 * b)) & 0xFFu);
            }
            ips_c11_t2_pending_prefix_dec_and_clear(st, vd.can_id, pay);

            if (vd.verdict == IPS_S2_VERDICT_ALLOW) {
                if (!(vd.src_mask & IPS_SRC_R_DT)) {
                    ips_c11_t2_insert_allow(
                        st, vd.can_id, pay, pay + 5,
                        vd.ts_ns + 100000000ULL, vd.frame_seq, 64u, vd.ts_ns
                    );
                }
                uint32_t slot = (uint32_t)(vd.can_id & 0x7Fu);
                ips_c11_t2_commit_temporal(st, slot, vd.frame_seq, vd.ts_ns, pay);
            } else {
                if (ips_c11_may_admit_block_prefix(vd.src_mask)) {
                    ips_c11_t2_insert_block_prefix(
                        st, vd.can_id, pay,
                        vd.ts_ns + 25000000ULL, vd.frame_seq, 16u, vd.ts_ns
                    );
                } else {
                    /* Suffix-only / cadence / trajectory anomaly: ONLY Cache2_BLOCK_FULL (75-bit) */
                    ips_c11_t2_insert_block_full(
                        st, vd.can_id, pay,
                        vd.ts_ns + 25000000ULL, vd.frame_seq, 16u, vd.ts_ns
                    );
                }
            }
        }

        /* Drain events pushed by Thread 1 (Stage-2 slot was ALREADY reserved atomically by T1!) */
        while (ips_spsc_pop(&st->ring_t1_to_t2, &ev)) {
            did_work = 1;
            ctx->t2_processed_events++;

            uint8_t pay[8];
            for (int b = 0; b < 8; b++) {
                pay[b] = (uint8_t)((ev.payload_u64 >> (56 - 8 * b)) & 0xFFu);
            }

            if (ev.event_type == IPS_EVT_DIRECT_ALLOW) {
                uint32_t slot = (uint32_t)(ev.can_id & 0x7Fu);
                ips_c11_t2_commit_temporal(st, slot, ev.frame_seq, ev.ts_ns, pay);
            } else if (ev.event_type == IPS_EVT_SOFT_SUSPECT || ev.event_type == IPS_EVT_SUFFIX_DIVERGENCE) {
                if (ev.event_type == IPS_EVT_SUFFIX_DIVERGENCE) {
                    ips_c11_t2_revoke_allow(st, ev.can_id, pay);
                    ips_c11_t2_set_quarantine(
                        st, ev.can_id, pay, IPS_C1_PENDING_SUFFIX,
                        ev.ts_ns + 5000000ULL, ev.frame_seq, ev.ts_ns
                    );
                }
                ips_c11_t2_pending_prefix_inc(st, ev.can_id, pay);
                IpsStage2Job job;
                job.frame_seq = ev.frame_seq;
                job.ts_ns = ev.ts_ns;
                job.payload_u64 = ev.payload_u64;
                job.can_id = ev.can_id;
                job.src_mask = ev.src_mask;
                job.from_suffix_div = (ev.event_type == IPS_EVT_SUFFIX_DIVERGENCE) ? 1u : 0u;
                /* Because T1 reserved slot <= Q_max and ring_t2_to_t3 cap >= 2*Q_max, push MUST succeed */
                if (!ips_spsc_push(&st->ring_t2_to_t3, &job)) {
                    ips_c11_t2_pending_prefix_dec_and_clear(st, ev.can_id, pay);
                    ips_c11_release_stage2_slot(st);
                    st->stage2_queue_drops++;
                }
            }
        }

        if (!did_work && atomic_load_explicit(&ctx->t1_done, memory_order_acquire)
            && atomic_load_explicit(&st->stage2_in_flight, memory_order_acquire) == 0u) {
            break;
        }
    }

    atomic_store_explicit(&ctx->t2_done, 1, memory_order_release);
    return NULL;
}

static void test_exact_75bit_no_hash_collision_false_positive(void) {
    /* Force ALL entries into a single set (block_full_sets = 1 -> set_mask = 0)
     * so every key collides on the exact same bucket, verifying 75-bit exact comparison! */
    IpsC11State *st = ips_c11_create(4u, 4u, 1u, 4u, 16u);
    assert(st != NULL);

    uint8_t p1[8] = {0x01, 0x02, 0x03, 0x04, 0x05, 0xAA, 0xBB, 0xCC};
    uint8_t p2[8] = {0x01, 0x02, 0x03, 0x04, 0x05, 0xAA, 0xBB, 0xCD}; /* 1 bit different in D7 */

    ips_c11_t2_insert_block_full(st, 0x123u, p1, 100000ULL, 1u, 10u, 1000ULL);

    /* Exact match: HIT */
    IpsLookupResult r_exact = ips_c11_lookup_block_full(st, 0x123u, p1, 5000ULL);
    assert(r_exact.hit == 1u);

    /* Same payload, different CAN ID (1 bit different in 75-bit key): MUST MISS */
    IpsLookupResult r_diff_id = ips_c11_lookup_block_full(st, 0x124u, p1, 5000ULL);
    assert(r_diff_id.hit == 0u);

    /* Same CAN ID, 1 bit different in D7: MUST MISS */
    IpsLookupResult r_diff_d7 = ips_c11_lookup_block_full(st, 0x123u, p2, 5000ULL);
    assert(r_diff_d7.hit == 0u);

    /* Expired TTL: MUST MISS */
    IpsLookupResult r_exp = ips_c11_lookup_block_full(st, 0x123u, p1, 100001ULL);
    assert(r_exp.hit == 0u);

    ips_c11_destroy(st);
    printf("[PASS] test_exact_75bit_no_hash_collision_false_positive\n");
}

static void test_triple_buffer_incremental_authoritative_state(void) {
    /* Verify producer does NOT lose incremental updates when Triple Buffer swaps back old slot */
    IpsC11State *st = ips_c11_create(4u, 4u, 4u, 4u, 16u);
    assert(st != NULL);

    uint8_t p[8] = {10, 20, 30, 40, 50, 60, 70, 80};
    for (uint64_t seq = 1; seq <= 100; seq++) {
        p[0] = (uint8_t)(seq & 0xFFu);
        int ok = ips_c11_t2_commit_temporal(st, 5u, seq, seq * 10000000ULL, p);
        assert(ok == 1);
        if (seq % 3 == 0) {
            const CanIdTemporalState *snap = ips_c11_t1_read_temporal(st, 5u);
            assert(snap->last_committed_seq == seq);
            assert(snap->warmup_count == (uint16_t)seq);
        }
    }

    /* Late out-of-order seq=50 MUST be skipped and increment late_s2_state_skips */
    int late_ok = ips_c11_t2_commit_temporal(st, 5u, 50u, 500000000ULL, p);
    assert(late_ok == 0);
    assert(st->late_s2_state_skips == 1u);

    const CanIdTemporalState *final_snap = ips_c11_t1_read_temporal(st, 5u);
    assert(final_snap->last_committed_seq == 100u);
    assert(final_snap->warmup_count == 100u);

    ips_c11_destroy(st);
    printf("[PASS] test_triple_buffer_incremental_authoritative_state\n");
}

static void test_uses_left_quota_and_clock_second_chance(void) {
    /* 1. Verify uses_left quota decrements atomically and expires after exact K hits */
    IpsC11State *st = ips_c11_create(1u, 1u, 1u, 1u, 8u);
    assert(st != NULL);

    uint8_t p[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    ips_c11_t2_insert_block_full(st, 0x100u, p, 1000000ULL, 1u, 3u, 100ULL);
    IpsLookupResult r1 = ips_c11_lookup_block_full(st, 0x100u, p, 200ULL);
    IpsLookupResult r2 = ips_c11_lookup_block_full(st, 0x100u, p, 300ULL);
    IpsLookupResult r3 = ips_c11_lookup_block_full(st, 0x100u, p, 400ULL);
    IpsLookupResult r4 = ips_c11_lookup_block_full(st, 0x100u, p, 500ULL);
    assert(r1.hit == 1u && r1.uses_left == 2u);
    assert(r2.hit == 1u && r2.uses_left == 1u);
    assert(r3.hit == 1u && r3.uses_left == 0u);
    assert(r4.hit == 0u); /* Quota exhausted BEFORE TTL! */

    /* 2. Verify Clock eviction preserves recently-hit key via atomic ref_bits */
    uint8_t k0[8] = {0x10, 0, 0, 0, 0, 0, 0, 0};
    uint8_t k1[8] = {0x11, 0, 0, 0, 0, 0, 0, 0};
    uint8_t k2[8] = {0x12, 0, 0, 0, 0, 0, 0, 0};
    uint8_t k3[8] = {0x13, 0, 0, 0, 0, 0, 0, 0};
    uint8_t k4[8] = {0x14, 0, 0, 0, 0, 0, 0, 0};
    uint8_t k5[8] = {0x15, 0, 0, 0, 0, 0, 0, 0};
    /* Fill all 4 ways of the single set (all ref_bits = 1) */
    ips_c11_t2_insert_block_prefix(st, 0x200u, k0, 1000000ULL, 1u, 10u, 100ULL);
    ips_c11_t2_insert_block_prefix(st, 0x201u, k1, 1000000ULL, 2u, 10u, 100ULL);
    ips_c11_t2_insert_block_prefix(st, 0x202u, k2, 1000000ULL, 3u, 10u, 100ULL);
    ips_c11_t2_insert_block_prefix(st, 0x203u, k3, 1000000ULL, 4u, 10u, 100ULL);
    /* Inserting k4 clears ref_bits 0..3 and evicts way 0 (k0); now ways 1,2,3 have ref=0, way 0 (k4) has ref=1, hand=1 */
    ips_c11_t2_insert_block_prefix(st, 0x204u, k4, 1000000ULL, 5u, 10u, 100ULL);
    assert(ips_c11_lookup_block_prefix(st, 0x200u, k0, 200ULL).hit == 0u);
    /* Touch way 1 (k1) via lookup -> MUST set ref_bit[1] = 1 so Clock skips k1 and evicts k2 instead! */
    assert(ips_c11_lookup_block_prefix(st, 0x201u, k1, 200ULL).hit == 1u);
    ips_c11_t2_insert_block_prefix(st, 0x205u, k5, 1000000ULL, 6u, 10u, 100ULL);
    assert(ips_c11_lookup_block_prefix(st, 0x201u, k1, 300ULL).hit == 1u); /* Preserved by Clock second-chance! */
    assert(ips_c11_lookup_block_prefix(st, 0x202u, k2, 300ULL).hit == 0u); /* Evicted instead! */

    /* 3. Verify contended slot explicitly reports contended=1 (never silent miss!) */
    ips_c11_test_set_slot_contended(st, 1, 0x204u, k4, 1);
    IpsLookupResult rc = ips_c11_lookup_block_prefix(st, 0x204u, k4, 300ULL);
    assert(rc.hit == 0u && rc.contended == 1u);
    ips_c11_test_set_slot_contended(st, 1, 0x204u, k4, 0);

    ips_c11_destroy(st);
    printf("[PASS] test_uses_left_quota_and_clock_second_chance\n");
}

static void test_generation_bound_quota_and_c11_contracts(void) {
    IpsC11State *st = ips_c11_create(4u, 4u, 4u, 4u, 64u);
    assert(st != NULL);

    /* 1. Generation-bound uses_rem: mismatched generation MUST abort CAS & signal contended=1! */
    uint8_t p[8] = {0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 1, 2, 3};
    ips_c11_t2_insert_block_full(st, 0x155u, p, 1000000ULL, 1u, 5u, 100ULL);
    ips_c11_test_bump_uses_generation(st, 2, 0x155u, p);
    IpsLookupResult r_gen = ips_c11_lookup_block_full(st, 0x155u, p, 200ULL);
    assert(r_gen.hit == 0u && r_gen.contended == 1u);

    /* 2. C11 explicit uint16_t src_mask contract parity with Python (including IPS_SRC_R_L3) */
    assert(ips_c11_may_admit_block_prefix(IPS_SRC_L0_STATIC) == 1);
    assert(ips_c11_may_admit_block_prefix(IPS_SRC_UNSEEN_ID) == 1);
    assert(ips_c11_may_admit_block_prefix(IPS_SRC_R_DT) == 0);
    assert(ips_c11_may_admit_block_prefix(IPS_SRC_R_L2) == 0);
    assert(ips_c11_may_admit_block_prefix(IPS_SRC_R_L3) == 0);
    assert(ips_c11_may_admit_block_prefix(IPS_SRC_SUFFIX_DIV) == 0);
    assert(ips_c11_may_admit_block_prefix(IPS_SRC_SHADOW_ADMIT) == 0);
    assert(ips_c11_may_admit_block_prefix((uint16_t)(IPS_SRC_L0_STATIC | IPS_SRC_R_DT)) == 0);
    assert(ips_c11_may_admit_block_prefix((uint16_t)(IPS_SRC_L0_STATIC | IPS_SRC_R_L3)) == 0);
    assert(ips_c11_may_admit_block_prefix_fn(IPS_SRC_R_L3) == 0);

    /* 3. C11 T2 per-prefix pending counter keeps quarantine active until ALL jobs finish */
    ips_c11_t2_set_quarantine(st, 0x155u, p, IPS_C1_PENDING_SUFFIX, 1000000ULL, 1u, 100ULL);
    assert(ips_c11_t2_pending_prefix_inc(st, 0x155u, p) == 1u);
    assert(ips_c11_t2_pending_prefix_inc(st, 0x155u, p) == 2u);
    assert(ips_c11_t2_pending_prefix_dec_and_clear(st, 0x155u, p) == 1u);
    assert(ips_c11_lookup_quarantine(st, 0x155u, p, 200ULL).hit == 1u); /* Still active! */
    assert(ips_c11_t2_pending_prefix_dec_and_clear(st, 0x155u, p) == 0u);
    assert(ips_c11_lookup_quarantine(st, 0x155u, p, 200ULL).hit == 0u); /* Now cleared! */

    /* 4. T1LocalQuarantine capacity >= 64 (actually 128) holds 80 distinct active prefixes safely */
    for (uint16_t k = 0; k < 80u; k++) {
        uint8_t pk[5] = {(uint8_t)k, 1, 2, 3, 4};
        ips_c11_t1_quarantine_add(st, 0x200u, pk, 1000000ULL);
    }
    for (uint16_t k = 0; k < 80u; k++) {
        uint8_t pk[5] = {(uint8_t)k, 1, 2, 3, 4};
        assert(ips_c11_t1_quarantine_check(st, 0x200u, pk, 500ULL) == 1);
    }

    ips_c11_destroy(st);
    printf("[PASS] test_generation_bound_quota_and_c11_contracts\n");
}

static void test_3thread_spsc_concurrency_stress(void) {
    /* Use tight Q_max = 8 and heavier T3 compute spin to PROVE real saturation + atomic slot cap! */
    const uint32_t q_max = 8u;
    IpsC11State *st = ips_c11_create(64u, 32u, 64u, 32u, q_max);
    assert(st != NULL);

    StressCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.st = st;
    ctx.t3_spin_iters = 50000u;
    atomic_init(&ctx.t1_done, 0);
    atomic_init(&ctx.t2_done, 0);

    pthread_t th2, th3;
    assert(pthread_create(&th2, NULL, thread2_state_manager, &ctx) == 0);
    assert(pthread_create(&th3, NULL, thread3_stage2_worker, &ctx) == 0);

    uint64_t last_seen_seq[IPS_MAX_CAN_ID_SLOTS];
    memset(last_seen_seq, 0, sizeof(last_seen_seq));

    /* Thread 1 real-time loop */
    for (uint64_t seq = 1; seq <= STRESS_FRAMES; seq++) {
        uint64_t now_ns = seq * 250000ULL;
        uint16_t cid = (uint16_t)(seq % 8u);
        uint8_t pay[8] = {
            (uint8_t)(cid), (uint8_t)((seq / 8u) & 0x03u), (uint8_t)((seq / 128u) & 0xFFu), 0x20u, 0x30u,
            0x40u, 0x50u, (cid == 0u && ((seq / 8u) & 0x03u) == 0u) ? 0xEEu : 0x60u
        };

        uint32_t cur_inflight = ips_c11_stage2_in_flight(st);
        if (cur_inflight > ctx.max_observed_in_flight) ctx.max_observed_in_flight = cur_inflight;
        assert(cur_inflight <= q_max); /* Hard atomic reservation cap invariant! */

        /* Read Triple Buffer & verify strict monotonicity + internal consistency */
        const CanIdTemporalState *snap = ips_c11_t1_read_temporal(st, cid);
        assert(snap != NULL);
        if (snap->last_committed_seq < last_seen_seq[cid]) {
            ctx.t1_torn_errors++;
        }
        if (snap->last_committed_seq > 0u && snap->last_valid_ns != snap->last_committed_seq * 250000ULL) {
            ctx.t1_torn_errors++;
        }
        last_seen_seq[cid] = snap->last_committed_seq;

        /* Phase B1: Check BLOCK_PREFIX (fail-closed on hit OR contention!) */
        IpsLookupResult r_bpref = ips_c11_lookup_block_prefix(st, cid, pay, now_ns);
        if (r_bpref.hit || r_bpref.contended) {
            if (r_bpref.contended) ctx.t1_contended_fc++;
            continue;
        }
        int local_quar = ips_c11_t1_quarantine_check(st, cid, pay, now_ns);
        IpsLookupResult r_quar = ips_c11_lookup_quarantine(st, cid, pay, now_ns);
        int in_quar = local_quar || r_quar.hit || r_quar.contended;
        IpsLookupResult r_allow = ips_c11_lookup_allow(st, cid, pay, now_ns);

        /* Phase B2: Check BLOCK_FULL (75-bit exact; fail-closed on hit OR contention!) */
        IpsLookupResult r_bfull = ips_c11_lookup_block_full(st, cid, pay, now_ns);
        if (r_bfull.hit || r_bfull.contended) {
            if (r_bfull.hit) ctx.t1_block_full_hits++;
            else ctx.t1_contended_fc++;
            continue;
        }

        IpsEventT1ToT2 ev;
        ev.frame_seq = seq;
        ev.ts_ns = now_ns;
        ev.can_id = cid;
        ev.payload_u64 = ips_pack_payload64(pay);
        ev.src_mask = IPS_SRC_NONE;

        if (!in_quar && r_allow.hit) {
            ctx.t1_allow_hits++;
            uint32_t rx_suf = ips_pack_suffix24(pay + 5);
            if (rx_suf != r_allow.suffix_u24) {
                ips_c11_t1_quarantine_add(st, cid, pay, now_ns + 5000000ULL);
                if (!ips_c11_try_reserve_stage2_slot(st)) {
                    ctx.t1_fail_closed++;
                    continue;
                }
                ev.src_mask = IPS_SRC_SUFFIX_DIV;
                ev.event_type = IPS_EVT_SUFFIX_DIVERGENCE;
            } else {
                ev.event_type = IPS_EVT_DIRECT_ALLOW;
            }
        } else if (seq % 2u == 0u || in_quar) {
            if (!ips_c11_try_reserve_stage2_slot(st)) {
                ctx.t1_fail_closed++;
                continue;
            }
            ev.src_mask = in_quar ? IPS_SRC_SUFFIX_DIV : IPS_SRC_R_DT;
            ev.event_type = IPS_EVT_SOFT_SUSPECT;
        } else {
            ev.event_type = IPS_EVT_DIRECT_ALLOW;
        }

        /* Strictly O(1) non-blocking Thread-1 push (ZERO spin-wait in RT path!):
         * - DIRECT_ALLOW: drop async telemetry update on ring full (never stalls T1)
         * - SOFT_SUSPECT / SUFFIX_DIVERGENCE: release reserved S2 slot & Fail-Closed! */
        if (!ips_spsc_push(&st->ring_t1_to_t2, &ev)) {
            if (ev.event_type == IPS_EVT_DIRECT_ALLOW) {
                ctx.t1_ring_full_drops++;
            } else {
                ips_c11_release_stage2_slot(st);
                ctx.t1_fail_closed++;
            }
        }
    }

    atomic_store_explicit(&ctx.t1_done, 1, memory_order_release);
    pthread_join(th2, NULL);
    pthread_join(th3, NULL);

    assert(ctx.t1_torn_errors == 0u);
    assert(ctx.max_observed_in_flight <= q_max);
    assert(ctx.t1_fail_closed > 0u); /* Prove real queue saturation & Fail-Closed triggered! */
    assert(ips_c11_stage2_in_flight(st) == 0u); /* Prove zero leaked reservations! */
    printf(
        "[PASS] test_3thread_spsc_concurrency_stress: frames=%d, torn_errors=%lu, "
        "max_inflight=%u/%u, allow_hits=%lu, block_full_hits=%lu, fail_closed=%lu, "
        "ring_drops=%lu, contended_fc=%lu, s2_jobs=%lu, mem=%.1f KB\n",
        STRESS_FRAMES,
        (unsigned long)ctx.t1_torn_errors,
        ctx.max_observed_in_flight,
        q_max,
        (unsigned long)ctx.t1_allow_hits,
        (unsigned long)ctx.t1_block_full_hits,
        (unsigned long)ctx.t1_fail_closed,
        (unsigned long)ctx.t1_ring_full_drops,
        (unsigned long)ctx.t1_contended_fc,
        (unsigned long)ctx.t3_jobs,
        (double)ips_c11_memory_bytes(st) / 1024.0
    );

    ips_c11_destroy(st);
}

/* ============================================================================
 * T1: Marco 3 C11 Lock-Free PerIdKvTripleBuf + Single-Writer suspect_masked
 *     + Immutable L3CausalSnapshot under 3 Real POSIX Threads (TSan/ASan)
 * ============================================================================ */

typedef struct {
    Level3Engine    *eng_attn;
    Level3Engine    *eng_fifo;
    IpsSpscRing      ring_t1_to_t2;
    IpsSpscRing      ring_t2_to_t3;
    IpsSpscRing      ring_t3_to_t2;
    _Atomic int      t1_done;
    _Atomic int      t2_done;
    uint64_t         t1_evals;
    uint64_t         t1_avail;
    uint64_t         t1_nan_errors;
    uint64_t         t2_commits;
    uint64_t         t2_mono_rejects;
    uint64_t         t3_verdicts;
} L3StressCtx;

typedef struct {
    uint64_t         seq;
    uint64_t         ts_ns;
    int32_t          slot;
    uint8_t          payload[8];
    uint8_t          is_suspect;
    L3CausalSnapshot snap;
} L3StressMsg;

static void *l3_thread3_stage2(void *arg) {
    L3StressCtx *c = (L3StressCtx *)arg;
    L3StressMsg msg;
    while (1) {
        if (ips_spsc_pop(&c->ring_t2_to_t3, &msg)) {
            /* Stage 2 inspects ONLY immutable `msg.snap` — NEVER touches PerIdKVCache! */
            assert(!isnan(msg.snap.r_l3_prefix) && !isinf(msg.snap.r_l3_prefix));
            c->t3_verdicts++;
            while (!ips_spsc_push(&c->ring_t3_to_t2, &msg)) {
                sched_yield();
            }
            continue;
        }
        if (atomic_load_explicit(&c->t2_done, memory_order_acquire)) {
            if (!ips_spsc_pop(&c->ring_t2_to_t3, &msg)) break;
            c->t3_verdicts++;
            while (!ips_spsc_push(&c->ring_t3_to_t2, &msg)) {
                sched_yield();
            }
        } else {
            sched_yield();
        }
    }
    return NULL;
}

static void *l3_thread2_state(void *arg) {
    L3StressCtx *c = (L3StressCtx *)arg;
    L3StressMsg ev, vd;
    while (1) {
        int work = 0;
        while (ips_spsc_pop(&c->ring_t3_to_t2, &vd)) {
            work = 1;
            /* Sole writer: benign Stage-2 approval clears suspect_masked and commits KV */
            int ok = level3_t2_commit_kv(c->eng_attn, vd.slot, vd.seq, vd.ts_ns, vd.payload, 1u);
            level3_t2_commit_kv(c->eng_fifo, vd.slot, vd.seq, vd.ts_ns, vd.payload, 1u);
            if (ok) c->t2_commits++;
            else c->t2_mono_rejects++;
        }
        while (ips_spsc_pop(&c->ring_t1_to_t2, &ev)) {
            work = 1;
            if (ev.is_suspect) {
                /* Sole writer: Thread 2 sets suspect_masked=1 and forwards snapshot to Thread 3 */
                level3_t2_set_suspect_mask(c->eng_attn, ev.slot, 1u);
                level3_t2_set_suspect_mask(c->eng_fifo, ev.slot, 1u);
                if (!ips_spsc_push(&c->ring_t2_to_t3, &ev)) {
                    /* Non-blocking drop recovery: clear suspect mask so no leak */
                    level3_t2_set_suspect_mask(c->eng_attn, ev.slot, 0u);
                    level3_t2_set_suspect_mask(c->eng_fifo, ev.slot, 0u);
                }
            } else {
                int ok = level3_t2_commit_kv(c->eng_attn, ev.slot, ev.seq, ev.ts_ns, ev.payload, 1u);
                level3_t2_commit_kv(c->eng_fifo, ev.slot, ev.seq, ev.ts_ns, ev.payload, 1u);
                if (ok) c->t2_commits++;
                else c->t2_mono_rejects++;
            }
        }
        if (!work) {
            if (atomic_load_explicit(&c->t1_done, memory_order_acquire)) {
                int r12_empty = (atomic_load_explicit(&c->ring_t1_to_t2.head, memory_order_acquire)
                                 == atomic_load_explicit(&c->ring_t1_to_t2.tail, memory_order_acquire));
                int r32_empty = (atomic_load_explicit(&c->ring_t3_to_t2.head, memory_order_acquire)
                                 == atomic_load_explicit(&c->ring_t3_to_t2.tail, memory_order_acquire));
                if (r12_empty && r32_empty) {
                    break;
                }
            }
            sched_yield();
        }
    }
    atomic_store_explicit(&c->t2_done, 1, memory_order_release);
    return NULL;
}

static void setup_l3_stress_engine(Level3Engine *eng) {
    float mu[8] = {10, 20, 30, 40, 50, 60, 70, 80};
    float inv_std[8] = {0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
    for (int s = 0; s < 16; s++) {
        level3_set_slot_stats(eng, s, mu, inv_std, 500000000ULL);
    }
    float W_K[L3_KEY_DIM * 8];
    float b_K[L3_KEY_DIM];
    for (int i = 0; i < (int)(L3_KEY_DIM * 8); i++) W_K[i] = 0.05f * (float)((i % 5) - 2);
    for (int i = 0; i < (int)L3_KEY_DIM; i++) b_K[i] = 0.01f * (float)i;
    level3_set_shared_key(eng, W_K, b_K);

    uint16_t partners[4] = {1u, 2u, 3u, 4u};
    float q[2 * 8];
    float a_b[2 * 16];
    float gam[2] = {0.3f, 0.5f};
    float hg[5] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    float W_V[16 * 5 * 8];
    float b_V[16 * 5];
    memset(a_b, 0, sizeof(a_b));
    memset(W_V, 0, sizeof(W_V));
    memset(b_V, 0, sizeof(b_V));
    for (int i = 0; i < 16; i++) q[i] = 0.1f;
    for (int p = 0; p < 4; p++) {
        for (int b = 0; b < 5; b++) {
            W_V[(p * 5 + b) * 8 + b] = 10.0f;
            b_V[p * 5 + b] = mu[b];
        }
    }
    float sig[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    level3_set_attn_weights(eng, 0, partners, 4u, q, a_b, gam, hg, W_V, b_V);
    level3_set_id_cal(eng, 0, sig, 3.0f, 4.0f, 0x1Fu);
}

static void test_c11_kv_triple_buffer_tsan_asan(void) {
    Level3Engine *eng_attn = level3_create(L3_VAR_ATTN, 8u, 0.5f);
    Level3Engine *eng_fifo = level3_create(L3_VAR_ATTN_FIFO, 8u, 0.5f);
    assert(eng_attn != NULL && eng_fifo != NULL);
    setup_l3_stress_engine(eng_attn);
    setup_l3_stress_engine(eng_fifo);

    /* Warm up partner slots 1..4 deterministically before starting concurrent threads */
    for (int s = 1; s <= 4; s++) {
        uint8_t wp[8] = {10, 20, 30, 40, 50, 60, 70, 80};
        level3_t2_commit_kv(eng_attn, s, (uint64_t)s, 100000ULL * (uint64_t)s, wp, 1u);
        level3_t2_commit_kv(eng_fifo, s, (uint64_t)s, 100000ULL * (uint64_t)s, wp, 1u);
    }

    L3StressCtx c;
    memset(&c, 0, sizeof(c));
    c.eng_attn = eng_attn;
    c.eng_fifo = eng_fifo;
    atomic_init(&c.t1_done, 0);
    atomic_init(&c.t2_done, 0);

    L3StressMsg buf12[256], buf23[256], buf32[256];
    IpsSpscRing *rings[3] = {&c.ring_t1_to_t2, &c.ring_t2_to_t3, &c.ring_t3_to_t2};
    void *bufs[3] = {buf12, buf23, buf32};
    for (int i = 0; i < 3; i++) {
        rings[i]->cap = 256u;
        rings[i]->mask = 255u;
        atomic_init(&rings[i]->head, 0u);
        atomic_init(&rings[i]->tail, 0u);
        rings[i]->items = bufs[i];
        rings[i]->elem_size = sizeof(L3StressMsg);
    }

    pthread_t th2, th3;
    assert(pthread_create(&th2, NULL, l3_thread2_state, &c) == 0);
    assert(pthread_create(&th3, NULL, l3_thread3_stage2, &c) == 0);

    for (uint64_t f = 10u; f <= 80009u; f++) {
        int32_t sl = (int32_t)(f % 6u);
        uint64_t t_ns = f * 1000000ULL;
        if ((f & 511u) == 0u) sched_yield();
        uint8_t pay[8] = {
            (uint8_t)(10 + (f & 31u)), (uint8_t)(20 + (f & 15u)), 30, 40, 50, 60, 70, 80
        };

        if (sl == 0) {
            L3PhaseAResult ra = level3_eval_phase_a(eng_attn, 0, f, t_ns);
            L3PhaseAResult rf = level3_eval_phase_a(eng_fifo, 0, f, t_ns);
            L3PhaseB1Result rb = level3_eval_phase_b1(eng_attn, 0, 0x0C9u, f, pay, &ra);
            c.t1_evals++;
            if (ra.l3_available) c.t1_avail++;
            if (isnan(ra.pred_l3[0]) || isnan(rf.pred_l3[0]) || isnan(rb.r_l3)) {
                c.t1_nan_errors++;
            }
            L3StressMsg ev;
            memset(&ev, 0, sizeof(ev));
            ev.seq = f;
            ev.ts_ns = t_ns;
            ev.slot = 0;
            memcpy(ev.payload, pay, 8u);
            ev.is_suspect = (f % 40u == 0u) ? 1u : 0u;
            ev.snap = rb.snapshot;
            if (ev.is_suspect) {
                level3_t1_set_local_suspect(eng_attn, 0, t_ns + 2000000ULL);
            } else {
                level3_t1_set_local_suspect(eng_attn, 0, 0ULL);
            }
            (void)ips_spsc_push(&c.ring_t1_to_t2, &ev);
        } else {
            L3StressMsg ev;
            memset(&ev, 0, sizeof(ev));
            ev.seq = f;
            ev.ts_ns = t_ns;
            ev.slot = sl;
            memcpy(ev.payload, pay, 8u);
            ev.is_suspect = (f % 97u == 0u) ? 1u : 0u;
            if (ev.is_suspect) {
                level3_t1_set_local_suspect(eng_attn, sl, t_ns + 2000000ULL);
            } else {
                level3_t1_set_local_suspect(eng_attn, sl, 0ULL);
            }
            (void)ips_spsc_push(&c.ring_t1_to_t2, &ev);
        }
    }

    atomic_store_explicit(&c.t1_done, 1, memory_order_release);
    pthread_join(th2, NULL);
    pthread_join(th3, NULL);

    assert(c.t1_nan_errors == 0u);
    assert(c.t1_evals > 10000u);
    assert(c.t1_avail > 0u);
    assert(c.t2_commits > 0u);
    printf(
        "[PASS] test_c11_kv_triple_buffer_tsan_asan: evals=%lu, avail=%lu, nan_errors=%lu, "
        "t2_commits=%lu, mono_rejects=%lu, t3_verdicts=%lu, attn_mem=%.1f KB, fifo_mem=%.1f KB\n",
        (unsigned long)c.t1_evals,
        (unsigned long)c.t1_avail,
        (unsigned long)c.t1_nan_errors,
        (unsigned long)c.t2_commits,
        (unsigned long)c.t2_mono_rejects,
        (unsigned long)c.t3_verdicts,
        (double)level3_memory_bytes(eng_attn) / 1024.0,
        (double)level3_memory_bytes(eng_fifo) / 1024.0
    );

    level3_destroy(eng_attn);
    level3_destroy(eng_fifo);
}

int main(void) {
    test_exact_75bit_no_hash_collision_false_positive();
    test_uses_left_quota_and_clock_second_chance();
    test_generation_bound_quota_and_c11_contracts();
    test_triple_buffer_incremental_authoritative_state();
    test_3thread_spsc_concurrency_stress();
    test_c11_kv_triple_buffer_tsan_asan();
    printf("ALL C11 CONCURRENCY & CACHE TESTS PASSED.\n");
    return 0;
}
