#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

# Defaults
PROFILE=""
RUNS=3
SAMPLES=50000
CORE_T1="auto"
CORE_T2="auto"
MLOCK=0
RT_FIFO=0
ALLOW_SINGLE_CORE=0
LABEL=""
OUT_DIR="v2/results/hw_bench"

usage() {
    cat <<'EOF'
Usage: bash v2/scripts/run_rpi4_bench.sh [options]
  --profile rpi4|portable|native   Build profile (default: auto-detect rpi4 or native)
  --label NAME                     Output filename label (default: sanitized hostname)
  --runs M                         Number of independent runs (default: 3)
  --samples N                      Samples per benchmark (default: 50000)
  --core-t1 SPEC                   CPU ID for Thread 1 or 'auto' (default: auto)
  --core-t2 SPEC                   CPU ID for Thread 2 or 'auto' (default: auto)
  --mlock 0|1                      Enable mlockall after prefault (default: 0)
  --rt-fifo PRIO                   SCHED_FIFO priority on T1, 0=off (default: 0)
  --allow-single-core              Pass --allow-single-core (non-multicore smoke test only)
  --out-dir DIR                    Output directory (default: v2/results/hw_bench)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --profile)           PROFILE="$2"; shift 2 ;;
        --label)             LABEL="$2"; shift 2 ;;
        --runs)              RUNS="$2"; shift 2 ;;
        --samples)           SAMPLES="$2"; shift 2 ;;
        --core-t1)           CORE_T1="$2"; shift 2 ;;
        --core-t2)           CORE_T2="$2"; shift 2 ;;
        --mlock)             MLOCK="$2"; shift 2 ;;
        --rt-fifo)           RT_FIFO="$2"; shift 2 ;;
        --allow-single-core) ALLOW_SINGLE_CORE=1; shift 1 ;;
        --out-dir)           OUT_DIR="$2"; shift 2 ;;
        -h|--help)  usage; exit 0 ;;
        *)          echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

DT_MODEL="unavailable"
if [[ -r /proc/device-tree/model ]]; then
    DT_MODEL="$(tr -d '\0' < /proc/device-tree/model | tr '\n' ' ' | sed 's/[[:space:]]*$//')"
fi

if [[ -z "$PROFILE" ]]; then
    if [[ "$DT_MODEL" == *"Raspberry Pi 4"* ]]; then
        PROFILE="rpi4"
    else
        PROFILE="native"
    fi
fi

ARCH="$(uname -m)"
KERNEL_REL="$(uname -r)"
OS_PRETTY="unavailable"
if [[ -r /etc/os-release ]]; then
    OS_PRETTY="$(awk -F= '/^PRETTY_NAME=/{gsub(/^"|"$/,"",$2); print $2; exit}' /etc/os-release 2>/dev/null || echo unavailable)"
fi
HOST_RAW="$(hostname -s 2>/dev/null || hostname || echo unknown)"
HOST_SAFE="$(printf '%s' "$HOST_RAW" | tr -c 'A-Za-z0-9._-' '_')"
LABEL_SAFE="$HOST_SAFE"
if [[ -n "$LABEL" ]]; then
    LABEL_SAFE="$(printf '%s' "$LABEL" | tr -c 'A-Za-z0-9._-' '_')"
fi
GCC_VER="$(gcc --version | head -n 1)"

CPU_IMPL="$(awk -F: '/^CPU implementer/{gsub(/^[ \t]+|[ \t]+$/,"",$2); print $2; exit}' /proc/cpuinfo 2>/dev/null || true)"
CPU_PART="$(awk -F: '/^CPU part/{gsub(/^[ \t]+|[ \t]+$/,"",$2); print $2; exit}' /proc/cpuinfo 2>/dev/null || true)"
CPU_MODEL="$(awk -F: '/^model name/{gsub(/^[ \t]+|[ \t]+$/,"",$2); print $2; exit}' /proc/cpuinfo 2>/dev/null || true)"

echo "============================================================"
echo "CAN-IPS v2.0 Hardware Benchmark Runner"
echo "  Host:        ${HOST_SAFE} (${ARCH}, kernel ${KERNEL_REL})"
echo "  Device Tree: ${DT_MODEL}"
echo "  CPU:         impl=${CPU_IMPL:-n/a} part=${CPU_PART:-n/a} model=${CPU_MODEL:-n/a}"
echo "  Compiler:    ${GCC_VER}"
echo "  Profile:     ${PROFILE} | Runs: ${RUNS} | Samples: ${SAMPLES}"
echo "  Cores:       T1=${CORE_T1}, T2=${CORE_T2} | mlock=${MLOCK} | rt_fifo=${RT_FIFO}"
echo "============================================================"

# Check scaling_governor without modifying system settings
GOV_FILES=(/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor)
GOV_LIST=""
GOV_JSON="[]"
GOV_ALL_PERF="null"
NON_PERF=0
if [[ -r "${GOV_FILES[0]}" ]]; then
    GOV_JSON="["
    FIRST_GOV=1
    for gf in "${GOV_FILES[@]}"; do
        cpu_dir="$(basename "$(dirname "$(dirname "$gf")")")"
        g="$(cat "$gf" 2>/dev/null || echo unknown)"
        GOV_LIST="${GOV_LIST}${g} "
        if [[ "$g" != "performance" ]]; then
            NON_PERF=1
        fi
        g_esc="$(printf '%s' "$g" | sed 's/\\/\\\\/g; s/"/\\"/g')"
        c_esc="$(printf '%s' "$cpu_dir" | sed 's/\\/\\\\/g; s/"/\\"/g')"
        if [[ "$FIRST_GOV" -eq 0 ]]; then
            GOV_JSON="${GOV_JSON}, "
        fi
        GOV_JSON="${GOV_JSON}{\"cpu\": \"${c_esc}\", \"governor\": \"${g_esc}\"}"
        FIRST_GOV=0
    done
    GOV_JSON="${GOV_JSON}]"
    if [[ "$NON_PERF" -eq 0 ]]; then
        GOV_ALL_PERF="true"
    else
        GOV_ALL_PERF="false"
    fi
    echo "  Governors:   $(printf '%s' "$GOV_LIST" | tr ' ' '\n' | sort -u | tr '\n' ' ')"
    if [[ "$NON_PERF" -eq 1 ]]; then
        echo "[WARNING] CPU frequency governor is NOT 'performance'. Results may reflect DVFS scaling." >&2
    fi
else
    echo "  Governors:   unavailable (cpufreq not exposed)"
fi

if command -v lscpu >/dev/null 2>&1; then
    echo "--- lscpu summary ---"
    lscpu | grep -E 'Architecture|Model name|Vendor ID|CPU\(s\)|Thread|Core|L1d|L2' || true
fi

# 1. Isolated build
echo "[1/3] Building PROFILE=${PROFILE}..."
make -C v2 PROFILE="$PROFILE" all bench_kernels test_c11_plain

BUILD_DIR="v2/build/${PROFILE}"
BENCH_BIN="${BUILD_DIR}/build_bench_kernels"
TEST_BIN="${BUILD_DIR}/build_test_c11_plain"

# 2. Functional concurrency gate
echo "[2/3] Running C11 concurrent stress gate (${TEST_BIN})..."
"$TEST_BIN"

mkdir -p "$OUT_DIR"

HAS_VCGENCMD=0
if command -v vcgencmd >/dev/null 2>&1; then
    HAS_VCGENCMD=1
fi

MON_PID=""
MON_TMP=""
cleanup_monitor() {
    if [[ -n "$MON_PID" ]]; then
        kill "$MON_PID" 2>/dev/null || true
        wait "$MON_PID" 2>/dev/null || true
        MON_PID=""
    fi
    if [[ -n "$MON_TMP" && -f "$MON_TMP" ]]; then
        rm -f "$MON_TMP"
        MON_TMP=""
    fi
}
trap cleanup_monitor EXIT INT TERM

read_throttled_hex() {
    if [[ "$HAS_VCGENCMD" -eq 1 ]]; then
        vcgencmd get_throttled 2>/dev/null | sed -n 's/^throttled=\(0x[0-9a-fA-F]*\).*/\1/p' || echo "0x0"
    else
        echo "unavailable"
    fi
}

json_escape() {
    printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'
}

echo "[3/3] Executing ${RUNS} independent benchmark run(s)..."
for r in $(seq 1 "$RUNS"); do
    BENCH_JSON="${OUT_DIR}/bench_${LABEL_SAFE}_${ARCH}_${PROFILE}_run${r}.json"
    TELEM_JSON="${OUT_DIR}/telemetry_${LABEL_SAFE}_${ARCH}_${PROFILE}_run${r}.json"

    THROT_BEFORE="$(read_throttled_hex)"
    MON_TMP="$(mktemp)"

    if [[ "$HAS_VCGENCMD" -eq 1 ]]; then
        (
            while true; do
                ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
                temp_c="$(vcgencmd measure_temp 2>/dev/null | sed -n 's/^temp=\([0-9.]*\).*/\1/p' || echo "0")"
                freq_hz="$(vcgencmd measure_clock arm 2>/dev/null | sed -n 's/^frequency([0-9]*)=\([0-9]*\).*/\1/p' || echo "0")"
                throt_hex="$(vcgencmd get_throttled 2>/dev/null | sed -n 's/^throttled=\(0x[0-9a-fA-F]*\).*/\1/p' || echo "0x0")"
                printf '%s\t%s\t%s\t%s\n' "$ts" "${temp_c:-0}" "${freq_hz:-0}" "${throt_hex:-0x0}" >> "$MON_TMP"
                sleep 1
            done
        ) &
        MON_PID=$!
    fi

    EXTRA_ARGS=()
    if [[ "$ALLOW_SINGLE_CORE" -eq 1 ]]; then
        EXTRA_ARGS+=(--allow-single-core)
    fi

    "$BENCH_BIN" \
        --samples "$SAMPLES" \
        --core-t1 "$CORE_T1" \
        --core-t2 "$CORE_T2" \
        --mlock "$MLOCK" \
        --rt-fifo "$RT_FIFO" \
        "${EXTRA_ARGS[@]}" \
        --output "$BENCH_JSON"

    if [[ -n "$MON_PID" ]]; then
        kill "$MON_PID" 2>/dev/null || true
        wait "$MON_PID" 2>/dev/null || true
        MON_PID=""
    fi

    THROT_AFTER="$(read_throttled_hex)"

    # Analyze vcgencmd telemetry & throttling masks with pure awk
    awk -v has_vc="$HAS_VCGENCMD" \
        -v tb="$THROT_BEFORE" \
        -v ta="$THROT_AFTER" \
        -v host="$(json_escape "$HOST_SAFE")" \
        -v label="$(json_escape "$LABEL_SAFE")" \
        -v arch="$(json_escape "$ARCH")" \
        -v krel="$(json_escape "$KERNEL_REL")" \
        -v osname="$(json_escape "$OS_PRETTY")" \
        -v gccv="$(json_escape "$GCC_VER")" \
        -v prof="$(json_escape "$PROFILE")" \
        -v dt="$(json_escape "$DT_MODEL")" \
        -v cimpl="$(json_escape "${CPU_IMPL:-unavailable}")" \
        -v cpart="$(json_escape "${CPU_PART:-unavailable}")" \
        -v cmod="$(json_escape "${CPU_MODEL:-unavailable}")" \
        -v gov_json="$GOV_JSON" \
        -v gov_all_perf="$GOV_ALL_PERF" \
        -v mlock_req="$MLOCK" \
        -v rt_fifo_req="$RT_FIFO" \
        -v run_id="$r" \
        '
        function hex2dec(h,   s, i, c, v) {
            if (h == "" || h == "unavailable") return 0;
            s = tolower(h);
            sub(/^0x/, "", s);
            v = 0;
            for (i = 1; i <= length(s); i++) {
                c = substr(s, i, 1);
                v = v * 16 + index("0123456789abcdef", c) - 1;
            }
            return v;
        }
        function bit_and(a, b,   res, p, ba, bb) {
            res = 0; p = 1;
            while (a > 0 || b > 0) {
                ba = a % 2; bb = b % 2;
                if (ba && bb) res += p;
                a = int(a / 2); b = int(b / 2); p *= 2;
            }
            return res;
        }
        BEGIN {
            FS = "\t";
            n = 0;
            temp_max = -1.0;
            freq_min = -1;
            freq_max = -1;
            active_throt = 0;
            b_val = hex2dec(tb);
            a_val = hex2dec(ta);
            if (has_vc == 1) {
                if (bit_and(b_val, 15) != 0 || bit_and(a_val, 15) != 0) active_throt = 1;
                # New sticky bits in 0xF0000 (983040)
                b_sticky = bit_and(b_val, 983040);
                a_sticky = bit_and(a_val, 983040);
                if (bit_and(a_sticky, 983040 - b_sticky) != 0) active_throt = 1;
            }
        }
        NF >= 4 {
            n++;
            ts_arr[n] = $1;
            t_arr[n] = $2 + 0.0;
            f_arr[n] = $3 + 0;
            h_arr[n] = $4;
            if (temp_max < 0 || t_arr[n] > temp_max) temp_max = t_arr[n];
            if (freq_min < 0 || f_arr[n] < freq_min) freq_min = f_arr[n];
            if (freq_max < 0 || f_arr[n] > freq_max) freq_max = f_arr[n];
            if (bit_and(hex2dec($4), 15) != 0) active_throt = 1;
        }
        END {
            prior_sticky = (has_vc == 1) ? bit_and(b_val, 983040) : 0;
            printf "{\n";
            printf "  \"host\": \"%s\",\n", host;
            printf "  \"label\": \"%s\",\n", label;
            printf "  \"arch\": \"%s\",\n", arch;
            printf "  \"kernel_release\": \"%s\",\n", krel;
            printf "  \"os_pretty_name\": \"%s\",\n", osname;
            printf "  \"gcc_version\": \"%s\",\n", gccv;
            printf "  \"profile\": \"%s\",\n", prof;
            printf "  \"device_tree_model\": \"%s\",\n", dt;
            printf "  \"cpu_implementer\": \"%s\",\n", cimpl;
            printf "  \"cpu_part\": \"%s\",\n", cpart;
            printf "  \"cpu_model\": \"%s\",\n", cmod;
            printf "  \"cpu_governors\": %s,\n", gov_json;
            printf "  \"governor_all_performance\": %s,\n", gov_all_perf;
            printf "  \"mlock_requested\": %s,\n", (mlock_req == 1 ? "true" : "false");
            printf "  \"rt_fifo_requested\": %d,\n", rt_fifo_req;
            printf "  \"run\": %d,\n", run_id;
            printf "  \"vcgencmd_available\": %s,\n", (has_vc == 1 ? "true" : "false");
            printf "  \"throttled_before_hex\": \"%s\",\n", tb;
            printf "  \"throttled_after_hex\": \"%s\",\n", ta;
            printf "  \"prior_boot_sticky_flags_hex\": \"0x%x\",\n", prior_sticky;
            printf "  \"throttling_detected_during_run\": %s,\n", (active_throt ? "true" : "false");
            if (n > 0) {
                printf "  \"temp_max_c\": %.2f,\n", temp_max;
                printf "  \"freq_min_hz\": %.0f,\n", freq_min;
                printf "  \"freq_max_hz\": %.0f,\n", freq_max;
            } else {
                printf "  \"temp_max_c\": null,\n";
                printf "  \"freq_min_hz\": null,\n";
                printf "  \"freq_max_hz\": null,\n";
            }
            printf "  \"samples\": [\n";
            for (i = 1; i <= n; i++) {
                printf "    { \"ts_utc\": \"%s\", \"temp_c\": %.2f, \"freq_hz\": %.0f, \"throttled_hex\": \"%s\" }%s\n",
                    ts_arr[i], t_arr[i], f_arr[i], h_arr[i], (i < n ? "," : "");
            }
            printf "  ]\n";
            printf "}\n";
        }' "$MON_TMP" > "$TELEM_JSON"

    rm -f "$MON_TMP"
    MON_TMP=""

    # Terminal summary (pure awk, zero Python dependency)
    echo ""
    echo "--- Run ${r}/${RUNS} Summary: ${BENCH_JSON} ---"
    awk '
    /"temporal_torn_read_errors":/ { gsub(/,/, "", $2); temp_err=$2 }
    /"kv_torn_read_errors":/ { gsub(/,/, "", $2); kv_err=$2 }
    /"distinct_cores_verified":/ { if (!dist_seen) { gsub(/,/, "", $2); dist=$2; dist_seen=1 } }
    /"(path_phase_a|path_d4_fast_hit|path_d4_miss_s512|path_d4_miss_s16384|path_d7_audit|contended_phase_a|contended_d4_miss_s512|contended_d7_audit|contended_d7_block_lookup)":/ {
        cur = $1; gsub(/[":]/, "", cur);
    }
    cur != "" && /"per_call_ns":/ {
        p50=""; p99=""; mx="";
        for (i=1; i<=NF; i++) {
            if ($i == "\"p50_ns\":") { p50=$(i+1); gsub(/,/, "", p50); }
            if ($i == "\"p99_ns\":") { p99=$(i+1); gsub(/,/, "", p99); }
            if ($i == "\"max_ns\":") { mx=$(i+1); gsub(/[,}]/, "", mx); }
        }
        printf "  %-28s P50=%8.1f ns | P99=%8.1f ns | Max=%9.1f ns\n", cur, p50+0, p99+0, mx+0;
    }
    cur != "" && /"(per_call_full_path_ns|per_call_audit_completed_ns|per_call_hit_ns)":/ {
        ns=""; p50=""; p99=""; mx="";
        for (i=1; i<=NF; i++) {
            if ($i == "\"n_samples\":") { ns=$(i+1); gsub(/,/, "", ns); }
            if ($i == "\"p50_ns\":") { p50=$(i+1); gsub(/,/, "", p50); }
            if ($i == "\"p99_ns\":") { p99=$(i+1); gsub(/,/, "", p99); }
            if ($i == "\"max_ns\":") { mx=$(i+1); gsub(/[,}]/, "", mx); }
        }
        printf "    -> pure branch (n=%s): P50=%s ns | P99=%s ns | Max=%s ns\n", ns, p50, p99, mx;
    }
    cur != "" && /"misses":/ {
        w=""; h10="";
        for (i=1; i<=NF; i++) {
            if ($i == "\"wire_raw\":") { w=$(i+1); gsub(/,/, "", w); }
            if ($i == "\"code_hw_10us\":") { h10=$(i+1); gsub(/[,}]/, "", h10); }
        }
        printf "    -> misses: wire_raw=%s, code_hw_10us=%s\n", w, h10;
        cur = "";
    }
    END {
        printf "  Integrity: temporal_torn=%s, kv_torn=%s, distinct_cores=%s\n", temp_err, kv_err, dist;
    }' "$BENCH_JSON"

    awk '
    /"throttling_detected_during_run":/ { gsub(/,/, "", $2); th=$2 }
    /"prior_boot_sticky_flags_hex":/ { gsub(/[",]/, "", $2); ps=$2 }
    /"temp_max_c":/ { gsub(/,/, "", $2); tm=$2 }
    /"freq_min_hz":/ { gsub(/,/, "", $2); fmin=$2 }
    /"freq_max_hz":/ { gsub(/,/, "", $2); fmax=$2 }
    END {
        printf "  Telemetry: temp_max_c=%s | freq_hz=%s..%s | throttling_during_run=%s | prior_sticky=%s\n",
            tm, fmin, fmax, th, ps;
    }' "$TELEM_JSON"
done

echo ""
echo "Completed ${RUNS} run(s). Reports saved in: ${OUT_DIR}"
