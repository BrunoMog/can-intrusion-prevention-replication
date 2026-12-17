# Especificação Técnica — Caracterização C11 em ARMv8 / Raspberry Pi 4 (`rpi4-benchmark`)

**Status:** Rascunho para revisão e auditoria externa (pré-implementação)  
**Branch alvo:** `rpi4-benchmark` (ramificada a partir de `main`, preservando a tag `v2.0` e todos os artefatos congelados)  
**Escopo:** *Hardware targeting*, validação concorrente em modelo de memória fraco ARMv8 e caracterização temporal em C11 puro dos cinco núcleos críticos do CAN-IPS (`v2.0`) tendo a **Raspberry Pi 4 (BCM2711 / Cortex-A72, 64-bit OS `aarch64`)** como plataforma-alvo.

---

## 1. Motivação e Fronteira Científica

Na versão congelada `v2.0` (`tag v2.0`, commit `4c4f816`), os cinco núcleos de caminho crítico foram implementados em ISO C11 (`v2/csrc/*.c`) e caracterizados em uma máquina hospedeira `x86-64` por meio de chamadas Python via `ctypes`. Embora essa etapa tenha demonstrado `0` *deadline misses* modelados em `204` execuções de simulação e verificado ausência de *data races* sob `TSan`/`ASan`/`UBSan` em `x86-64`, permanecem duas lacunas concretas de engenharia embarcada:

1. **Portabilidade e ordenação de memória em ARMv8:** `x86-64` possui modelo de memória forte (*Total Store Order — TSO*), que mascara falhas sutis de ordenação de memória. A arquitetura ARMv8 (`aarch64`) possui modelo de memória fracamente ordenado (*Weakly Ordered*), no qual o protocolo Seqlock e os *Triple Buffers* SPSC dependem estritamente das barreiras `memory_order_acquire` / `memory_order_release` (`ldar`/`stlr`/`dmb`).
2. **Desempenho computacional em CPU embarcada sem overhead de FFI:** ainda não há caracterização nativa em C puro dos núcleos compilados especificamente para o **Cortex-A72** da Raspberry Pi 4 (32 KiB L1d por núcleo, 1 MiB L2 compartilhada), livre do overhead de chamadas `ctypes` e sob contenção real entre leitor e escritor em núcleos distintos.

### 1.1 O que esta etapa PROVA vs. o que ela NÃO prova

| Aspecto | Coberto por esta especificação? | Justificativa técnica |
| :--- | :---: | :--- |
| Compilação limpa ISO C11 para `aarch64` (`-mcpu=cortex-a72`) sem modificar os 5 kernels congelados | **Sim** | Perfis explícitos no `Makefile` + `_Static_assert` de lock-freedom e layout de structs. |
| Correção funcional e ausência de *torn reads* em ARMv8 real (modelo de memória fraco) | **Sim** | Execução de stress concorrente em `ubuntu-24.04-arm` (CI) e na Raspberry Pi 4 física + verificação de instruções `ldar`/`stlr`. |
| Latência computacional nativa (`P50`, `P95`, `P99`, `P99.9`, `Max`) dos kernels C11 e dos caminhos compostos (`Fase A`, `D4`, `D7`) sem Python/`ctypes` | **Sim** | Executável C11 autônomo (`bench_kernels`) com medição `CLOCK_MONOTONIC_RAW`, medição amortizada em lote e telemetria `vcgencmd` na RPi 4 física. |
| Degradação de latência e taxa de contenção Seqlock sob 2 threads concorrentes em núcleos distintos | **Sim** | Bancadas dedicadas `contended_*` com `sched_setaffinity` (Thread 1 leitor RT + Thread 2 escritor C11). |
| Prova formal de WCET (*Worst-Case Execution Time*) | **Não** | Execução sob Linux padrão está sujeita a preempção, IRQs e escalonador do SO; fornece evidência empírica observada, não cota formal *hard real-time*. |
| Atuação física bit-level pré-EOF no barramento CAN | **Não** | A Raspberry Pi 4 com controladores CAN via SPI (ex.: MCP2515/MCP2518FD) recebe o frame completo após o EOF; atuação pré-EOF exige front-end determinístico (MCU bare-metal, RP2040 PIO ou FPGA). |
| Validação temporal usando QEMU | **Não** | `qemu-aarch64` é tradutor binário funcional (TCG), não simulador *cycle-accurate*; é usado **estritamente** para validar portabilidade e paridade funcional, nunca para reportar latências. |

---

## 2. Invariantes de Preservação da `v2.0`

1. **Intocabilidade algorítmica:** os cinco módulos C11 congelados (`v2/csrc/quant_iforest.c`, `v2/csrc/ips_caches_c11.c`, `v2/csrc/level1_temporal.c`, `v2/csrc/level2_predictor.c`, `v2/csrc/level3_cross_id.c`) e seus headers **não serão modificados**, exceto se a compilação em `aarch64` revelar um defeito real de portabilidade ISO C11 (que, se ocorrer, deverá ser isolado em commit próprio e revalidado contra toda a suíte `v2.0`).
2. **Retrocompatibilidade do build:** `make -C v2 all` e `make -C v2 test_sanitizers` preservam exatamente o comportamento padrão `PROFILE=native` da `v2.0`.
3. **Isolamento de resultados:** nenhum arquivo em `v2/results/*.json` da `v2.0` será alterado. Os novos relatórios de hardware serão gravados exclusivamente em `v2/results/hw_bench/`.
4. **Zero dependência de Python na placa-alvo:** o binário `bench_kernels` e o script `run_rpi4_bench.sh` executam na Raspberry Pi 4 apenas com `gcc`, `make` e utilitários padrão Linux (`vcgencmd` opcional com fallback gracioso).

---

## 3. Perfis de Compilação (`v2/Makefile`)

O `Makefile` atual fixa `-march=native` na linha 2, o que impede compilação cruzada e não expressa o alvo Cortex-A72. A especificação introduz um seletor `PROFILE` enxuto com três perfis:

| `PROFILE` | Flags de arquitetura | Uso previsto |
| :--- | :--- | :--- |
| `native` *(padrão)* | `-march=native` | Host local (`x86-64` ou `aarch64`), 100% compatível com a `v2.0`. |
| `portable` | *(nenhuma flag de microarquitetura)* | Builds portáveis genéricos e validação nativa em runners ARM64 de CI (`ubuntu-24.04-arm`). |
| `rpi4` | `-mcpu=cortex-a72` | Compilação nativa em Raspberry Pi 4 (64-bit OS) ou cross-compile com `CROSS_COMPILE=aarch64-linux-gnu-`. |

### 3.1 Regras do `Makefile`

```makefile
CC            ?= gcc
PROFILE       ?= native
CROSS_COMPILE ?=

ifneq ($(CROSS_COMPILE),)
CC := $(CROSS_COMPILE)gcc
endif

CFLAGS_BASE          := -std=c11 -O3 -Wall -Wextra -Werror -fPIC
CFLAGS_ARCH_native   := -march=native
CFLAGS_ARCH_portable :=
CFLAGS_ARCH_rpi4     := -mcpu=cortex-a72

ifeq ($(origin CFLAGS_ARCH_$(PROFILE)), undefined)
$(error Unsupported PROFILE='$(PROFILE)'. Expected: native, portable, rpi4)
endif

CFLAGS  := $(CFLAGS_BASE) $(CFLAGS_ARCH_$(PROFILE))
LDFLAGS := -shared -lm
```

### 3.2 Novos alvos de build

- `bench_kernels` (`v2/build_bench_kernels`): compila `csrc/bench_kernels.c` linkando diretamente os 5 fontes C11 (`quant_iforest.c`, `ips_caches_c11.c`, `level1_temporal.c`, `level2_predictor.c`, `level3_cross_id.c`) com `-lm -pthread`, gerando um executável autônomo sem dependência de `.so` ou `LD_LIBRARY_PATH`. Também define `-DIPS_BUILD_PROFILE=\"$(PROFILE)\"` para autoidentificação no JSON.
- `test_c11_plain` (`v2/build_test_c11_plain`): compila `csrc/test_c11_tsan.c` com `$(CFLAGS)` (`-O3`, sem sanitizers) e `-lm -pthread`, permitindo executar o stress concorrente de `200.000` frames em velocidade nativa no ARMv8 real e sob `qemu-aarch64` (onde `TSan` não é suportado sob emulação user-mode).
- `clean`: atualizado para remover também `build_bench_kernels` e `build_test_c11_plain`.

### 3.3 Pré-auditoria de portabilidade C11 já verificada

- Os 5 arquivos-fonte usam exclusivamente ISO C11 + `_POSIX_C_SOURCE 200809L` (`clock_gettime(CLOCK_MONOTONIC_RAW, ...)` e `aligned_alloc(64, padded)` com `padded` sempre múltiplo de `64` e `>= 64`).
- Não há qualquer intrínseco ou assembly específico de `x86-64` (`__x86_64__`, SSE/AVX, `rdtsc`).
- Os `_Static_assert` existentes nos headers garantem em tempo de compilação no alvo `aarch64`:
  - `ATOMIC_CHAR_LOCK_FREE == 2` e `ATOMIC_INT_LOCK_FREE == 2` (`ips_caches_c11.h`);
  - `sizeof(QuantIFNode) == 8` (`quant_iforest.h`);
  - `sizeof(IpsAtomicSlot32) == 32` (`ips_caches_c11.h`);
  - `sizeof(PerIdKvEntry) == 120` e `sizeof(PerIdKvTripleBuf) == 368` (`level3_cross_id.h`).

---

## 4. Especificação do Benchmark Nativo (`v2/csrc/bench_kernels.c`)

`bench_kernels.c` é o único arquivo que define `#define _GNU_SOURCE` (restrito ao harness para acesso a `sched_setaffinity`, `mlockall`, `CLOCK_MONOTONIC_RAW` e leitura de `/proc/self/status`), sem contaminar os 5 módulos C11 congelados.

### 4.1 Interface de Linha de Comando (CLI)

```text
./v2/build_bench_kernels \
  --samples 50000 \
  --warmup 5000 \
  --batch-reps 200 \
  --core-t1 -1 \
  --core-t2 -1 \
  --mlock 0 \
  --output v2/results/hw_bench/bench_<host>_<arch>.json
```

| Flag | Default | Significado |
| :--- | :--- | :--- |
| `--samples N` | `50000` | Número de medições individuais por bancada (mínimo `100`, máximo `1000000`). |
| `--warmup W` | `5000` | Iterações de aquecimento antes de iniciar o registro de amostras. |
| `--batch-reps R` | `200` | Repetições em lote (sem `clock_gettime` no laço interno) para calcular `amortized_mean_ns` dos microkernels sub-microssegundo. |
| `--core-t1 C` | `-1` | Núcleo de CPU para fixar Thread 1 via `sched_setaffinity` (`-1` = sem pin). Se `C >= nproc`, registra aviso e segue sem falhar. |
| `--core-t2 C` | `-1` | Núcleo de CPU para fixar Thread 2 (escritor) nas bancadas `contended_*` (`-1` = sem pin). |
| `--mlock 0\|1` | `0` | Quando `1`, tenta `mlockall(MCL_CURRENT \| MCL_FUTURE)` para evitar *page faults* durante a medição; registra `mlock_active: true\|false` sem abortar caso falte `CAP_IPC_LOCK`. |
| `--output PATH` | stdout | Caminho do relatório JSON de saída (grava atomicamente ou com `fflush` + checagem de erro de escrita). |

### 4.2 Dimensionamento das Estruturas e Fixtures Determinísticas em C Puro

Todas as estruturas espelham exatamente a topologia de produção da `v2.0` (`v2/run_step3d_marco3_eval.py` e `v2/results/step2b_level2_benchmark.json`), construídas deterministicamente via PRNG `SplitMix64` (seed fixa `0xC4A195002026ULL`) **sem qualquer arquivo externo ou dependência de Python**:

1. **Caches C11 (`ips_c11_create`):**
   - `allow_sets = 128` (`512` slots, 4 vias), `block_prefix_sets = 64` (`256` slots), `block_full_sets = 64` (`256` slots), `c1_quar_sets = 64` (`256` slots), `stage2_q_max = 64`.
   - Pré-populadas com chaves de `46` CAN IDs ativos (porte real de `OpelAstra_85IDs`) garantindo hits reais em `Cache2_ALLOW` (para `k_cache_allow` e `path_d4_fast_hit`), hits reais em `Cache2_BLOCK_FULL` (para `k_cache_block_full` e `path_d7_audit`) e misses controlados em `Cache2_ALLOW` (para `path_d4_miss_*`).

2. **Nível 0 (`QuantIForestModel`) — Dois Perfis Embutidos:**
   - **`L0_DEFAULT_S512` (porte padrão `v2.0`):** `n_trees = 100`, `n_features = 5`, árvores determinísticas balanceadas de profundidade `8..10` (`total_nodes` ~`24.000`, memória ~`192 KiB` — cabe confortavelmente na cache L2 de `1 MiB` do Cortex-A72).
   - **`L0_STRESS_S16384` (porte pesado / estresse de L2):** `n_trees = 100`, `n_features = 5`, profundidade `11..13` (`total_nodes` ~`190.000`, memória ~`1,52 MiB` — excede a cache L2 de `1 MiB` do Cortex-A72, expondo explicitamente o impacto de *L2 cache misses* em ARMv8).
   - **Garantia contra árvores degeneradas:** os limiares `thresh` em cada nó interno são sorteados em `[32..224]` sobre features `uint8_t` uniformes em `[0..255]`, e o harness mede e publica no JSON a profundidade média efetivamente percorrida (`l0_s512_avg_depth_observed`, `l0_s16384_avg_depth_observed`), assegurando travessia real de ponta a ponta em todas as `100` árvores.

3. **Nível 1 (`Level1Engine`):**
   - `46` CAN IDs registrados e calibrados (`L1_MODE_OPEN_PNP`, `g_max = 2`, `beta_ema = 0.5`, `eps_payload = 0.5`), com estados temporais aquecidos (`warmup_count >= 16`) nos *Triple Buffers*.

4. **Nível 2 (`Level2Engine`):**
   - `L2_VAR_AR_I16` (variante principal da `v2.0`) e `L2_VAR_AR_F32` (controle), com `42` IDs treinados (mesma contagem de `OpelAstra_85IDs`), pesos não-nulos determinísticos e histórico causal de 4 quadros já aquecido por slot.

5. **Nível 3 (`Level3Engine`):**
   - `L3_VAR_ATTN` (variante principal, `2` heads, `d_k = 8`, `K = 16` parceiros válidos e frescos — **pior caso** `L3_MAX_PARTNERS = 16`) e `L3_VAR_LINEAR` (controle, `K = 16`), com `8` slots calibrados (`max_calibrated = 8`) e `46` slots populados em `PerIdKVCache` com timestamps frescos (`< t_max_ns`).

### 4.3 Matriz Completa de Bancadas (20 Medições)

#### A. Calibração do Relógio (1 bancada)
1. `timer_overhead`: `N` leituras consecutivas de `clock_gettime(CLOCK_MONOTONIC_RAW)` sem carga útil, reportando `p50`, `p95`, `p99`, `mean`.

#### B. Microkernels Isolados (11 bancadas — medição per-call + `amortized_mean_ns`)
2. `k_l0_s512`: `quant_iforest_depth_sum_q8_one` (`L0_DEFAULT_S512`).
3. `k_l0_s16384`: `quant_iforest_depth_sum_q8_one` (`L0_STRESS_S16384`).
4. `k_cache_allow`: `ips_c11_lookup_allow` (hit em 4-way Seqlock).
5. `k_cache_block_full`: `ips_c11_lookup_block_full` (chave exata de 75 bits).
6. `k_l1_a_b1`: `level1_eval_phase_a` + `level1_eval_phase_b1`.
7. `k_l2_b1_ar4_i16`: `level2_eval_phase_b1` (`L2_VAR_AR_I16`).
8. `k_l2_c_ar4_i16`: `level2_t2_commit_and_precompute` (`L2_VAR_AR_I16`, Thread 2).
9. `k_l3_a_attn_k16`: `level3_eval_phase_a` (`L3_VAR_ATTN`, `K = 16` parceiros).
10. `k_l3_a_linear_k16`: `level3_eval_phase_a` (`L3_VAR_LINEAR`, `K = 16` parceiros).
11. `k_l3_b1_attn`: `level3_eval_phase_b1` (`L3_VAR_ATTN`).
12. `k_l3_c_attn`: `level3_t2_commit_kv` (`L3_VAR_ATTN`, Thread 2).

#### C. Caminhos Críticos Compostos — Leitor Isolado (5 bancadas)
Espelham exatamente a sequência de chamadas de `Level3CrossIdPolicy` (`v2/level3_policy.py`):

13. `path_phase_a`:
    - `level1_eval_phase_a` + `level3_eval_phase_a` (`L3_VAR_ATTN`, `K = 16`).
    - Avaliada contra envelopes de **Fase A** (`60 / 68 / 80 µs`).
14. `path_d4_fast_hit`:
    - `ips_c11_lookup_block_prefix` (miss) → `ips_c11_t1_quarantine_check` (miss) → `ips_c11_lookup_quarantine` (miss) → `level2_eval_phase_b1` (`AR4_i16`) → `level3_eval_phase_b1` (`L3_ATTN`) → `ips_c11_lookup_allow` (**hit**).
    - Avaliada contra envelopes de **D4** (`76 / 84 / 86 µs`).
15. `path_d4_miss_s512`:
    - Mesma sequência de `path_d4_fast_hit` com **miss** em `Cache2_ALLOW` → `quant_iforest_depth_sum_q8_one(L0_DEFAULT_S512)`.
    - Avaliada contra envelopes de **D4** (`76 / 84 / 86 µs`).
16. `path_d4_miss_s16384`:
    - Mesma sequência de `path_d4_fast_hit` com **miss** em `Cache2_ALLOW` → `quant_iforest_depth_sum_q8_one(L0_STRESS_S16384)`.
    - Avaliada contra envelopes de **D4** (`76 / 84 / 86 µs`).
17. `path_d7_audit`:
    - `ips_c11_lookup_block_full` + `ips_pack_suffix24` + comparação de sufixo 24-bit (incluindo ramo de divergência com `ips_c11_t1_quarantine_add` em 5% dos quadros para exercitar ambos os caminhos).
    - Avaliada contra envelopes de **D7** (`28 / 36 / 38 µs`).

#### D. Caminhos Críticos Compostos sob Contenção Real de 2 Threads (3 bancadas)
Thread 1 (leitor RT, fixada em `--core-t1`) executa o caminho crítico enquanto Thread 2 (escritor único C11, fixada em `--core-t2`) realiza escritas contínuas concorrentes nas estruturas compartilhadas, forçando coerência de cache entre núcleos e exercitando as barreiras ARMv8:

18. `contended_phase_a`:
    - T1 executa `path_phase_a` enquanto T2 executa continuamente `level2_t2_commit_and_precompute` + `level3_t2_commit_kv` sobre os slots parceiros (atualizando `PerIdKvTripleBuf` e `CanIdTripleBuf` em tempo real).
19. `contended_d4_miss_s512`:
    - T1 executa `path_d4_miss_s512` enquanto T2 atualiza continuamente `Cache2_ALLOW`, `Cache2_BLOCK_PREFIX`, `CanIdTripleBuf` e `PerIdKvTripleBuf`.
    - Registra contagem de eventos `contended` no Seqlock (`seqlock_contended_d4`, política *fail-closed*).
20. `contended_d7_audit`:
    - T1 executa `path_d7_audit` enquanto T2 insere/atualiza continuamente entradas em `Cache2_BLOCK_FULL`.
    - Registra contagem de eventos `contended` no Seqlock (`seqlock_contended_d7`).

#### E. Contrato de Integridade em Modelo de Memória Fraco (Zero *Torn Reads*)
Nas bancadas `contended_*`, Thread 2 grava um padrão determinístico verificável em cada commit (`payload[k] = (uint8_t)((seq * 31u + slot * 17u + k * 7u) & 0xFFu)`). Após cada leitura de `ips_c11_t1_read_temporal` em Thread 1, o harness verifica:
1. Monotonicidade não-decrescente de `last_committed_seq` por slot (`seq_now >= seq_prev`);
2. Consistência exata entre `last_committed_seq` e os 8 bytes de `last_payload` lidos do *Triple Buffer*.

Qualquer violação incrementa `torn_read_errors` e faz `bench_kernels` encerrar com **exit code `2`** (falha explícita de correção concorrente).

### 4.4 Envelopes Temporais CAN 2.0A (500 kbps)

Alinhados exatamente com `SimConfigV2` em `v2/sim_can_v2.py`:

| Envelope | `hw_overhead_ns` | Fase A (`wire = 80 µs`, `margin = 10 µs`) | Fase B1 / D4 (`wire = 86 µs`) | Fase B2 / D7 (`wire = 38 µs`) |
| :--- | :---: | :---: | :---: | :---: |
| `wire` (nominal de fio) | `0 µs` | `80 µs` (`70 µs` c/ margem) | `86 µs` | `38 µs` |
| `hw_2us` (front-end rápido) | `2 µs` | `68 µs` | `84 µs` | `36 µs` |
| `hw_10us` (conservador Marco 3) | `10 µs` | `60 µs` | `76 µs` | `28 µs` |

*Nota:* Na bancada `path_phase_a` e `contended_phase_a`, `misses_wire` avalia contra `80 µs` (orçamento bruto de fio `ID+DLC -> D4`), enquanto `misses_hw_2us` avalia contra `68 µs` e `misses_hw_10us` avalia contra `60 µs` (orçamento de código com `10 µs` de margem + `10 µs` de overhead físico).

### 4.5 Rigor de Implementação e Prevenção de Vieses
- **Anti-DCE:** todos os valores retornados pelos kernels são misturados por XOR/soma em um `volatile uint64_t sink` registrado em `checksum_sink` no JSON.
- **Ordenação para percentis:** cópia/ordenação `qsort` sobre o array de `uint64_t` das `N` amostras **após** o término de cada bancada (nunca dentro do laço cronometrado), calculando `p50`, `p95`, `p99`, `p99_9`, `max` e `mean`.
- **Consumo de memória:** reporta separadamente o footprint exato reportado pelas funções `*_memory_bytes()` de cada módulo C11, a soma do caminho RT (`l0_s512 + caches_c11 + level1 + level2_ar4_i16 + level3_attn_k16`) e `VmRSS` / `VmHWM` lidos de `/proc/self/status`.

---

## 5. Script Plug-and-Play para Raspberry Pi 4 e Comparador

### 5.1 `v2/scripts/run_rpi4_bench.sh`

Script bash autocontido para execução em uma Raspberry Pi 4 física (ou em modo dry-run local com `--profile native`):

```text
bash v2/scripts/run_rpi4_bench.sh \
  [--profile rpi4|portable|native] \
  [--samples 50000] \
  [--core-t1 3] \
  [--core-t2 2] \
  [--out-dir v2/results/hw_bench]
```

**Fluxo de execução:**
1. **Detecção do ambiente:** coleta `uname -m`, `uname -r`, `/proc/device-tree/model` (se existir), `nproc`, compilador (`gcc --version | head -n 1`) e `scaling_governor` de `/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor`.
   - Emite aviso visível se `scaling_governor != performance`, sem modificar configurações do sistema automaticamente (não exige `sudo`).
   - Ajusta automaticamente `--core-t1` / `--core-t2` para o último e penúltimo núcleo disponíveis caso `nproc < 4`.
2. **Telemetria pré-coleta (RPi 4):** se `vcgencmd` existir, coleta `measure_temp`, `measure_clock arm` e `get_throttled`.
3. **Compilação limpa:** executa `make -C v2 clean && make -C v2 PROFILE=<profile> all bench_kernels test_c11_plain`.
4. **Gate funcional concorrente:** executa `./v2/build_test_c11_plain` (estresse de 200k frames); se falhar, aborta antes da coleta temporal.
5. **Coleta temporal nativa:** executa `./v2/build_bench_kernels` gravando `bench_<host>_<arch>_<profile>.json`.
6. **Telemetria pós-coleta:** repete `vcgencmd` e grava `telemetry_<host>_<arch>_<profile>.json` destacando explicitamente se `throttled_after != 0x0` (invalidando/sinalizando a coleta caso tenha ocorrido throttling térmico ou sub-tensão).
7. **Resumo no terminal:** exibe tabela concisa com `P50 / P99 / Max` dos caminhos compostos frente aos envelopes `60/76/28 µs` e `80/86/38 µs` e o veredito de throttling e `torn_read_errors`.

### 5.2 `v2/scripts/compare_arch_benchmarks.py`

Script em biblioteca padrão Python 3 (sem dependências externas) que recebe dois ou mais caminhos de arquivos JSON produzidos por `bench_kernels` e gera:
- Tabela Markdown comparativa (`P50`, `P99`, `P99.9`, `Max`, razão `Alvo / Baseline` e *deadline misses* nos 3 envelopes);
- Análise de fator de contenção (`contended_* / path_*` em `P99` e `Max`) por arquitetura;
- Verificação automática de integridade de esquema (`schema_version == "1.0"`, `torn_read_errors == 0`, profundidade média não-degenerada do Nível 0).

---

## 6. Validação Automatizada no CI (`.github/workflows/ci.yml`)

Na branch `rpi4-benchmark`, o workflow `.github/workflows/ci.yml` mantém integralmente o job existente `c11-and-contracts` em `ubuntu-latest` (`x86-64`) e adiciona dois jobs dedicados:

1. **`arm64-native-validation` (`runs-on: ubuntu-24.04-arm`):**
   - Executa em **hardware ARMv8 real** (runner nativo ARM64 do GitHub Actions — usado exclusivamente para validação funcional, concorrência em modelo de memória fraco e *smoke test*, nunca reportado como latência de Raspberry Pi 4).
   - Passos:
     - `make -C v2 PROFILE=portable all bench_kernels test_c11_plain`
     - `./v2/build_test_c11_plain` (`200.000` frames concorrentes em silício ARMv8 real)
     - Build e execução de `build_test_c11_asan` (`ASan/UBSan` obrigatório em ARM64); execução diagnóstica/verificada de `build_test_c11_tsan` (registrando explicitamente caso o kernel do runner tenha incompatibilidade de mapeamento VA com `TSan`).
     - `./v2/build_bench_kernels --samples 5000 --warmup 500 --output /tmp/bench_ci_arm64.json` + validação de esquema e `torn_read_errors == 0` via `compare_arch_benchmarks.py`.

2. **`rpi4-cross-compile-qemu` (`runs-on: ubuntu-latest`):**
   - Instala `gcc-aarch64-linux-gnu` e `qemu-user`.
   - Compila com `make -C v2 PROFILE=rpi4 CROSS_COMPILE=aarch64-linux-gnu- all bench_kernels test_c11_plain`.
   - Verifica artefatos binários:
     - `file v2/build_bench_kernels` confirma `ELF 64-bit LSB ... ARM aarch64`;
     - `aarch64-linux-gnu-objdump -d v2/libips_caches_c11.so` verifica a emissão real de instruções de barreira/aquisição-liberação ARMv8 (`ldar`/`stlr`/`dmb`).
   - Executa em modo estritamente funcional sob emulação user-mode:
     - `qemu-aarch64 -L /usr/aarch64-linux-gnu ./v2/build_test_c11_plain`
     - `qemu-aarch64 -L /usr/aarch64-linux-gnu ./v2/build_bench_kernels --samples 1000 --warmup 100 --output /tmp/bench_qemu_smoke.json` (validando apenas `exit_code == 0`, `torn_read_errors == 0` e esquema JSON válido; tempos do QEMU são explicitamente descartados).

---

## 7. Critérios de Aceite (Pré-Merge / Pronto para Coleta na RPi 4)

1. **Zero regressão na `v2.0` (`x86-64`):** `make -C v2 all && make -C v2 test_sanitizers` (`6/6` PASS) e `v2/run_all_tests.py` (`9/9` PASS).
2. **Higiene de memória do próprio harness:** `bench_kernels.c` compilado com `-fsanitize=address,undefined` executa ponta a ponta com `0` erros de ASan, LeakSanitizer e UBSan.
3. **Integridade concorrente:** `torn_read_errors == 0` em `x86-64`, em `ubuntu-24.04-arm` (ARMv8 real) e em `qemu-aarch64`.
4. **Não-degenerescência do Nível 0:** `l0_s512_avg_depth_observed` em `[8.0, 11.0]` e `l0_s16384_avg_depth_observed` em `[11.0, 15.0]`.
5. **Validação do script RPi 4:** `bash -n v2/scripts/run_rpi4_bench.sh` sem erros e dry-run completo com `--profile native` gerando JSON + telemetria válidos.
6. **Baseline `x86-64` coletado:** `v2/results/hw_bench/bench_x86_64_native.json` gerado no host local para comparação imediata assim que o JSON da Raspberry Pi 4 física for coletado.
