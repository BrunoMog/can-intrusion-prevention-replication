# Especificação Técnica — Caracterização C11 em ARMv8 / Raspberry Pi 4 (`rpi4-benchmark`)

**Status:** Revisão v1.3 (implementada e endurecida pós-auditoria de código)  
**Branch alvo:** `rpi4-benchmark` (ramificada a partir de `main`, preservando a tag `v2.0` e todos os artefatos congelados)  
**Escopo:** *Hardware targeting*, validação concorrente em modelo de memória fraco ARMv8 e caracterização temporal em C11 puro dos cinco núcleos críticos do CAN-IPS (`v2.0`) tendo a **Raspberry Pi 4 (BCM2711 / Cortex-A72, 64-bit OS `aarch64`)** como plataforma-alvo.

---

## 1. Motivação e Fronteira Científica

Na versão congelada `v2.0` (`tag v2.0`, commit `4c4f816`), os cinco núcleos de caminho crítico foram implementados em C11 (`v2/csrc/*.c`, com primitivas de temporização e alocação alinhada fornecidas pelo ambiente POSIX/Linux) e caracterizados em uma máquina hospedeira `x86-64` por meio de chamadas Python via `ctypes`. Embora essa etapa tenha demonstrado `0` *deadline misses* modelados em `204` execuções de simulação e verificado ausência de *data races* nos cenários exercitados por `TSan`/`ASan`/`UBSan` em `x86-64`, permanecem duas lacunas concretas de engenharia embarcada:

1. **Portabilidade e ordenação de memória em ARMv8:** `x86-64` possui modelo de memória forte (*Total Store Order — TSO*), que pode mascarar falhas sutis de ordenação de memória. A arquitetura ARMv8 (`aarch64`) possui modelo de memória fracamente ordenado (*Weakly Ordered*), no qual o protocolo Seqlock e os *Triple Buffers* SPSC (`CanIdTripleBuf` e `PerIdKvTripleBuf`) dependem estritamente das barreiras `memory_order_acquire`, `memory_order_release` e `memory_order_acq_rel`.
2. **Desempenho computacional em CPU embarcada sem orquestração Python/FFI:** ainda não há caracterização nativa em C puro dos núcleos compilados especificamente para o **Cortex-A72** da Raspberry Pi 4 (`32 KiB` L1d por núcleo, `1 MiB` L2 compartilhada), livre do overhead de chamadas `ctypes` e sob contenção real entre leitor e escritor em núcleos distintos.

### 1.1 O que esta etapa PROVA vs. o que ela NÃO prova

| Aspecto | Coberto? | Justificativa técnica |
| :--- | :---: | :--- |
| Compilação limpa em C11 para `aarch64` (`-mcpu=cortex-a72`) sem modificar os 5 kernels congelados | **Sim** | Perfis isolados no `Makefile` + `_Static_assert` de lock-freedom e layout de structs + checagem runtime de `atomic_is_lock_free()`. |
| Ausência empírica de *torn reads* nos cenários exercitados em hardware ARM64 nativo (`CanIdTripleBuf` e `PerIdKvTripleBuf`) | **Sim** | Bancada dedicada `integrity_2t` e stress `build_test_c11_plain` em `ubuntu-24.04-arm` (CI) e na Raspberry Pi 4 física. |
| Latência observada (`P50`, `P95`, `P99`, `P99.9`, `Max`) dos kernels C11 e de **sequências compostas representativas** do caminho crítico (sem orquestração Python/FFI) | **Sim** | Executável C autônomo (`bench_kernels`) com medição individual, medição por lotes independentes e telemetria periódica `vcgencmd` na RPi 4 física. |
| Degradação de latência e contagem de contenção Seqlock sob 2 threads em núcleos distintos verificados | **Sim** | Bancadas `contended_*` com seleção pela máscara real de `sched_getaffinity()` e verificação via `sched_getcpu()`. |
| Latência *end-to-end* do IPS completo ou execução integral de `Level3CrossIdPolicy` | **Não** | Na `v2.0`, a política completa (regras de domínio, guardas temporárias, encaminhamento de eventos e Estágio 2) permanece em Python; o benchmark mede apenas os kernels C11 e sequências compostas representativas. |
| Prova formal de WCET (*Worst-Case Execution Time*) ou garantia *wait-free* | **Não** | Execução sob Linux está sujeita a preempção, IRQs e escalonador do SO (fornece evidência empírica observada). Além disso, *lock-free* não implica *wait-free* nem ausência formal de inanição. |
| Atuação física bit-level pré-EOF no barramento CAN | **Não** | A Raspberry Pi 4 com controladores CAN via SPI (ex.: MCP2515/MCP2518FD) recebe o frame completo após o EOF; atuação pré-EOF exige front-end determinístico (MCU bare-metal, RP2040 PIO ou FPGA). |
| Validação temporal **ou** validação de modelo de memória fraco usando QEMU | **Não** | `qemu-aarch64` (user-mode) é tradutor binário funcional (TCG); é usado **estritamente** como *smoke test* funcional, de ABI e de chamadas de sistema — nunca para reportar latências nem para alegar validação de ordenação de memória em silício ARMv8. |
| Equivalência exata com a latência dos modelos `QuantIForest` treinados em `v2.0` | **Não** | As florestas do Nível 0 são **fixtures sintéticas determinísticas** em C puro (tamanho e profundidade controlados), não os pesos treinados reais de `OpelAstra`/`RenaultClio`. |

### 1.2 Separação explícita dos três ambientes de execução

| Ambiente | Microarquitetura típica | Papel nesta etapa |
| :--- | :--- | :--- |
| **Host `x86-64`** | `x86-64` (modelo de memória TSO) | Regressão integral da `v2.0`, sanitizers, cross-compile `rpi4` + *smoke test* QEMU, e baseline de comparação relativa. |
| **Runner ARM64 do CI (`ubuntu-24.04-arm`)** | Hardware ARM64 nativo (ex.: Cobalt 100 / Neoverse N2, Armv9-A — **não** é Cortex-A72) | Portabilidade `aarch64`, testes funcionais, sanitizers e validação concorrente em processador ARM nativo, com identificação dinâmica da microarquitetura (`lscpu`, `CPU implementer`, `CPU part`). |
| **Raspberry Pi 4 física** | BCM2711 / Cortex-A72 (Armv8-A, 64-bit OS) | Caracterização temporal e de memória da plataforma-alvo (indispensável para qualquer conclusão específica sobre a Raspberry Pi 4). |

---

## 2. Invariantes de Preservação da `v2.0`

1. **Intocabilidade algorítmica:** os cinco módulos C11 congelados (`v2/csrc/quant_iforest.c`, `v2/csrc/ips_caches_c11.c`, `v2/csrc/level1_temporal.c`, `v2/csrc/level2_predictor.c`, `v2/csrc/level3_cross_id.c`) e seus headers **não serão modificados**, exceto se a compilação em `aarch64` revelar um defeito real de portabilidade (que, se ocorrer, deverá ser isolado em commit próprio e revalidado contra toda a suíte `v2.0`).
2. **Retrocompatibilidade do build e dos wrappers Python:** os 5 wrappers Python da `v2.0` (ex.: `v2/ips_caches.py:28`) carregam diretamente `v2/lib*.so`. Portanto, `make -C v2 all`, os alvos individuais `lib*.so` e `make -C v2 test_sanitizers` preservam integralmente o comportamento padrão `PROFILE=native` sem alterar nenhum wrapper Python.
3. **Isolamento de resultados:** nenhum arquivo em `v2/results/*.json` da `v2.0` será alterado. Os novos relatórios de hardware serão gravados exclusivamente em `v2/results/hw_bench/`.
4. **Zero dependência de Python na placa-alvo:** o binário `bench_kernels` e o script `run_rpi4_bench.sh` executam na Raspberry Pi 4 apenas com `gcc`, `make` e utilitários padrão Linux (`vcgencmd` opcional com fallback gracioso).

---

## 3. Perfis de Compilação e Isolamento de Artefatos (`v2/Makefile`)

O `Makefile` atual fixa `-march=native` na linha 2, o que impede compilação cruzada e não expressa o alvo Cortex-A72. Adicionalmente, o `make` não recompila automaticamente quando apenas `CFLAGS` ou `CC` mudam.

### 3.1 Perfis suportados

| `PROFILE` | Flags de arquitetura | Uso previsto |
| :--- | :--- | :--- |
| `native` *(padrão)* | `-march=native` | Host local (`x86-64` ou `aarch64`), 100% compatível com a `v2.0`. |
| `portable` | *(nenhuma flag de microarquitetura)* | Builds portáveis genéricos e validação nativa em runners ARM64 de CI (`ubuntu-24.04-arm`). |
| `rpi4` | `-mcpu=cortex-a72` | Compilação nativa em Raspberry Pi 4 (64-bit OS) ou cross-compile com `CROSS_COMPILE=aarch64-linux-gnu-`. |

### 3.2 Diretórios isolados por perfil + stamp de flags + compatibilidade Python

Todos os artefatos compilados são gravados em **`v2/build/$(PROFILE)/`** (`v2/build/native/`, `v2/build/portable/`, `v2/build/rpi4/`), acompanhados de um arquivo stamp `v2/build/$(PROFILE)/.flags` atualizado apenas quando muda qualquer uma das variáveis `CC | CPPFLAGS | CFLAGS | LDFLAGS | LDLIBS` (garantindo recompilação mesmo se o compilador, flags de pré-processamento ou de ligação mudarem dentro do mesmo `PROFILE`). Os builds sanitizados ficam isolados em um subdiretório separado **`v2/build/$(PROFILE)/sanitizers/`**, para nunca se misturarem aos artefatos `-O3` de benchmark.

Para preservar retrocompatibilidade com os wrappers Python da `v2.0` (que buscam `v2/lib*.so`), **somente quando `PROFILE=native`** os alvos `all` e `lib*.so` sincronizam (copiam) as 5 bibliotecas compartilhadas de `v2/build/native/lib*.so` para `v2/lib*.so`. Assim, `make -C v2 PROFILE=rpi4 all` nunca sobrescreve nem mistura `.so` `aarch64` na raiz de `v2/`.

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

CFLAGS      := $(CFLAGS_BASE) $(CFLAGS_ARCH_$(PROFILE))
LDFLAGS     := -shared -lm
BUILD_DIR   := build/$(PROFILE)
SAN_DIR     := $(BUILD_DIR)/sanitizers
FLAGS_STAMP := $(BUILD_DIR)/.flags
```

### 3.3 Novos alvos de build

- `bench_kernels` (`v2/build/$(PROFILE)/build_bench_kernels`): compila `csrc/bench_kernels.c` linkando diretamente os 5 fontes C11 (`quant_iforest.c`, `ips_caches_c11.c`, `level1_temporal.c`, `level2_predictor.c`, `level3_cross_id.c`) com `-lm -pthread`, sem dependência de `.so` ou `LD_LIBRARY_PATH`. Define `-DIPS_BUILD_PROFILE=\"$(PROFILE)\"` e `-DIPS_BUILD_CFLAGS=\"$(CFLAGS)\"` para autoidentificação no JSON.
- `test_c11_plain` (`v2/build/$(PROFILE)/build_test_c11_plain`): compila `csrc/test_c11_tsan.c` com `$(CFLAGS)` (`-O3`, sem sanitizers) e `-lm -pthread`, para executar o stress concorrente de `200.000` frames em velocidade nativa em hardware ARM64 e sob `qemu-aarch64`.
- `bench_kernels_asan` (`v2/build/$(PROFILE)/sanitizers/build_bench_kernels_asan`): compila `csrc/bench_kernels.c` com `-O2 -g -fsanitize=address,undefined` e executa uma configuração reduzida cobrindo **todas as 22 bancadas** (`--samples 2000 --warmup 200 --batch-size 64 --batches 50 --integrity-iters 20000`), validando inicialização, threads, cálculo estatístico, limpeza de memória e gravação JSON.
- `test_sanitizers`: move a saída de `build_test_c11_tsan` e `build_test_c11_asan` para `v2/build/$(PROFILE)/sanitizers/`, mantendo o alvo `make -C v2 test_sanitizers` 100% compatível com a `v2.0` (e isolado por perfil).
- `clean`: remove `build/`, os 5 `v2/lib*.so` e eventuais binários legados `v2/build_test_c11_*` da raiz.

*(Nota: `build/` já está listado em `.gitignore` linha 54; `*.so` já está listado na linha 50.)*

### 3.4 Pré-auditoria de portabilidade já verificada

- Os 5 kernels não utilizam intrínsecos ou assembly específicos de `x86-64` (`__x86_64__`, SSE/AVX, `rdtsc`) e são implementados em C11, com dependências de temporização (`clock_gettime(CLOCK_MONOTONIC_RAW, ...)`) e alocação alinhada (`aligned_alloc(64, padded)`, com `padded` sempre múltiplo de `64` e `>= 64`) fornecidas pelo ambiente POSIX/Linux (`_POSIX_C_SOURCE 200809L`).
- Os `_Static_assert` existentes nos headers garantem em tempo de compilação no alvo `aarch64`:
  - `ATOMIC_CHAR_LOCK_FREE == 2` e `ATOMIC_INT_LOCK_FREE == 2` (`ips_caches_c11.h`);
  - `sizeof(QuantIFNode) == 8` (`quant_iforest.h`);
  - `sizeof(IpsAtomicSlot32) == 32` (`ips_caches_c11.h`);
  - `sizeof(PerIdKvEntry) == 120` e `sizeof(PerIdKvTripleBuf) == 368` (`level3_cross_id.h`).
- Adicionalmente, `bench_kernels.c` verificará `atomic_is_lock_free()` em runtime sobre os objetos atômicos concretos (`seq_ver`, `words[0]`, `ref_bits[0]`, `uses_rem[0]`, `ready_idx`, `suspect_masked[0]`, `stage2_in_flight`) e registrará `runtime_all_atomic_lock_free: true|false` no JSON. *(Em ISO C11, `ATOMIC_*_LOCK_FREE == 2` já garante isso em tempo de compilação para os tipos correspondentes; a checagem em runtime serve como confirmação explícita de instância.)*

---

## 4. Especificação do Benchmark Nativo (`v2/csrc/bench_kernels.c`)

`bench_kernels.c` é o único arquivo que define `#define _GNU_SOURCE` (estritamente para o harness Linux: `sched_getaffinity`, `sched_setaffinity`, `sched_getcpu`, `sched_getscheduler`, `sched_setscheduler`, `mlockall`, `getrusage`, `CLOCK_MONOTONIC_RAW` e leitura de `/proc/self/status`), sem alterar os 5 módulos C11 congelados.

### 4.1 Interface de Linha de Comando (CLI)

```text
./v2/build/<profile>/build_bench_kernels \
  --samples 50000 \
  --warmup 5000 \
  --batch-size 256 \
  --batches 2000 \
  --integrity-iters 200000 \
  --core-t1 auto \
  --core-t2 auto \
  --mlock 0 \
  --rt-fifo 0 \
  [--allow-single-core] \
  --output v2/results/hw_bench/bench_<host>_<arch>.json
```

| Flag | Default | Significado |
| :--- | :--- | :--- |
| `--samples N` | `50000` | Número de medições individuais (`per_call_ns`) por bancada (mínimo `100`, máximo `1000000`). |
| `--warmup W` | `5000` | Iterações de aquecimento antes de iniciar o registro de amostras. |
| `--batch-size K` | `256` | Número de chamadas consecutivas por lote independente na medição `batch_amortized_ns` dos microkernels (mínimo `16`, máximo `4096`). |
| `--batches B` | `2000` | Número de lotes independentes medidos por microkernel para cálculo de percentis amortizados (mínimo `100`, máximo `50000`). |
| `--integrity-iters I` | `200000` | Número de verificações da bancada `integrity_2t` (validação concorrente de `CanIdTripleBuf` e `PerIdKvTripleBuf`). |
| `--core-t1 SPEC` | `auto` | Núcleo para a **Thread 1 (leitor do caminho crítico)**. `auto` escolhe o **último** CPU ID presente na máscara efetiva de `sched_getaffinity()`. |
| `--core-t2 SPEC` | `auto` | Núcleo para a **Thread 2 (escritor único C11)**. `auto` escolhe o **penúltimo** CPU ID presente na máscara efetiva de `sched_getaffinity()` (distinto de `core-t1` quando houver `>= 2` CPUs). |
| `--mlock 0\|1` | `0` | Quando `1`, realiza *prefault* de todos os buffers e tenta `mlockall(MCL_CURRENT \| MCL_FUTURE)`. Registra `mlock_active: true\|false` sem abortar caso falte `CAP_IPC_LOCK`. |
| `--rt-fifo PRIO` | `0` | Quando `PRIO > 0` (ex.: `80`), tenta aplicar `SCHED_FIFO` com prioridade `PRIO` na Thread 1; se falhar por falta de privilégio (`CAP_SYS_NICE`), registra `rt_fifo_active: false` e mantém a política atual (tipicamente `SCHED_OTHER`). |
| `--allow-single-core` | *(desligada)* | Permite executar em ambientes com `< 2` CPUs (ou `core-t1 == core-t2`) **estritamente** para *smoke tests* não-multicore; registra `allow_single_core_override: true` e é rejeitada por padrão pelo comparador. |
| `--output PATH` | stdout | Caminho do relatório JSON de saída (com checagem de erro em `fopen`/`fflush`/`fclose`). |

#### Regras de afinidade, escalonamento e tratamento de erros `pthread`
- O harness consulta `sched_getaffinity(0, sizeof(mask), &mask)` em vez de assumir IDs contíguos `0..nproc-1` (seguro sob `cpuset`, containers ou CPUs offline).
- **Exigência estrita multicore por padrão:** sem `--allow-single-core`, o executável exige `>= 2` CPUs disponíveis e `core-t1 != core-t2` (falhando com exit code `1` caso contrário). Todos os códigos de retorno de `pthread_setaffinity_np`, `pthread_create`, `pthread_join`, `pthread_barrier_init`, `pthread_barrier_wait` (aceitando `0` ou `PTHREAD_BARRIER_SERIAL_THREAD`) e `pthread_barrier_destroy` são verificados, encerrando com erro diagnóstico (`strerror(rc)`) em caso de falha.
- Se o usuário passar um ID explícito ausente da máscara efetiva, o executável **falha com erro claro** (exit code `1`).
- Nas bancadas `contended_*` e `integrity_2t`, tanto Thread 1 quanto Thread 2 chamam `sched_getcpu()` dentro da própria thread após `pthread_setaffinity_np()` e registram `t1_cpu_observed`, `t2_cpu_observed` e `distinct_cores_verified = (t1_cpu != t2_cpu)` no JSON. Sem `--allow-single-core`, `distinct_cores_verified == true` é **condição obrigatória** de `integrity_ok`, dos 4 gates `contended_*` e da validação no comparador. *(Nota de topologia: `sched_getcpu()` verifica IDs de CPU lógicos distintos; em plataformas sem SMT, como o Cortex-A72 da Raspberry Pi 4, CPUs lógicos distintos correspondem sempre a núcleos físicos distintos, ao passo que em CPUs x86-64 com SMT dois IDs lógicos podem compartilhar o mesmo núcleo físico.)*
- O JSON registra explicitamente `t1_sched_policy` (`SCHED_OTHER`, `SCHED_FIFO`, etc.) e `t1_sched_priority`. Thread 1 é sempre referenciada como **leitor do caminho crítico** (não como thread RT *hard real-time* sob `SCHED_OTHER`).
- **Pré-toque de páginas (*prefault*) e cobertura transparente:** antes de `mlockall()` e antes de criar qualquer thread (estritamente *single-threaded*), todos os arrays de amostras, fixtures de tráfego e estruturas alocadas (`l0_s512`, `l0_s16384`, `caches`, `l1`, `l2`, `l3_attn`, `l3_linear`) têm suas páginas tocadas (1 acesso a cada `sysconf(_SC_PAGESIZE)` bytes; leitura *volatile* em regiões já zeradas contendo campos `_Atomic`, leitura+escrita nos demais buffers). O JSON registra `prefault_summary` (`regions_touched`, `bytes_touched`, `scope: "all_fixture_and_sample_buffers"` e nota explícita de que pilhas de threads criadas por `pthread_create` e alocações internas da `glibc`/loader permanecem fora desse escopo sem `mlockall`). `getrusage(RUSAGE_SELF, ...)` é lido antes e depois da suíte para registrar `page_faults_minor_delta` e `page_faults_major_delta`.

### 4.2 Dimensionamento das Estruturas e Fixtures Sintéticas Determinísticas

Todas as estruturas espelham a topologia de produção da `v2.0` (`v2/run_step3d_marco3_eval.py` e `v2/results/step2b_level2_benchmark.json`), construídas deterministicamente via PRNG `SplitMix64` (seed fixa `0xC4A195002026ULL`) **sem qualquer arquivo externo ou dependência de Python**:

1. **Caches C11 (`ips_c11_create`):**
   - `allow_sets = 128` (`512` slots, 4 vias), `block_prefix_sets = 64` (`256` slots), `block_full_sets = 64` (`256` slots), `c1_quar_sets = 64` (`256` slots), `stage2_q_max = 64`.
   - **Controle estrito de `uses_left`, TTL e colisões de hash (sem evicção):**
     - Como `consume_slot_use_gen()` (`ips_caches_c11.c:361-385`) decrementa atomicamente `uses_left` (`uint16_t`, teto **`65.535`**), um único slot esgotaria facilmente durante `N = 50.000` + `W = 5.000` + `B * K = 512.000` consultas.
     - O pool de chaves de hit (`128` chaves para `Cache2_ALLOW` e `64` chaves para `Cache2_BLOCK_FULL`) é selecionado garantindo **zero colisões de evicção** (cada chave inserida é verificada após popular todo o pool; apenas conjuntos onde todas as chaves sobrevivem simultaneamente são aceitos).
     - Todas as entradas de hit são inseridas com `uses_left = 65535u` (`UINT16_MAX`) e `expires_ns = BENCH_TTL_FAR_NS` (`1ULL << 60`, muito acima do `now_ns` usado nas consultas).
     - Uma função auxiliar `refresh_cache_quotas()` re-insere/renova `uses_left = 65535u` **estritamente fora do trecho cronometrado** (antes de cada bancada, entre os `B` lotes independentes da medição em lote, e em blocos seguros de no máximo `32.768` consultas por chave nas medições individuais).
     - O pool de chaves de **miss** (usado em `path_d4_miss_*`, `path_d7_audit`, `contended_d4_miss_s512` e `contended_d7_audit`) usa chaves explicitamente verificadas como ausentes da tabela consultada e disjuntas das chaves escritas por Thread 2.
     - **Construção determinística de sobreposição de conjunto (`set_overlap_verified`):** para garantir que, em `contended_d4_miss_s512` (`Cache2_ALLOW` e `Cache2_BLOCK_PREFIX`) e `contended_d7_audit` (`Cache2_BLOCK_FULL`), a chave de miss `K_miss` lida por Thread 1 e a chave `K_write != K_miss` escrita por Thread 2 mapeiem para o **exato mesmo `set_idx`** sem duplicar a função de hash interna `splitmix64`, o harness executa na fase de setup (sobre uma tabela auxiliar/antes da coleta) `ips_c11_test_set_slot_contended(st, table_kind, K_miss, 1)` (API pública em `ips_caches_c11.h:299`), busca a primeira chave candidata `K_write != K_miss` cujo `lookup` retorne `contended == 1`, e restaura imediatamente `make_odd = 0`. Como há apenas `128`/`64` conjuntos, o setup completa em microssegundos e permanece válido mesmo se o hash interno mudar.

2. **Nível 0 (`QuantIForestModel`) — Duas Fixtures Sintéticas Determinísticas:**
   *(Nota: são árvores sintéticas de tamanho e profundidade matematicamente exatos — **não** os modelos treinados reais da `v2.0`.)*
   - **`L0_DEFAULT_S512` (porte comparável ao padrão `v2.0`):** `n_trees = 100`, `n_features = 5`, árvores binárias completas de profundidade `d = 7` (`2^(7+1) - 1 = 255` nós por árvore; **`total_nodes = 25.500`** exatos; `25.500 * 8 B = 204.000 B` de nós + `400 B` offsets ≈ `200 KiB`, comparável aos `24.314` nós de `Fuzzing_8F_T100_S512` em `v2/results/level0_benchmark.json`). Profundidade média exata percorrida: **`7.0`**.
   - **`L0_STRESS_S16384` (*synthetic cache-pressure workload*):** `n_trees = 100`, `n_features = 5`, árvores binárias completas de profundidade `d = 10` (`2^(10+1) - 1 = 2.047` nós por árvore; **`total_nodes = 204.700`** exatos; `204.700 * 8 B = 1.637.600 B` de nós ≈ `1,56 MiB`, comparável aos `198.798` nós de `Drive Gear` em `v2/results/level0_benchmark.json`). Profundidade média exata percorrida: **`10.0`**.
   - *Ressalva explícita:* embora `1,56 MiB` exceda a cache L2 de `1 MiB` do Cortex-A72, cada consulta individual percorre apenas um caminho por árvore (`10` nós × `100` árvores); portanto esta bancada caracteriza **pressão sintética sobre a hierarquia de cache**, sem afirmar uma taxa específica de L2 cache misses (que exigiria contadores de hardware PMU/`perf`).
   - Cada folha recebe `right = (uint16_t)(d << 8)` (em Q8.8), e os limiares internos `thresh` são sorteados em `[32..224]` sobre entradas `uint8_t` uniformes em `[0..255]`, garantindo travessia aleatória real entre todos os caminhos de comprimento `d`. O JSON reporta `l0_s512_total_nodes`, `l0_s512_avg_depth_observed`, `l0_s16384_total_nodes` e `l0_s16384_avg_depth_observed`.

3. **Nível 1 (`Level1Engine`):**
   - `46` CAN IDs registrados e calibrados (`L1_MODE_OPEN_PNP`, `g_max = 2`, `beta_ema = 0.5`, `eps_payload = 0.5`), com estados temporais aquecidos (`warmup_count >= 16`) nos *Triple Buffers*.

4. **Nível 2 (`Level2Engine`):**
   - `L2_VAR_AR_I16` (variante principal da `v2.0`) com `42` IDs treinados (mesma contagem de `OpelAstra_85IDs`), pesos não-nulos determinísticos, `active_mask = 0x1F`, e histórico causal de 4 quadros já aquecido por slot (garantindo `ready == 1`).

5. **Nível 3 (`Level3Engine`):**
   - `L3_VAR_ATTN` (variante principal, `2` heads, `d_k = 8`, `K = 16` parceiros válidos e frescos — pior caso `L3_MAX_PARTNERS = 16`) e `L3_VAR_LINEAR` (controle, `K = 16`), com `8` slots calibrados (`max_calibrated = 8`) e `46` slots populados em `PerIdKVCache`.
   - **Controle estrito de todas as invariantes de `l3_partner_entry_is_valid()` (`level3_cross_id.c:400-417`):** para cada um dos `K = 16` parceiros `m`, a fixture garante explicitamente as seis condições exigidas pela função:
     1. `e->valid == 1u` (todos os `46` slots recebem commit inicial em `level3_t2_commit_kv()` com `clear_suspect = 1`);
     2. `atomic_load(&eng->suspect_masked[m]) == 0u`;
     3. `eng->t1_local_suspect_until_ns[m] == 0ULL` (ou estritamente menor que `ts_ns` do leitor);
     4. `e->frame_seq < seq_t`;
     5. `ts_ns >= e->ts_ns`;
     6. `ts_ns - e->ts_ns <= eng->slot_stats[m].t_max_ns`.
   - Para manter as condições 4–6 verdadeiras mesmo sob escrita contínua da Thread 2, as bancadas de latência configuram `t_max_ns = BENCH_L3_TMAX_NS` (`1ULL << 50`) e mantêm `seq_t` e `ts_ns` de Thread 1 **estritamente acima** do teto máximo que Thread 2 pode atingir durante a bancada (`seq_t = BENCH_READER_SEQ_CEIL = (1ULL << 50)` e `ts_ns = BENCH_READER_TS_CEIL = (1ULL << 50)`, enquanto commits usam `seq` em `[1 .. 10^9]` e `ts_ns = 10^9 + seq * 1000`). Isso impede qualquer saída antecipada silenciosa (`valid_count < 16`) por avanço da Thread 2.

### 4.3 Matriz Completa de Bancadas (22 Bancadas) e Gates de Cobertura

Toda bancada possui um **gate semântico obrigatório**: se o caminho pretendido não for efetivamente exercitado (por ex. esgotamento de quota, rejeição de commit por sequência não-monotônica ou rejeição de parceiro em L3), o executável encerra com **exit code `3`** (falha de validade da bancada).

#### A. Calibração do Relógio (1 bancada)
1. `timer_overhead`: `N` leituras consecutivas de `clock_gettime(CLOCK_MONOTONIC_RAW)` sem carga útil (`p50`, `p95`, `p99`, `p99_9`, `max`, `mean`).

#### B. Integridade Semântica Concorrente — 2 Threads, Fora da Cronometragem (1 bancada)
2. `integrity_2t` (`--integrity-iters I` verificações):
   - Thread 2 (escritor único em `core-t2`) realiza commits continuamente com `frame_seq` estritamente crescente em `level2_t2_commit_and_precompute()` (atualizando `CanIdTripleBuf`) e `level3_t2_commit_kv()` (atualizando `PerIdKvTripleBuf` para os 16 slots parceiros), usando geração determinística vinculada a `seq` e `slot`:
     - `payload[k] = (uint8_t)((seq * 31u + slot * 17u + k * 7u) & 0xFFu)`
     - `ts_ns = 1000000000ULL + seq * 1000ULL`
   - Thread 1 (leitor exclusivo em `core-t1`) executa em laço:
     - **Checagem `CanIdTripleBuf`:** chama `ips_c11_t1_read_temporal(caches, slot)` e verifica monotonicidade (`seq_now >= seq_prev[slot]`), `ts_ns == expected_ts(seq_now)` e igualdade exata dos 8 bytes de `last_payload`.
     - **Checagem `PerIdKvTripleBuf` (via `level3_eval_phase_a` real, sem alterar `level3_cross_id.c`):** chama `level3_eval_phase_a(l3_attn, target_slot, BENCH_READER_SEQ_CEIL, BENCH_READER_TS_CEIL)` — que invoca `kv_t1_acquire()` internamente — e imediatamente inspeciona `const PerIdKvEntry *e = &l3_attn->kv_cache[m].buf[l3_attn->kv_cache[m].read_idx]` para cada parceiro `m` (seguro em SPSC porque `read_idx` é propriedade exclusiva de Thread 1 e Thread 2 nunca escreve no buffer indexado por `read_idx` até o próximo `atomic_exchange` de Thread 1). Verifica:
       1. `e->valid == 1u`;
       2. `e->frame_seq >= kv_prev_seq[m]`;
       3. `e->ts_ns == expected_ts(e->frame_seq)`;
       4. `|e->x_norm[b] - expected_x_norm(e->frame_seq, m, b)| <= 1e-6f` para `b = 0..7`;
       5. `|e->k_proj[d] - (W_K * expected_x_norm + b_K)[d]| <= 1e-5f` para `d = 0..15`.
   - **Gate:** `torn_read_errors == 0 && kv_torn_read_errors == 0 && kv_updates_observed > 0` (exit code `2` em caso de violação).

#### C. Microkernels Isolados (11 bancadas — `per_call_ns` + `batch_amortized_ns`)
3. `k_l0_s512` — `quant_iforest_depth_sum_q8_one(L0_DEFAULT_S512)` | Gate: `avg_depth == 7.0`.
4. `k_l0_s16384` — `quant_iforest_depth_sum_q8_one(L0_STRESS_S16384)` | Gate: `avg_depth == 10.0`.
5. `k_cache_allow` — `ips_c11_lookup_allow` | Gate: `hits == total_calls`.
6. `k_cache_block_full` — `ips_c11_lookup_block_full` (75 bits) | Gate: `hits == total_calls`.
7. `k_l1_a_b1` — `level1_eval_phase_a` + `level1_eval_phase_b1` | Gate: `warmed_up == total_calls`.
8. `k_l2_b1_ar4_i16` — `level2_eval_phase_b1` (`L2_VAR_AR_I16`) | Gate: `ready == total_calls`.
9. `k_l2_c_ar4_i16` — `level2_t2_commit_and_precompute` (`L2_VAR_AR_I16`, `frame_seq` crescente) | Gate: `commits_accepted == total_calls`.
10. `k_l3_a_attn_k16` — `level3_eval_phase_a` (`L3_VAR_ATTN`, `K = 16`) | Gate: `l3_available == total_calls && valid_partners_min == 16`.
11. `k_l3_a_linear_k16` — `level3_eval_phase_a` (`L3_VAR_LINEAR`, `K = 16`) | Gate: `l3_available == total_calls && valid_partners_min == 16`.
12. `k_l3_b1_attn` — `level3_eval_phase_b1` (`L3_VAR_ATTN`), recebendo um `L3PhaseAResult` válido (`l3_available == 1`, `valid_partners_count == 16`) pré-computado por `level3_eval_phase_a()` **fora** do intervalo cronometrado | Gate: `l3_available == total_calls`.
13. `k_l3_c_attn` — `level3_t2_commit_kv` (`L3_VAR_ATTN`, `frame_seq` crescente) | Gate: `commits_accepted == total_calls`.

#### D. Sequências Compostas Representativas do Caminho Crítico — Leitor Isolado (5 bancadas)
*(Medem sequências compostas representativas das chamadas C11 acionadas por `Level3CrossIdPolicy` / `Level2Policy`, **sem** a lógica de orquestração Python e **sem** FFI. Para isolar cada orçamento temporal sem incluir o custo da fase anterior, os resultados prévios necessários são preparados **fora** do intervalo cronometrado: `path_d4_*` e `contended_d4_miss_s512` recebem `Level1PhaseAResult` e `L3PhaseAResult` pré-computados; `path_d7_audit` e `contended_d7_audit` recebem o estado lógico de uma autorização obtida previamente na Fase B1 (`cur_allow_hit = 1` e `expected_suffix` de 24 bits).)*

14. `path_phase_a` — `level1_eval_phase_a` + `level3_eval_phase_a` (`L3_VAR_ATTN`, `K = 16`) | Gate: `l3_available == N && valid_partners_min == 16`.
15. `path_d4_fast_hit` — `lookup_block_prefix` (miss) → `t1_quarantine_check` (miss) → `lookup_quarantine` (miss) → `level2_eval_phase_b1` → `level3_eval_phase_b1` → `lookup_allow` (**hit**) | Gate: `allow_hits == N && l2_ready == N && l3_available == N`.
16. `path_d4_miss_s512` — mesma sequência de `path_d4_fast_hit` com **miss** em `Cache2_ALLOW` → `quant_iforest_depth_sum_q8_one(L0_DEFAULT_S512)` | Gate: `allow_hits == 0 && l2_ready == N && l3_available == N`.
17. `path_d4_miss_s16384` — mesma sequência de `path_d4_fast_hit` com **miss** em `Cache2_ALLOW` → `quant_iforest_depth_sum_q8_one(L0_STRESS_S16384)` | Gate: `allow_hits == 0 && l2_ready == N && l3_available == N`.
18. `path_d7_audit` — espelha o ramo de auditoria de sufixo de `on_phase_b2` (`v2/level2_policy.py:1030-1069`): `ips_c11_lookup_block_full` (**miss**, pois `hit` ou `contended` encerrariam com `BLOCK_D7` antes da auditoria!) → estado prévio `cur_allow_hit = 1` → `ips_pack_suffix24` + comparação de 24 bits com `expected_suffix` (5% dos quadros com divergência acionando apenas `ips_c11_t1_quarantine_add`, respeitando o contrato *single-writer* de Thread 1 em C11; o anel privado `t1_local_quar` é limpo no teardown fora da cronometragem). *(O caminho mutuamente exclusivo de bloqueio imediato por hit em `Cache2_BLOCK_FULL` é coberto por `k_cache_block_full` e `contended_d7_block_lookup`.)* | Gate: `block_full_hits == 0 && suffix_audits == N && suffix_divergences == expected_5pct`.

#### E. Sequências Compostas sob Contenção Real de 2 Threads (4 bancadas)
*(Medição pura de latência em Thread 1 sem verificações semânticas extras dentro do laço cronometrado, enquanto Thread 2 realiza escritas contínuas concorrentes em `core-t2` com `frame_seq` crescente.)*

**Protocolo obrigatório de sincronização, sobreposição e sub-distribuições puras (todas as 4 bancadas):**
1. Thread 2 entra em execução, fixa afinidade em `core-t2`, registra `t2_cpu_observed = sched_getcpu()` e aguarda em `pthread_barrier_wait(&start_barrier)` junto com Thread 1 (após Thread 1 fixar `core-t1` e registrar `t1_cpu_observed`).
2. Thread 2 permanece em laço contínuo de escrita **até** Thread 1 concluir todas as `W + N` iterações e sinalizar `atomic_store_explicit(&stop_flag, 1, memory_order_release)` (impedindo que Thread 2 termine antes da janela de medição de Thread 1).
3. Para medir progresso **contínuo** do escritor ao longo de toda a janela (sem depender de uma flag tautológica `writer_active`), Thread 1 divide as `N` iterações cronometradas em `S = clamp(N / 250, 1, 20)` sub-janelas iguais (`S = 20` para qualquer coleta com `N >= 5.000`, `8` para `N = 2.000`, `4` para `N = 1.000`), lê `writer_commits` nos contornos de cada sub-janela **fora** do trecho `t0..t1`, e registra explicitamente **três níveis distintos**:
   - **Concorrência ativa:** `distinct_cores_verified` (`t1_cpu != t2_cpu`, obrigatório por padrão), `writer_commits_during_reader = c1 - c0` (gate `> 0`), `subwindows_total`, `subwindows_with_writer_progress` (gate estrito `== subwindows_total`), `writer_commits_per_subwindow_min` (gate estrito `> 0`) e `writer_commits_per_subwindow_max`;
   - **Sobreposição de acessos:** `updates_observed_by_reader` (diferença de `frame_seq` / `seq_ver` efetivamente observada por Thread 1 entre início e fim da janela, gate `> 0` em todas as 4 bancadas `contended_*`) e `set_overlap_verified` (nas bancadas de cache com `K_miss` e `K_write` no mesmo `set_idx`);
   - **Contenção observada no Seqlock:** `seqlock_contended_*` (reportada sem exigir mínimo arbitrário, pois depende da duração da janela e do escalonamento do SO).
4. **Separação de sub-distribuições puras:** para evitar misturar saídas antecipadas *fail-closed* com o caminho completo nas razões `contended / isolated`, as bancadas `contended_d4_miss_s512`, `contended_d7_audit` e `contended_d7_block_lookup` mantêm `per_call_ns` (agregado operacional total de `N` amostras, usado para *deadline misses*) **e** emitem sub-distribuições separadas por ramo (com campos `null` quando `n_samples == 0`).

19. `contended_phase_a` — T1 executa `path_phase_a` (`seq_t = BENCH_READER_SEQ_CEIL`, `ts_ns = BENCH_READER_TS_CEIL`); T2 executa continuamente `level2_t2_commit_and_precompute` + `level3_t2_commit_kv` nos 16 slots parceiros | Gate: `distinct_cores_verified && l3_available == N && valid_partners_min == 16 && writer_commits_during_reader > 0 && subwindows_with_writer_progress == subwindows_total && writer_commits_per_subwindow_min > 0 && updates_observed_by_reader > 0`.
20. `contended_d4_miss_s512` — T1 executa `path_d4_miss_s512` sobre `K_miss` (com `Level1PhaseAResult` e `L3PhaseAResult` pré-computados); T2 atualiza continuamente `K_write != K_miss` no **mesmo `set_idx`** de `Cache2_ALLOW` e `Cache2_BLOCK_PREFIX` (`set_overlap_verified == true`), além de `CanIdTripleBuf` e `PerIdKvTripleBuf`. Seguindo `level3_policy.py:604-610` e `747-748`, se `lookup_block_prefix` retornar `contended == 1`, a iteração encerra cedo (*fail-closed*) sem executar L0 (`per_call_contended_early_exit_ns`); se apenas `lookup_allow` retornar `contended == 1`, o fluxo segue normalmente para L0 (`per_call_full_path_ns`) | Gate: `distinct_cores_verified && block_prefix_hits == 0 && allow_hits == 0 && set_overlap_verified == true && (l0_evals + prefix_contended_early_exit == N) && l0_evals > 0 && writer_commits_during_reader > 0 && subwindows_with_writer_progress == subwindows_total && writer_commits_per_subwindow_min > 0 && updates_observed_by_reader > 0`. Registra `seqlock_contended_d4_prefix` e `seqlock_contended_d4_allow`.
21. `contended_d7_audit` — T1 executa `path_d7_audit` (`K_miss` em `Cache2_BLOCK_FULL`, estado prévio `cur_allow_hit = 1` / `expected_suffix`); T2 atualiza continuamente `K_write != K_miss` no **mesmo `set_idx`** de `Cache2_BLOCK_FULL` (`set_overlap_verified == true`). Se `lookup_block_full` retornar `contended == 1`, a iteração retorna imediatamente (*fail-closed*, sem auditar sufixo → `per_call_contended_early_exit_ns`); caso contrário, executa `ips_pack_suffix24` e comparação de sufixo (`per_call_audit_completed_ns`). `updates_observed_by_reader` é medido somando `(delta seq_ver) >> 1` das 4 vias de `d7_set_idx` antes e depois da janela | Gate: `distinct_cores_verified && block_full_hits == 0 && set_overlap_verified == true && (suffix_audits + seqlock_contended_d7_audit == N) && suffix_audits > 0 && writer_commits_during_reader > 0 && subwindows_with_writer_progress == subwindows_total && writer_commits_per_subwindow_min > 0 && updates_observed_by_reader > 0`.
22. `contended_d7_block_lookup` — mede o caminho de bloqueio por assinatura completa sob contenção: T1 consulta continuamente o pool `K_hit` (`<= 64` chaves sem evicção) em `Cache2_BLOCK_FULL`; T2 atualiza continuamente essas mesmas entradas **in-place** com `uses_left = 65535u` e `expires_ns = BENCH_TTL_FAR_NS` (retorno imediato `BLOCK_D7`, sem auditoria de sufixo), separando `per_call_hit_ns` e `per_call_contended_ns` | Gate: `distinct_cores_verified && (block_full_hits + seqlock_contended_d7_block == N) && block_full_hits > 0 && writer_commits_during_reader > 0 && subwindows_with_writer_progress == subwindows_total && writer_commits_per_subwindow_min > 0 && updates_observed_by_reader > 0`.

### 4.4 Política Estatística: Individual vs. Lotes Independentes

- **Medição individual (`per_call_ns`):** executa `clock_gettime(CLOCK_MONOTONIC_RAW)` antes e depois de cada chamada. **Nunca** subtrai a média/mediana do timer de amostras individuais (subtração ingênua distorce a distribuição e pode gerar zeros/negativos). Para microkernels sub-microssegundo (onde `timer_overhead_ns` é da mesma ordem de grandeza), `per_call_ns` representa a distribuição bruta observada *incluindo* o instrumento e barreiras do compilador.
- **Medição por lotes independentes (`batch_amortized_ns`):** para os 11 microkernels, executa `B` lotes independentes (`--batches 2000`), cada um medindo `K` chamadas consecutivas (`--batch-size 256`) com um único par de `clock_gettime` fora do laço interno (e com `refresh_cache_quotas()` fora do lote), armazenando `sample_b = (double)(t1 - t0) / (double)K` em nanossegundos. Calcula `mean`, `p50`, `p95`, `p99`, `p99_9` e `max` sobre as `B` médias de lote.
  - **Interpretação rigorosa:** percentis de `batch_amortized_ns` caracterizam a **estabilidade do custo médio amortizado por bloco** (úteis para comparar microkernels de `30–300 ns` diluindo o custo do relógio), **não** são equivalentes aos percentis de chamadas individuais (a média sobre `K` chamadas suaviza picos isolados). As avaliações de *deadline miss* dos caminhos compostos usam **exclusivamente `per_call_ns`**.
- **Prevenção de DCE (*Dead-Code Elimination*):** todos os retornos dos kernels são misturados em um `volatile uint64_t sink` salvo em `checksum_sink`. Ordenação `qsort` para percentis ocorre estritamente após o encerramento de cada bancada.

### 4.5 Envelopes Temporais CAN 2.0A (500 kbps)

Alinhados exatamente com `SimConfigV2` em `v2/sim_can_v2.py:93-115` (`wire_budget_phase_a_ns = 80_000`, `phase_a_margin_ns = 10_000`, `wire_budget_d4_ns = 86_000`, `wire_budget_d7_ns = 38_000`), separando explicitamente o **limite físico bruto** do **orçamento de execução**:

| Chave JSON | Significado | `hw_overhead_ns` | Fase A | Fase B1 / D4 | Fase B2 / D7 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `wire_raw` | Limite físico bruto de fio (sem margem) | `0 µs` | **`80 µs`** | `86 µs` | `38 µs` |
| `code_hw_0us` | Orçamento de execução (`wire - hw - margin`) | `0 µs` | **`70 µs`** | `86 µs` | `38 µs` |
| `code_hw_2us` | Orçamento com front-end rápido | `2 µs` | **`68 µs`** | `84 µs` | `36 µs` |
| `code_hw_10us` | Orçamento conservador (Marco 3) | `10 µs` | **`60 µs`** | `76 µs` | `28 µs` |

### 4.6 Contabilização de Memória e Esquema do Relatório JSON (`schema_version: "1.3"`)

O relatório diferencia explicitamente três grandezas de memória (evitando a expressão ambígua "footprint exato"):
- **`logical_bytes`:** tamanho lógico dos dados retornado pelas funções `*_memory_bytes()` de cada módulo C11 (sem o arredondamento de `aligned_alloc`);
- **`allocated_bytes`:** total efetivamente solicitado às funções de alocação considerando o arredondamento para múltiplos de 64 bytes (`align64`) empregado em `quant_iforest.c`, `ips_caches_c11.c` e `level2_predictor.c` (por exemplo, para `L0_DEFAULT_S512`: `sizeof(QuantIForestModel) + align64(400) + align64(204000) = 48 + 448 + 204032 = 204528 B`, contra `204448 B` lógicos);
- **`process_bytes`:** memória residente observada pelo processo via `/proc/self/status` (`proc_vm_rss_bytes` e `proc_vm_hwm_bytes`).

> **Nota:** O conteúdo JSON abaixo é **exclusivamente ilustrativo**. Os valores numéricos são fictícios e servem apenas para demonstrar o formato do relatório; não representam medições, resultados esperados nem critérios de desempenho.

```json
{
  "schema_version": "1.3",
  "generated_at_utc": "2026-12-17T23:00:00Z",
  "build_info": {
    "profile": "rpi4",
    "compiler": "gcc 12.2.0",
    "arch_macro": "aarch64",
    "sizeof_void_ptr": 8,
    "atomic_char_lock_free": 2,
    "atomic_int_lock_free": 2,
    "runtime_all_atomic_lock_free": true,
    "cflags": "-std=c11 -O3 -Wall -Wextra -Werror -fPIC -mcpu=cortex-a72"
  },
  "cpu_info": {
    "machine": "aarch64",
    "implementer": "0x41",
    "part": "0xd08",
    "model_name": "Cortex-A72"
  },
  "runtime_env": {
    "n_samples": 50000,
    "warmup": 5000,
    "batch_size": 256,
    "batches": 2000,
    "integrity_iters": 200000,
    "affinity_available_cpus": [0, 1, 2, 3],
    "t1_cpu_requested": 3,
    "t2_cpu_requested": 2,
    "t1_cpu_observed": 3,
    "t2_cpu_observed": 2,
    "allow_single_core_override": false,
    "distinct_cores_verified": true,
    "t1_sched_policy": "SCHED_OTHER",
    "t1_sched_priority": 0,
    "rt_fifo_requested": 0,
    "rt_fifo_active": false,
    "mlock_requested": false,
    "mlock_active": false,
    "prefault_summary": {
      "regions_touched": 51,
      "bytes_touched": 3600000,
      "scope": "all_fixture_and_sample_buffers",
      "excludes_note": "Excludes pthread_create thread stacks and glibc/loader internal allocations unless mlockall(MCL_CURRENT|MCL_FUTURE) is active."
    },
    "page_faults_minor_delta": 0,
    "page_faults_major_delta": 0
  },
  "fixtures": {
    "is_synthetic": true,
    "l0_s512_total_nodes": 25500,
    "l0_s512_avg_depth_observed": 7.0,
    "l0_s16384_total_nodes": 204700,
    "l0_s16384_avg_depth_observed": 10.0,
    "allow_pool_size": 128,
    "block_full_pool_size": 64
  },
  "memory_bytes": {
    "logical_bytes": {
      "l0_s512": 204448,
      "l0_s16384": 1638048,
      "caches_c11": 74000,
      "level1": 10000,
      "level2_ar4_i16": 57424,
      "level3_attn_k16": 90000,
      "rt_total_with_s512": 435872
    },
    "allocated_bytes": {
      "l0_s512": 204528,
      "l0_s16384": 1638144,
      "caches_c11": 74240,
      "level1": 10000,
      "level2_ar4_i16": 57536,
      "level3_attn_k16": 90000,
      "rt_total_with_s512": 436304
    },
    "process_bytes": {
      "proc_vm_rss_bytes": 4194304,
      "proc_vm_hwm_bytes": 4194304
    }
  },
  "timer_overhead_ns": { "p50_ns": 20.0, "p95_ns": 25.0, "p99_ns": 32.0, "p99_9_ns": 45.0, "max_ns": 120.0, "mean_ns": 21.5 },
  "deadlines_ns": {
    "wire_raw":     { "phase_a": 80000, "d4": 86000, "d7": 38000 },
    "code_hw_0us":  { "phase_a": 70000, "d4": 86000, "d7": 38000 },
    "code_hw_2us":  { "phase_a": 68000, "d4": 84000, "d7": 36000 },
    "code_hw_10us": { "phase_a": 60000, "d4": 76000, "d7": 28000 }
  },
  "integrity_2t": {
    "iterations": 200000,
    "temporal_torn_read_errors": 0,
    "kv_torn_read_errors": 0,
    "kv_updates_observed": 42000,
    "writer_commits_during_reader": 310000,
    "subwindows_total": 20,
    "subwindows_with_writer_progress": 20,
    "writer_commits_per_subwindow_min": 14000,
    "writer_commits_per_subwindow_max": 17000,
    "distinct_cores_verified": true,
    "gate_passed": true
  },
  "benchmarks": {
    "k_cache_allow": {
      "per_call_ns": { "n_samples": 50000, "mean_ns": 62.1, "p50_ns": 58.0, "p95_ns": 72.0, "p99_ns": 85.0, "p99_9_ns": 140.0, "max_ns": 1800.0 },
      "batch_amortized_ns": { "batch_size": 256, "n_batches": 2000, "mean_ns": 31.4, "p50_ns": 31.1, "p95_ns": 33.2, "p99_ns": 35.8, "p99_9_ns": 41.0, "max_ns": 68.5 },
      "coverage": { "hits": 562000, "total_calls": 562000, "gate_passed": true }
    },
    "contended_d7_audit": {
      "per_call_ns": { "n_samples": 50000, "mean_ns": 120.0, "p50_ns": 110.0, "p95_ns": 145.0, "p99_ns": 190.0, "p99_9_ns": 620.0, "max_ns": 4100.0 },
      "per_call_audit_completed_ns": { "n_samples": 49996, "mean_ns": 120.0, "p50_ns": 110.0, "p95_ns": 145.0, "p99_ns": 190.0, "p99_9_ns": 620.0, "max_ns": 4100.0 },
      "per_call_contended_early_exit_ns": { "n_samples": 4, "mean_ns": 95.0, "p50_ns": 92.0, "p95_ns": 108.0, "p99_ns": 109.0, "p99_9_ns": 110.0, "max_ns": 110.0 },
      "misses": { "wire_raw": 0, "code_hw_0us": 0, "code_hw_2us": 0, "code_hw_10us": 0 },
      "overlap": {
        "distinct_cores_verified": true,
        "set_overlap_verified": true,
        "writer_commits_during_reader": 210000,
        "subwindows_total": 20,
        "subwindows_with_writer_progress": 20,
        "writer_commits_per_subwindow_min": 9500,
        "writer_commits_per_subwindow_max": 11500,
        "updates_observed_by_reader": 18000,
        "seqlock_contended": 4
      },
      "coverage": { "block_full_hits": 0, "suffix_audits": 49996, "seqlock_contended": 4, "total_calls": 50000, "gate_passed": true }
    }
  },
  "checksum_sink": "0x0123456789abcdef"
}
```

---

## 5. Script Plug-and-Play para Raspberry Pi 4 e Comparador

### 5.1 `v2/scripts/run_rpi4_bench.sh`

Script bash autocontido (requer apenas `gcc`, `make` e utilitários padrão Linux; `vcgencmd` opcional com fallback gracioso):

```text
bash v2/scripts/run_rpi4_bench.sh \
  [--profile rpi4|portable|native] \
  [--runs 3] \
  [--samples 50000] \
  [--core-t1 auto] \
  [--core-t2 auto] \
  [--mlock 0|1] \
  [--rt-fifo 0] \
  [--out-dir v2/results/hw_bench]
```

**Fluxo de execução:**
1. **Detecção do ambiente:** coleta `uname -m`, `uname -r`, `/proc/device-tree/model` (se existir), `lscpu` (se disponível), `CPU implementer` / `CPU part` / `model name` de `/proc/cpuinfo`, compilador (`gcc --version | head -n 1`) e `scaling_governor` de `/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor`.
   - Emite aviso visível se o governor não for `performance`, sem modificar configurações do sistema automaticamente (não exige `sudo`).
2. **Compilação isolada no perfil escolhido:** executa `make -C v2 PROFILE=<profile> all bench_kernels test_c11_plain` (os artefatos ficam em `v2/build/<profile>/`, sem contaminar outros perfis).
3. **Gate funcional concorrente:** executa `./v2/build/<profile>/build_test_c11_plain` (`200.000` frames concorrentes); se falhar, aborta antes da coleta temporal.
4. **Múltiplas rodadas independentes (`--runs M`, padrão `3`):**
   - Para cada rodada `r = 1..M`:
     - Captura `throttled_before` via `vcgencmd get_throttled` (se disponível).
     - Inicia um **monitor periódico em background** (amostrando a cada `1 s` temperatura `measure_temp`, clock `measure_clock arm` e `get_throttled`, com limpeza garantida via `trap ... EXIT`) para capturar condições transitórias durante a execução.
     - Executa `./v2/build/<profile>/build_bench_kernels` gravando `bench_<host>_<arch>_<profile>_run<r>.json`.
     - Encerra o monitor periódico e captura `throttled_after`.
5. **Interpretação correta de `vcgencmd get_throttled`:**
   - Salva no `telemetry_<label>_<arch>_<profile>_run<r>.json` tanto os metadados de ambiente (`host`, `label`, `arch`, `kernel_release`, `os_pretty_name`, `gcc_version`, `profile`, `device_tree_model`, `cpu_implementer`, `cpu_part`, `cpu_model`, `cpu_governors` por CPU, `governor_all_performance`, `mlock_requested`, `rt_fifo_requested`) quanto os valores hexadecimais brutos `throttled_before_hex`, `throttled_after_hex` e a série temporal periódica.
   - Separa explicitamente **condições ativas no momento** (bits `0..3`, máscara `0xF`) de **flags históricas desde o boot** (bits `16..19`, máscara `0xF0000`).
   - Sinaliza `throttling_detected_during_run = true` **somente** se:
     - qualquer amostra periódica (ou `before`/`after`) tiver `(val & 0xF) != 0`, **ou**
     - houver novo bit histórico acionado durante a coleta: `((after & ~before) & 0xF0000) != 0`.
   - Flags históricas já presentes antes do início (`(before & 0xF0000) != 0`) são registradas em `prior_boot_sticky_flags_hex` como aviso informativo, sem gerar falso positivo de invalidação da rodada.
6. **Resumo no terminal:** exibe para cada rodada `P50 / P99 / Max` dos caminhos compostos frente aos envelopes (`60/68/70/80 µs` na Fase A; `76/84/86 µs` em D4; `28/36/38 µs` em D7), `temp_max_c`, `freq_min_hz`/`freq_max_hz`, `throttling_detected_during_run` e os gates de integridade (`torn_read_errors`, `kv_torn_read_errors`, `distinct_cores_verified`).

### 5.2 `v2/scripts/compare_arch_benchmarks.py`

Script em biblioteca padrão Python 3 (zero dependência externa) que lê dois ou mais JSONs gerados por `bench_kernels` (suportando também agregação de múltiplas rodadas `run1..runM` por grupo via flag ou diretório):
- Valida `schema_version == "1.3"`, `distinct_cores_verified == true` em `runtime_env`, `integrity_2t` e todas as 4 bancadas `contended_*` (a menos que `--allow-single-core` seja passado explicitamente), `prefault_summary.regions_touched > 0`, `temporal_torn_read_errors == 0`, `kv_torn_read_errors == 0`, `kv_updates_observed > 0`, `gate_passed == true` em todas as 22 bancadas, `writer_commits_during_reader > 0`, `subwindows_with_writer_progress == subwindows_total`, `writer_commits_per_subwindow_min > 0`, `updates_observed_by_reader > 0` em todas as 4 bancadas `contended_*`, consistência de `n_samples` entre `per_call_ns` e as sub-distribuições puras, e `l0_s512_avg_depth_observed == 7.0` / `l0_s16384_avg_depth_observed == 10.0`;
- Exibe tabela Markdown comparativa de `per_call_ns` (`P50`, `P99`, `P99.9`, `Max`, razão `Alvo / Baseline`, mediana e intervalo `min..max` entre rodadas independentes, e *deadline misses* nos 4 envelopes `wire_raw`, `code_hw_0us`, `code_hw_2us`, `code_hw_10us`);
- Exibe tabela separada de `batch_amortized_ns` para os 11 microkernels (claramente rotulada como custo amortizado de lote, não latência individual);
- Exibe o fator de contenção comparando **sub-distribuições puras de caminho completo** contra o baseline isolado (excluindo saídas antecipadas *fail-closed*), mais uma tabela dedicada às sub-distribuições de caminho completo vs. saída antecipada.

---

## 6. Validação Automatizada no CI (`.github/workflows/ci.yml`)

Na branch `rpi4-benchmark`, o workflow `.github/workflows/ci.yml` mantém integralmente o job existente `c11-and-contracts` em `ubuntu-latest` (`x86-64`) — acrescentando nele a execução de `make -C v2 bench_kernels_asan` — e adiciona dois jobs dedicados (garantindo que o gatilho `push` também inclua `rpi4-benchmark` enquanto a branch estiver em desenvolvimento):

1. **`arm64-native-validation` (`runs-on: ubuntu-24.04-arm`):**
   - Executa em **hardware ARM64 nativo** (os runners hospedados pelo GitHub utilizam processadores Cobalt 100 baseados em Neoverse N2, Armv9-A — **não** o Cortex-A72 da Raspberry Pi 4; o job valida portabilidade `aarch64`, concorrência e *smoke test*, nunca reportado como latência da Raspberry Pi 4).
   - Passos:
     - Registra `lscpu`, `CPU implementer`, `CPU part` e `uname -a` no log do job.
     - `make -C v2 PROFILE=portable all bench_kernels test_c11_plain`
     - `./v2/build/portable/build_test_c11_plain` (`200.000` frames concorrentes em hardware ARM64 nativo)
     - Build e execução obrigatória de `v2/build/portable/sanitizers/build_test_c11_asan` e `make -C v2 PROFILE=portable bench_kernels_asan` (`ASan/UBSan` em ARM64); execução diagnóstica/verificada de `v2/build/portable/sanitizers/build_test_c11_tsan` (registrando explicitamente se o kernel do runner tiver incompatibilidade de mapeamento VA com `TSan`).
     - `./v2/build/portable/build_bench_kernels --samples 5000 --warmup 500 --batches 200 --integrity-iters 50000 --output /tmp/bench_ci_arm64.json` + validação estrita via `compare_arch_benchmarks.py` (incluindo `temporal_torn_read_errors == 0`, `kv_torn_read_errors == 0` e `gate_passed == true` nas 22 bancadas).

2. **`rpi4-cross-compile-qemu` (`runs-on: ubuntu-latest`):**
   - Instala `gcc-aarch64-linux-gnu` e `qemu-user`.
   - Compila com `make -C v2 PROFILE=rpi4 CROSS_COMPILE=aarch64-linux-gnu- all bench_kernels test_c11_plain`.
   - Verifica isolamento de build: confirma que `v2/lib*.so` **não** foi criado na raiz de `v2/` (todos os artefatos estão em `v2/build/rpi4/`).
   - Inspeciona o binário e o código gerado:
     - `file v2/build/rpi4/build_bench_kernels` confirma `ELF 64-bit LSB ... ARM aarch64`;
     - `aarch64-linux-gnu-objdump -d v2/build/rpi4/libips_caches_c11.so` verifica e lista instruções atômicas/de barreira ARMv8 válidas (cobrindo tanto LL/SC quanto LSE: `ldar|stlr|ldaxr|stlxr|dmb|cas|ldadd|swp`), sem exigir um único mnemônico fixo.
   - Executa **estritamente como *smoke test* funcional/ABI** (sem alegar validação de tempo nem de modelo de memória em silício ARMv8):
     - `qemu-aarch64 -L /usr/aarch64-linux-gnu ./v2/build/rpi4/build_test_c11_plain`
     - `qemu-aarch64 -L /usr/aarch64-linux-gnu ./v2/build/rpi4/build_bench_kernels --samples 1000 --warmup 100 --batches 100 --integrity-iters 10000 --output /tmp/bench_qemu_smoke.json` (validando apenas `exit_code == 0`, gates de cobertura e integridade do JSON; os tempos do QEMU são explicitamente descartados).

---

## 7. Critérios de Aceite (Pronto para Coleta na Raspberry Pi 4)

1. **Zero regressão na `v2.0` (`x86-64`):** `make -C v2 all && make -C v2 test_sanitizers` (`6/6` PASS) e `v2/run_all_tests.py` (`9/9` PASS), sem qualquer edição nos 5 kernels C11 congelados nem nos wrappers Python.
2. **Isolamento de perfis verificado:** compilar `PROFILE=native` e depois `PROFILE=rpi4` (ou `PROFILE=portable`) não reutiliza binários com flags antigas nem altera `v2/lib*.so` da raiz.
3. **Higiene de memória do harness:** o alvo `make -C v2 PROFILE=<p> bench_kernels_asan` (compilado com `-fsanitize=address,undefined` em `v2/build/<p>/sanitizers/`) executa ponta a ponta sobre todas as **22 bancadas** com `0` erros de ASan, LeakSanitizer e UBSan, tanto localmente (`x86-64`) quanto no CI (`x86-64` e `ubuntu-24.04-arm`).
4. **Integridade concorrente completa:** `temporal_torn_read_errors == 0`, `kv_torn_read_errors == 0` e `kv_updates_observed > 0` em `x86-64`, em hardware ARM64 nativo (`ubuntu-24.04-arm`, com microarquitetura registrada via `lscpu`/`/proc/cpuinfo`) e em `qemu-aarch64` (*smoke test* funcional/ABI).
5. **Gates semânticos individuais das 22 bancadas:** `gate_passed == true` em cada bancada conforme seu contrato específico na Seção 4.3 (por exemplo: hit em `Cache2_ALLOW` em `path_d4_fast_hit`; miss em `Cache2_ALLOW` em `path_d4_miss_*`; miss em `Cache2_BLOCK_FULL` com auditoria de sufixo em `path_d7_audit`; hit ou `contended` sem auditoria de sufixo em `contended_d7_block_lookup`; `100%` dos commits aceitos em `k_l2_c_*` e `k_l3_c_*`; `valid_partners_min == 16` em `k_l3_a_*`/`path_phase_a`/`contended_phase_a`; `l0_s512_avg_depth_observed == 7.0` e `l0_s16384_avg_depth_observed == 10.0`; além de `distinct_cores_verified == true`, `writer_commits_during_reader > 0`, `subwindows_with_writer_progress == subwindows_total`, `writer_commits_per_subwindow_min > 0`, `updates_observed_by_reader > 0` e `set_overlap_verified == true` onde aplicável nas bancadas `contended_*`).
6. **Validação do script RPi 4:** `bash -n v2/scripts/run_rpi4_bench.sh` sem erros e dry-run completo com `--profile native --runs 2 --samples 5000` gerando JSONs e arquivos de telemetria válidos.
7. **Baseline `x86-64` coletado:** 3 rodadas independentes gravadas em `v2/results/hw_bench/` no host local para comparação imediata assim que as rodadas da Raspberry Pi 4 física forem coletadas.
