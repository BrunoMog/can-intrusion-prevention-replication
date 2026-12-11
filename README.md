# CAN-IPS: Prevenção de Intrusão Pré-EOF para Barramentos CAN 2.0A (`v1.0` + `v2.0`)

[![CI](https://github.com/BrunoMog/can-intrusion-prevention-replication/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BrunoMog/can-intrusion-prevention-replication/actions/workflows/ci.yml)
[![C11 Lock-Free](https://img.shields.io/badge/C11-TSan%20%2F%20ASan%206%2F6-brightgreen.svg)](v2/results/tsan_asan_report.json)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Institution: UFPE / CIn](https://img.shields.io/badge/Institution-UFPE%20%2F%20CIn-red.svg)](https://www.cin.ufpe.br/)

Este repositório reúne a **replicação metodológica (`v1.0`, congelada na tag `v1.0`)** e a **extensão científica de pesquisa (`v2.0`, congelada em `main` / tag `v2.0`)** de um Sistema de Prevenção de Intrusão (IPS) ativo pré-EOF para barramentos automotivos CAN 2.0A (`500 kbps`), partindo do trabalho:

> **"An Efficient Intrusion Prevention System for CAN: Hindering Cyber-Attacks With a Low-Cost Platform"**  
> *Paulo Freitas de Araujo-Filho, Antônio J. Pinheiro, Georges Kaddoum, Divanilson R. Campelo, and Fabio L. Soares*  
> **IEEE Access**, vol. 9, pp. 166855–166869, 2021 — DOI: [10.1109/ACCESS.2021.3136147](https://doi.org/10.1109/ACCESS.2021.3136147)

> **Leitura rápida para pesquisadores/orientadores:** consulte os resumos executivos separados por versão — [**Resumo Executivo `v1.0`**](docs/v1_resumo_executivo.md) (replicação, generalização e PoC *Dual-Cache*) e [**Resumo Executivo `v2.0`**](docs/v2_resumo_executivo.md) (contexto temporal causal, Marcos 1–3, resultados e limites).

---

## Autores

* **Bruno Antonio dos Santos Bezerra** (`basb@cin.ufpe.br`) — `v1.0` e extensão científica `v2.0`
* **Filipe Maciel Leicht** (`fml@cin.ufpe.br`) — `v1.0` (CIN0114 — CIn/UFPE)

---

## Sumário
- [1. Evolução `v1.0` vs. `v2.0`](#1-evolução-v10-vs-v20)
- [2. Arquitetura e Resultados da `v2.0` (`v2/`)](#2-arquitetura-e-resultados-da-v20-v2)
- [3. Estrutura do Repositório](#3-estrutura-do-repositório)
- [4. Instalação, Compilação C11 e Testes (`v2.0`)](#4-instalação-compilação-c11-e-testes-v20)
- [5. Reprodução dos Experimentos `v2.0` e Datasets](#5-reprodução-dos-experimentos-v20-e-datasets)
- [6. Base Congelada `v1.0` (CIN0114, `poc_ips/` e Relatório LaTeX)](#6-base-congelada-v10-cin0114-poc_ips-e-relatório-latex)

---

## 1. Evolução `v1.0` vs. `v2.0`

| Trilha / Branch | Escopo Principal | Status |
| :--- | :--- | :--- |
| **`v1.0` (tag `v1.0`, commit `c20022d`)** | Replicação (`DLC = 8`, 16 modelos `OCSVM`/`iForest` em `Car-Hacking` + `Speedometer`), análise estatística exploratória, PoC 3-threads em C/Python (`poc_ips/`) e relatório IEEEtran de 15 páginas (`relatorio/`). | Congelada (tag `v1.0`) |
| **`v2.0` (`main` / tag `v2.0`, `v2/`)** | **3 Marcos validados por *gates*:** Caches C11 *lock-free* seguras ao sufixo + decisão em 3 zonas + anti-*latch-up* (**Marco 1**), preditor temporal intra-ID `AR(k=4)` `int16` (**Marco 2**), Micro-Atenção Cross-ID causal sobre `PerIdKVCache` (**Marco 3**, módulo opcional) e simulador CAN 2.0A com semântica física fiel. | **Congelada (auditada)** |
| **`v1.1` (futura — Hardware)** | Daemon integral em 3 *threads* C + captura bit a bit de `CAN_RX` e injeção direta de *Error Flag* em `CAN_TX` (`RP2040` PIO / MCU / FPGA, contornando a limitação pós-EOF do `MCP2515`). | Planejada |

---

## 2. Arquitetura e Resultados da `v2.0` (`v2/`)

A `v2.0` organiza a detecção e prevenção pré-EOF em **quatro fases causais do quadro CAN 2.0A (`500 kbps`)** com núcleos de caminho crítico escritos em **ISO C11** (*SPSC Triple Buffering* e *Seqlock* sobre palavras atômicas) e particionamento estritamente cronológico (zero *shuffle*, zero vazamento do teste cego):

| Marco | Componentes Implementados (`v2/`) | Principais Resultados Auditados (`CLOCK_MONOTONIC_RAW` + Simulador CAN 2.0A) |
| :--- | :--- | :--- |
| **Marco 1** *(Aprovado)* | `iForest_5F` quantizado (`uint8_t` + `Q8.8`); 3 caches C11 (`ALLOW` + auditoria pós-`D7` + quarentena `PENDING_SUFFIX_AUDIT`, `BLOCK_PREFIX`, `BLOCK_FULL` 75-bit); guarda `Δt`, `EMA` e **Invariante Anti-*State-Freeze Latch-Up***. | `0/2,94M` divergências de ramo (`3,5×` menos RAM); `D4Miss = D7Miss = 0` (`25/25` runs); lookup `D7 BLOCK_FULL P99 = 77–108 ns`; prevenção **`89,5%`** em `suffix_rec75` (`0,0%` em `suffix_live`, limite `N=5`); ablação anti-*latch-up* corta `Bus-Off` benigno em **`22,3×`** (`3.272 -> 147`). |
| **Marco 2** *(Aprovado — `AR4_i16_k2`)* | Comparação C11 de `AR(k=4)` (`f32`/`i16`), `MLP Per-ID` e `MLP Shared`; classificação por byte (`SMOOTH`, `WRAP` mod 256, `MUX`, `SWITCH`, `NOISY`); `Stage2TemporalHybrid` (`iForest_8B + AR8`), histerese `k=2` e re-ancoragem pós-lacuna. | Ataques furtivos *in-cadence/in-range* (`0x0C5:D1`): `0,0%–4,1%` (M1) → **`84,2%` (*Step*)**, **`82,8%` (*Ramp*)**, **`83,3%`** nos bursts ativos de *Stale Replay* (`33,3%` global); **corta pela metade** a disrupção benigna em *Replay* (`1,89% -> 0,98%`) e *DoS* (`2,59% -> 1,27%`); `L2 B1 P99 = 54–61 ns`; `D4Miss = D7Miss = 0` (`69/69` runs); RAM RT C: `403 KiB`. |
| **Marco 3** *(Auditado — `L3_ATTN` opcional)* | `PerIdKVCache` (`128` slots, *Triple Buffer* C11) + *Cross-ID Micro-Attention* (`L3_ATTN`) vs. `L3_ATTN_FIFO16` e `L3_LINEAR`; split 4-vias (`B1_fit/es/gate/cal`) + permutação circular (`B=2.000`, `ceil >= 5,0 s`) + `BH-FDR (q=0,01)`; suporte mínimo `min_valid_partners = 2` e escritor único T2 sobre o guarda. | **`PhaseAMiss = D4Miss = D7Miss = 0`** (`110/110` runs); **`11/11` controles M1/M2 com `0,000%` regressão**; `Speedometer`/`Fuzzing` com `cal_IDs = 0`; `Phase A P99 = 367 ns–2,15 µs` (`< 60 µs`), RAM L3 = `72,2 KiB` (`RT total < 480 KiB`); `OA Disr1st +0,083 p.p.`, `RC +0,000 p.p.`; ganho pareado positivo sob IC 95% hierárquico nos 2 veículos: **`RenaultClio +60,34 p.p.`** (`hier-CI [+28,32; +80,88]`) e **`OpelAstra +35,95 p.p.`** (`hier-CI [+14,18; +61,21]`; `+63,9 p.p.` em `0x0C9:D4`). Supera `FIFO-16` (`34×` OA / `4,2×` RC) e oferece compromisso muito superior ao `L3_LINEAR` (cuja maior prevenção pontual no `OpelAstra` custa `+11,03 p.p.` de disrupção benigna inicial). *(`passes_strict_gate = False` no critério fixo ≥ +50 p.p. simultâneo por `0x3F9:D3` ficar com `< 2` parceiros frescos.)* |

**Documentação científica detalhada (`docs/`):**
* [`docs/v1_resumo_executivo.md`](docs/v1_resumo_executivo.md) — Resumo executivo da `v1.0` (replicação `Car-Hacking` + `Speedometer`, PoC *Dual-Cache* e ponte para a `v2.0`)
* [`docs/v2_resumo_executivo.md`](docs/v2_resumo_executivo.md) — Resumo executivo da `v2.0` (introdução conceitual, metodologia, resultados e próximos passos)
* [`docs/v2_arquitetura_matematica.md`](docs/v2_arquitetura_matematica.md) — Equações completas, estruturas C11, concorrência e medições
* [`docs/marco3_spec.md`](docs/marco3_spec.md) — Especificação *Contract-First* e matriz TDD (`T1–T11`) do Marco 3
* [`docs/v2_roadmap.md`](docs/v2_roadmap.md) — Registro cronológico de execução, descobertas empíricas e limites residuais
* [`docs/revisao_bibliografica_can_ips.md`](docs/revisao_bibliografica_can_ips.md) — Revisão da literatura pós-2021

---

## 3. Estrutura do Repositório

```text
projeto_CIN0114/
├── .github/workflows/ci.yml              # CI: build C11 + TSan/ASan (6/6) + contratos Python + integridade JSON
├── docs/                                 # Especificações, revisão bibliográfica, roadmap e resumos executivos v1.0/v2.0
│   ├── v1_resumo_executivo.md
│   ├── v2_resumo_executivo.md
│   ├── v2_arquitetura_matematica.md
│   ├── marco3_spec.md
│   ├── v2_roadmap.md
│   └── revisao_bibliografica_can_ips.md
├── v2/                                   # Extensão científica CAN-IPS v2.0 (Marcos 1, 2 e 3)
│   ├── Makefile                          # Compilação C11 (-std=c11 -O3 -Wall -Wextra -Werror) + TSan/ASan
│   ├── csrc/                             # Núcleos ISO C11 lock-free (L0, Caches, L1, L2, L3 + test_c11_tsan.c)
│   ├── datasets_chrono.py                # Loaders cronológicos (Car-Hacking, Speedometer, OpelAstra, RenaultClio) + injetores causais
│   ├── sim_can_v2.py                     # Simulador CAN 2.0A com semântica física fiel (D4/D7/EOF, TEC, Bus-Off)
│   ├── ips_caches.py                     # Wrapper C11 das 3 caches + contratos de admissão
│   ├── level0_quant.py                   # Quantização iForest_5F (uint8 + Q8.8)
│   ├── level1_temporal.py                # Nível 1 + política integrada Marco 1 (anti-latch-up)
│   ├── level2_predictor.py               # Treinadores e wrapper C11 (AR4 f32/i16, MLP Per-ID, MLP Shared)
│   ├── level2_policy.py                  # Stage2TemporalHybrid (iForest_8B + AR8) + política Marco 2
│   ├── level3_cross_id.py                # Split 4-vias, BH-FDR, treinador NumPy e wrapper C11 do Nível 3
│   ├── level3_policy.py                  # Política Marco 3 (L3CausalSnapshot, min_valid_partners, T2 sole-writer)
│   ├── test_*.py                         # 9 suítes de testes contratuais/paridade (inclui T2-T11)
│   ├── run_all_tests.py                  # Executor unificado -> v2/results/unit_tests_report.json
│   ├── run_step1d_marco1_eval.py         # Avaliação Marco 1 -> v2/results/step1d_marco1_eval.json
│   ├── run_step2d_marco2_eval.py         # Avaliação Marco 2 -> v2/results/step2d_marco2_eval.json
│   ├── run_step3a_baseline.py            # Piso Marco 2 Cross-ID -> v2/results/step3a_cross_id_baseline.json
│   ├── run_step3d_marco3_eval.py         # Avaliação pareada Marco 3 (110 runs) -> v2/results/step3d_marco3_eval.json
│   └── results/                          # Relatórios JSON versionados (evals, benchmarks, unit_tests, tsan_asan)
├── poc_ips/                              # PoC v1.0 (congelada — 3 threads Dual-Cache)
├── relatorio/                            # Relatório técnico LaTeX/PDF da v1.0 (15 páginas, IEEEtran)
├── results/                              # CSVs da replicação v1.0 (versionados)
├── config.py, utils.py, run_experiments.py, post_analysis.py   # Pipeline v1.0 (congelado)
└── requirements.txt / requirements-lock.txt
```

---

## 4. Instalação, Compilação C11 e Testes (`v2.0`)

### Requisitos
* **Linux** com **`gcc`** (suporte ISO C11 + `-fsanitize=thread` e `-fsanitize=address,undefined`) e **Python `>= 3.10`** (`requirements-lock.txt` fixado em Python `3.14.10`).

### Ambiente Virtual, Build C11 e Sanitizadores (sem necessidade de datasets)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-lock.txt   # ou: pip install -r requirements.txt

# 1. Compilar todas as 5 bibliotecas compartilhadas C11 (-Wall -Wextra -Werror)
make -C v2 all

# 2. Executar os 6 testes concorrentes C11 sob TSan e ASan/UBSan
make -C v2 test_sanitizers

# 3. Executar as 5 suítes Python sintéticas de contrato (independentes de datasets externos, inclui T2-T11)
python v2/test_step1c_caches.py
python v2/test_step1d_level1.py
python v2/test_step2b_level2.py
python v2/test_step2c_level2_policy.py
python v2/test_marco3_contracts.py
```

---

## 5. Reprodução dos Experimentos `v2.0` e Datasets

### Datasets Públicos (`DLC = 8`, colocados em `datasets/` — ignorado pelo git)
1. **Car-Hacking Dataset (HCRL):** <https://ocslab.hksecurity.net/Datasets/car-hacking-dataset> (`datasets/Fuzzy_dataset.csv`, `gear_dataset.csv`, `RPM_dataset.csv`).
2. **Automotive CAN Bus Intrusion Dataset (4TU.ResearchData — DOI [`10.4121/uuid:b74b4928-c377-4585-9432-2004dfa20a5d`](https://doi.org/10.4121/uuid:b74b4928-c377-4585-9432-2004dfa20a5d)):** extrair para `datasets/data/` contendo `Prototype/spoofing_speedometer.log`, `OpelAstra/` (`training.log`, `testing.log`, `replay.log`, `dosattack.log`) e `RenaultClio/` (`training.log`, `testing.log`, `dosattack.log`, `fuzzing_payload.log`).

### Execução Completa da Suíte de Testes e Avaliações `v2.0`

```bash
# Suíte completa (9/9 baterias Python, incluindo testes de integração sobre datasets reais)
python v2/run_all_tests.py

# Avaliações completas dos Marcos 1, 2 e 3 (todos os JSONs de referência já estão versionados em v2/results/)
python v2/run_step1d_marco1_eval.py
python v2/run_step2d_marco2_eval.py
python v2/run_step3a_baseline.py
python v2/run_step3d_marco3_eval.py
```

> **Delimitação de escopo da PoC `v2.0`:** os testes `TSan`/`ASan/UBSan` validam os componentes C11 isolados (`PerIdKvTripleBuf`, `Seqlock`, `Ring`, reserva atômica `Q_max`), enquanto a avaliação integrada de 110 execuções usa o simulador determinístico de eventos discretos em Python chamando os núcleos C via `ctypes`. Garantias formais de WCET em hardware real e o *daemon* integral em 3 *threads* C pertencem à trilha `v1.1`.

---

## 6. Base Congelada `v1.0` (CIN0114, `poc_ips/` e Relatório LaTeX)

Os scripts da entrega original `v1.0` permanecem preservados sem alterações na raiz do repositório (`config.py`, `utils.py`, `run_experiments.py`, `post_analysis.py`, `EDA_CAN_Intrusion_Datasets.ipynb`), na PoC inicial (`poc_ips/`) e no relatório técnico em LaTeX ([`relatorio/relatorio_can_ips.pdf`](relatorio/relatorio_can_ips.pdf)):

```bash
# Replicação v1.0 (Car-Hacking e Speedometer)
python run_experiments.py --datasets Fuzzing "Drive Gear" "RPM Gauge" --models OCSVM iForest --bytes 1 2 3 4 5 6 7 8 --grid full --folds 10
python post_analysis.py --fig5_dataset Fuzzing

# PoC v1.0 (Dual-Cache 3 threads)
python poc_ips/test_equivalence.py
python poc_ips/test_simulator.py
python poc_ips/poc_simulator.py --datasets Speedometer Fuzzing "Drive Gear" "RPM Gauge"

# Recompilar relatório LaTeX da v1.0
cd relatorio && latexmk -pdf -interaction=nonstopmode relatorio_can_ips.tex
```

---

## Licença

Este projeto é disponibilizado sob a licença [MIT](https://opensource.org/licenses/MIT).
